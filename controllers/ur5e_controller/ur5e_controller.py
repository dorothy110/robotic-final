"""UR5e project controller – handle-to-hotplate, pot & marker teleport, IK damping ready."""

from controller import Supervisor
import numpy as np
import os

from your_code_here import ur5e_ik_newton
from kinematic_helpers import T01, T12, T23, T34, T45, T56

# ============================
#  Experiment Parameters
# ============================

# IK-related (Experiment 1: damping)
IK_ITERS   = 80
IK_TOL     = 1e-6
IK_DAMPING = 0 # 改这个就可以做不同 damping 条件的实验

# Joint-space “speed” (also可当成 joint-step-limit)
TRAJ_MAX_VEL = 1  # rad/s，上下调可作为 Experiment 2 的参数

# Pauses at waypoints (seconds)
PAUSE_HANDLE   = 0.5
PAUSE_HOTPLATE = 1.0
PAUSE_PLATE    = 1.0

# 锅在热盘上的理想位置（你在 WBT 里调好的）——世界坐标
POT_ON_HOTPLATE_WORLD = np.array([
    0.1266620542583427,
    2.8438299718120366,
    0.7000750628681803
], dtype=float)

# 锅在热盘上时，把柄对应的红点位置——世界坐标
HOTPLATE_HANDLE_WORLD = np.array([
    0.13,
    2.65,
    0.77
], dtype=float)


# ============================
#  Frame & Kinematics Helpers
# ============================

def world_to_base(pos_world):
    """
    UR5e base in world:
      translation 0 2.2 0.7
      rotation    0 0 1 +90deg
    Inverse:
      xb = yw - 2.2
      yb = -xw
      zb = zw - 0.7
    """
    xw, yw, zw = pos_world
    xb = yw - 2.2
    yb = -xw
    zb = zw - 0.7
    return np.array([xb, yb, zb], dtype=float)


def fk_pos_base(q):
    """End-effector position in base frame, using your DH helpers."""
    T0e = T01(q[0]) @ T12(q[1]) @ T23(q[2]) @ T34(q[3]) @ T45(q[4]) @ T56(q[5])
    return T0e[0:3, 3]


def get_minimum_T(theta_start, theta_end, max_vel):
    """Given joint max velocity, estimate min segment duration."""
    diff = np.max(np.abs(theta_end - theta_start))
    if diff < 1e-6:
        return 0.0
    T = 0.0
    for i in range(len(theta_start)):
        dtheta = abs(theta_end[i] - theta_start[i])
        T_i = 3.0 * dtheta / (2.0 * max_vel) if max_vel > 0 else 0.0
        if T_i > T:
            T = T_i
    if T < 1e-3:
        T = 1e-3
    return T


def get_traj_angles(theta_start, theta_end, num_samps, curr_samp):
    """Cubic time-scaling between theta_start and theta_end."""
    if num_samps <= 1:
        return theta_end[:]
    s = float(curr_samp) / float(num_samps)
    s = 3 * s * s - 2 * s * s * s
    return [
        theta_start[i] + s * (theta_end[i] - theta_start[i])
        for i in range(len(theta_start))
    ]


def find_interval_index(boundaries, x):
    """Find i such that boundaries[i] <= x < boundaries[i+1]."""
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= x < boundaries[i + 1]:
            return i
    return -1


def solve_ik_for_point(pd_base, q_seed, iters=IK_ITERS, tol=IK_TOL):
    """Wrap your IK function: 只管位置，phi_d=0，带 damping 参数."""
    phi_d = np.zeros(3, dtype=float)
    q_solution = ur5e_ik_newton(
        pd_base,
        phi_d,
        list(q_seed),
        iters=iters,
        tol=tol,
        damping=IK_DAMPING,
    )
    return np.array(q_solution, dtype=float)


# ============================
#  Controller Setup
# ============================

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

# 红点（桌面锅把柄）
marker_node = robot.getFromDef("ROBOTCOMMAND")
if marker_node is None:
    print("ERROR: Could not find DEF ROBOTCOMMAND in world.")
marker_translation_field = marker_node.getField("translation") if marker_node else None

# 锅
pot_node = robot.getFromDef("POT")
if pot_node is None:
    print("WARNING: Could not find DEF POT in world (pot teleport disabled).")
    pot_translation_field = None
else:
    pot_translation_field = pot_node.getField("translation")

# 热盘
hotplate_node = robot.getFromDef("HOTPLATE")
if hotplate_node is None:
    print("WARNING: Could not find DEF HOTPLATE in world; using POT_ON_HOTPLATE_WORLD only.")
    hotplate_translation_field = None
else:
    hotplate_translation_field = hotplate_node.getField("translation")

# UR5e joints
joint_names = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
motors = []
sensors = []
for name in joint_names:
    m = robot.getDevice(name)
    if m is None:
        print(f"ERROR: Could not find motor '{name}'")
    else:
        motors.append(m)
        ps = m.getPositionSensor()
        ps.enable(timestep)
        sensors.append(ps)

# ============================
#  Trajectory & Experiment State
# ============================

initialized = False
configs = []        # joint configs with pauses included
samps = []          # cumulative step boundaries
traj_step = 0       # global step index

desired_points_base = {}  # label -> np.array
measure_steps = {}        # step -> label
measurement_errors = {"handle": None, "hotplate": None, "plate": None}

smoothness_accum = 0.0
smoothness_count = 0
prev_q_cmd = None

log_written = False

handle_pause_step_global = None
hotplate_pause_step_global = None
plate_pause_step_global = None


# ============================
#  Trajectory Initialization
# ============================

def initialize_trajectory():
    global configs, samps, initialized, traj_step
    global handle_pause_step_global, hotplate_pause_step_global, plate_pause_step_global

    # 1) 当前 home 姿态
    current_q = [sensor.getValue() for sensor in sensors]
    home_q = np.array(current_q, dtype=float)
    print("Initial (home) joint configuration:", home_q)

    # 2) 世界坐标关键点
    # 2.1 桌面锅把柄（用红点）
    if marker_translation_field is not None:
        handle_table_world = np.array(marker_translation_field.getSFVec3f(), dtype=float)
    else:
        handle_table_world = np.array([-0.18, 2.81, 0.77], dtype=float)
    handle_table_above_world = handle_table_world + np.array([0.0, 0.0, 0.0])

    # 2.2 热盘上锅把柄（你指定的坐标）
    handle_hotplate_world = HOTPLATE_HANDLE_WORLD
    handle_hotplate_above_world = handle_hotplate_world + np.array([0.0, 0.0, 0.0])

    # 2.3 锅中心（在热盘上）——上方 & 下潜一点
    pot_center_world = POT_ON_HOTPLATE_WORLD
    pot_center_above_world = pot_center_world + np.array([0.0, 0.0, 0.10])  # 锅上方一点
    pot_center_down_world  = pot_center_world + np.array([0.0, 0.0, 0.02])  # 往下“探一下”

    # 2.4 盘子位置
    plate_world = np.array([0.4830020004, 2.8709300014, 0.6999614824], dtype=float)
    plate_above_world = plate_world + np.array([0.0, 0.0, 0.15])

    print("Handle (table) above (world):      ", handle_table_above_world)
    print("Handle (hotplate) above (world):   ", handle_hotplate_above_world)
    print("Pot center above (world):          ", pot_center_above_world)
    print("Pot center down (world):           ", pot_center_down_world)
    print("Plate above (world):               ", plate_above_world)

    # 3) 转 base frame & 存测量点（只测 handle/hotplate/plate）
    handle_table_above_base    = world_to_base(handle_table_above_world)
    handle_hotplate_above_base = world_to_base(handle_hotplate_above_world)
    pot_center_above_base      = world_to_base(pot_center_above_world)
    pot_center_down_base       = world_to_base(pot_center_down_world)
    plate_above_base           = world_to_base(plate_above_world)

    desired_points_base["handle"]   = handle_table_above_base
    desired_points_base["hotplate"] = handle_hotplate_above_base
    desired_points_base["plate"]    = plate_above_base

    print("Handle (table) above (base):       ", handle_table_above_base)
    print("Handle (hotplate) above (base):    ", handle_hotplate_above_base)
    print("Pot center above (base):           ", pot_center_above_base)
    print("Pot center down (base):            ", pot_center_down_base)
    print("Plate above (base):                ", plate_above_base)

    # 4) 用 IK 求 main waypoints
    cfg_main = []
    q_seed = home_q.copy()
    cfg_main.append(q_seed.copy())  # 0: home

    print("\nSolving IK for HANDLE_on_table above...")
    q_seed = solve_ik_for_point(handle_table_above_base, q_seed)
    cfg_main.append(q_seed.copy())  # 1: handle on table

    print("Solving IK for HANDLE_on_hotplate above...")
    q_seed = solve_ik_for_point(handle_hotplate_above_base, q_seed)
    cfg_main.append(q_seed.copy())  # 2: handle on hotplate

    print("Solving IK for POT_CENTER above (on hotplate)...")
    q_seed = solve_ik_for_point(pot_center_above_base, q_seed)
    cfg_main.append(q_seed.copy())  # 3: pot center above

    print("Solving IK for POT_CENTER down (dipping)...")
    q_seed = solve_ik_for_point(pot_center_down_base, q_seed)
    cfg_main.append(q_seed.copy())  # 4: pot center down

    print("Solving IK for POT_CENTER up again...")
    q_seed = solve_ik_for_point(pot_center_above_base, q_seed)
    cfg_main.append(q_seed.copy())  # 5: pot center above again

    print("Solving IK for plate above...")
    q_seed = solve_ik_for_point(plate_above_base, q_seed)
    cfg_main.append(q_seed.copy())  # 6: plate above

    print("Returning to home...")
    q_seed = home_q.copy()
    cfg_main.append(q_seed.copy())  # 7: home

    print("\nMain joint-space waypoints (before pauses):")
    for i, q in enumerate(cfg_main):
        print(f"  Main Config {i}: {q}")

    # 5) 插入 pauses:
    # cfg_list:
    #   0: home
    #   1: handle_table
    #   2: handle_table (pause)
    #   3: handle_hotplate
    #   4: handle_hotplate (pause)
    #   5: pot_center_above
    #   6: pot_center_down
    #   7: pot_center_above (again)
    #   8: plate
    #   9: plate (pause)
    #  10: home
    cfg_list = []
    cfg_list.append(cfg_main[0])  # 0: home
    cfg_list.append(cfg_main[1])  # 1: handle (table)
    cfg_list.append(cfg_main[1])  # 2: handle (table) pause
    cfg_list.append(cfg_main[2])  # 3: handle (hotplate)
    cfg_list.append(cfg_main[2])  # 4: handle (hotplate) pause
    cfg_list.append(cfg_main[3])  # 5: pot center above
    cfg_list.append(cfg_main[4])  # 6: pot center down
    cfg_list.append(cfg_main[5])  # 7: pot center up again
    cfg_list.append(cfg_main[6])  # 8: plate
    cfg_list.append(cfg_main[6])  # 9: plate pause
    cfg_list.append(cfg_main[7])  # 10: home

    print("\nJoint-space waypoints with pauses (configs):")
    for i, q in enumerate(cfg_list):
        print(f"  Config {i}: {q}")

    pause_steps_handle = max(int(PAUSE_HANDLE / dt), 1)
    pause_steps_hotplate = max(int(PAUSE_HOTPLATE / dt), 1)
    pause_steps_plate = max(int(PAUSE_PLATE / dt), 1)

    # 6) 为每段计算步数 & boundaries
    boundaries = [0]
    total = 0
    for i in range(len(cfg_list) - 1):
        theta_start = cfg_list[i]
        theta_end = cfg_list[i + 1]
        diff = np.max(np.abs(theta_end - theta_start))

        if diff < 1e-6:
            # pause 段：
            # i=1: handle pause
            # i=3: hotplate pause
            # i=9: plate pause
            if i == 1:
                n_seg = pause_steps_handle
            elif i == 3:
                n_seg = pause_steps_hotplate
            elif i == 9:
                n_seg = pause_steps_plate
            else:
                n_seg = 1
        else:
            T_seg = get_minimum_T(theta_start, theta_end, TRAJ_MAX_VEL)
            n_seg = int(np.ceil(T_seg / dt))
            if n_seg < 1:
                n_seg = 1

        total += n_seg
        boundaries.append(total)

    configs[:] = [q.tolist() for q in cfg_list]
    samps[:] = boundaries
    print("\nSegment boundaries (samps):", samps)
    print("Total trajectory steps:", samps[-1])

    # 7) 记录测量 step（取各 pause 段的最后一步）
    # handle pause 在 segment i=1，对应 samps[2]
    # hotplate pause 在 segment i=3，对应 samps[4]
    # plate pause 在 segment i=9，对应 samps[10]
    handle_pause_step_global   = samps[2]  - 1
    hotplate_pause_step_global = samps[4]  - 1
    plate_pause_step_global    = samps[10] - 1

    measure_steps[handle_pause_step_global]   = "handle"
    measure_steps[hotplate_pause_step_global] = "hotplate"
    measure_steps[plate_pause_step_global]    = "plate"

    print("Measurement steps:", measure_steps)

    globals()["handle_pause_step_global"] = handle_pause_step_global
    globals()["hotplate_pause_step_global"] = hotplate_pause_step_global
    globals()["plate_pause_step_global"] = plate_pause_step_global
    globals()["initialized"] = True


# ============================
#  Logging
# ============================

def log_experiment_if_needed():
    global log_written, smoothness_accum, smoothness_count

    if log_written:
        return
    if not initialized or not samps:
        return
    if traj_step < samps[-1]:
        return

    total_time = samps[-1] * dt
    mean_step_change = smoothness_accum / smoothness_count if smoothness_count > 0 else 0.0

    err_handle = measurement_errors["handle"]
    err_hotplate = measurement_errors["hotplate"]
    err_plate = measurement_errors["plate"]

    print("\n=== Experiment Summary ===")
    print(f"IK_ITERS={IK_ITERS}, IK_TOL={IK_TOL}, IK_DAMPING={IK_DAMPING}, TRAJ_MAX_VEL={TRAJ_MAX_VEL}")
    print(f"PAUSE_HANDLE={PAUSE_HANDLE}, PAUSE_HOTPLATE={PAUSE_HOTPLATE}, PAUSE_PLATE={PAUSE_PLATE}")
    print(f"Total task time: {total_time:.3f} s")
    print(f"Mean per-step joint change (L2): {mean_step_change:.6f} rad")
    print(f"End-effector error (m) at handle:   {err_handle}")
    print(f"End-effector error (m) at hotplate: {err_hotplate}")
    print(f"End-effector error (m) at plate:    {err_plate}")

    log_path = "experiment_log.csv"
    header = (
        "IK_ITERS,IK_TOL,IK_DAMPING,TRAJ_MAX_VEL,"
        "PAUSE_HANDLE,PAUSE_HOTPLATE,PAUSE_PLATE,"
        "total_time,mean_step_change,"
        "err_handle,err_hotplate,err_plate\n"
    )

    eh  = f"{err_handle:.6e}"   if err_handle   is not None else ""
    ehp = f"{err_hotplate:.6e}" if err_hotplate is not None else ""
    ep  = f"{err_plate:.6e}"    if err_plate    is not None else ""

    line = (
        f"{IK_ITERS},{IK_TOL},{IK_DAMPING},{TRAJ_MAX_VEL},"
        f"{PAUSE_HANDLE},{PAUSE_HOTPLATE},{PAUSE_PLATE},"
        f"{total_time:.6f},{mean_step_change:.6f},"
        f"{eh},{ehp},{ep}\n"
    )

    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(header)
            f.write(line)
    else:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)

    log_written = True


# ============================
#  Main Loop
# ============================

while robot.step(timestep) != -1:
    # 第一次等关节传感器 ready，然后初始化轨迹
    if not initialized:
        all_ready = all(not np.isnan(s.getValue()) for s in sensors)
        if all_ready:
            initialize_trajectory()
        else:
            continue

    # 计算当前应该走到的关节配置
    if traj_step >= samps[-1]:
        q_cmd = configs[-1]
    else:
        seg_idx = find_interval_index(samps, traj_step)
        if seg_idx == -1:
            q_cmd = configs[-1]
        else:
            t_curr = traj_step - samps[seg_idx]
            num_samps = samps[seg_idx + 1] - samps[seg_idx]
            q_cmd = get_traj_angles(
                configs[seg_idx],
                configs[seg_idx + 1],
                num_samps,
                t_curr,
            )

    # 累计平滑度指标
    if prev_q_cmd is not None and traj_step < samps[-1]:
        dq = np.array(q_cmd) - np.array(prev_q_cmd)
        step_change = np.linalg.norm(dq)
        smoothness_accum += step_change
        smoothness_count += 1
    prev_q_cmd = list(q_cmd)

    # 在指定的 pause 步测量 EE 误差
    if traj_step in measure_steps:
        label = measure_steps[traj_step]
        if measurement_errors[label] is None:
            q_arr = np.array(q_cmd, dtype=float)
            p_actual_base = fk_pos_base(q_arr)
            p_des_base = desired_points_base[label]
            err = np.linalg.norm(p_des_base - p_actual_base)
            measurement_errors[label] = err
            print(f"[Measurement] At {label} (step {traj_step}): "
                  f"desired(base)={p_des_base}, actual(base)={p_actual_base}, error={err:.6e} m")

    # 在热盘 pause 结束那一刻，瞬移锅 + 红点
    if (hotplate_pause_step_global is not None and
        traj_step == hotplate_pause_step_global and
        pot_translation_field is not None):

        new_pot_pos = POT_ON_HOTPLATE_WORLD.tolist()
        pot_translation_field.setSFVec3f(new_pot_pos)
        print(f"[Action] Teleported pot onto hotplate at {new_pot_pos}")

        if marker_translation_field is not None:
            new_marker_pos = HOTPLATE_HANDLE_WORLD.tolist()
            marker_translation_field.setSFVec3f(new_marker_pos)
            print(f"[Action] Moved ROBOTCOMMAND marker to handle on hotplate at {new_marker_pos}")

    # 发给马达
    for j, motor in enumerate(motors):
        if j < len(q_cmd):
            motor.setPosition(q_cmd[j])

    traj_step += 1

    # 轨迹走完就记录实验数据
    log_experiment_if_needed()
