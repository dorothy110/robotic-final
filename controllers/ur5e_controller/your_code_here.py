import numpy as np
from scipy.spatial.transform import Rotation as R
from kinematic_helpers import *

def ur5e_jacobian(q_vec: list[float])-> np.ndarray:
    """
    Compute the 6x6 geometric Jacobian (expressed in the base frame) for the UR5e.
    Columns follow the revolute rule:
    Jv_i = z_i × (p_e- p_i)
    Jw_i = z_i
    where z_i and p_i are taken from frame {i} expressed in base.
    Parameters--------
    q_vec : list[float]
    Joint angles [q1..q6] in radians.
    Returns------
    np.ndarray
    6x6 Jacobian matrix.
    """
    if len(q_vec) != 6:
        raise ValueError("q_vec must have 6 joint angles")
    # Precompute cumulative transforms T_{0,i}
    T0 = [np.eye(4)]
    T0.append(T0[-1] @ T01(q_vec[0]))
    T0.append(T0[-1] @ T12(q_vec[1]))
    T0.append(T0[-1] @ T23(q_vec[2]))
    T0.append(T0[-1] @ T34(q_vec[3]))
    T0.append(T0[-1] @ T45(q_vec[4]))
    T0.append(T0[-1] @ T56(q_vec[5]))

    T0e = T0[6]
    pe = T0e[:3, 3]

    Jv = np.zeros((3, 6))
    Jw = np.zeros((3, 6))

    for i in range(0, 6):
        zi = T0[i][:3,2]
        pi = T0[i][:3, 3]
        # z_i in base frame, need to start at 0 for first rotation
        # origin of frame i in base frame
        Jv[:, i] = np.cross(zi, pe- pi)
        Jw[:, i] = zi
    return np.vstack((Jv, Jw))

#--- IK (Newton{Raphson)--
# --- IK (Newton–Raphson with optional damping) ---
def ur5e_ik_newton(
    pd: np.ndarray,
    phi_d: np.ndarray,
    q0: list[float],
    iters: int = 30,
    tol: float = 1e-6,
    damping: float = 0.0,
) -> np.ndarray:
    """
    Solve IK for UR5e using Newton–Raphson with a SPACE-frame Jacobian.

    Inputs
    ------
    pd      : desired position (3,)
    phi_d   : desired exponential-coordinates vector (3,) (axis * angle)
    q0      : initial guess [6]
    iters   : max number of Newton iterations
    tol     : stopping tolerance on 6D error
    damping : damping factor λ for damped least-squares
              (λ = 0 => standard pseudoinverse)

    Returns
    -------
    q : numpy array (6,) of joint angles (radians)
    """
    q = np.array(q0, dtype=float)
    Rd_scipy = R.from_rotvec(phi_d)

    for _ in range(iters):
        # Forward kinematics
        T0e = T01(q[0]) @ T12(q[1]) @ T23(q[2]) @ T34(q[3]) @ T45(q[4]) @ T56(q[5])
        Rc = T0e[0:3, 0:3]
        pc = T0e[0:3, 3]
        Rc_scipy = R.from_matrix(Rc)

        # Position error in base frame
        e_p = pd - pc
        # Orientation error in base frame
        e_w = (Rd_scipy * Rc_scipy.inv()).as_rotvec()
        # 6x1 error
        e = np.hstack([e_p, e_w])

        if np.linalg.norm(e) < tol:
            break

        # 6x6 geometric Jacobian in base frame
        J = ur5e_jacobian(q.tolist())

        # Damped least-squares step:
        #   dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
        if damping > 0.0:
            JJt = J @ J.T
            lam2_I = (damping ** 2) * np.eye(JJt.shape[0])
            dq = J.T @ np.linalg.solve(JJt + lam2_I, e)
        else:
            # standard pseudoinverse
            dq = np.linalg.pinv(J) @ e

        # Newton update, with a small step size to improve robustness
        q = q + 0.9 * dq

    return q

def getDesiredRobotCommand(tt, desired_pose, current_q):
    # tt: current simulation timestep
    # desired_pose: a list of six for the desired position (3) and desired exponential coordinates (3)
    # current q is the list of six joint angles: initially the current six joint angles, and then the last commanded joint angles after that
    # a timestep is 0.016s (62.5 Hz)
    # write your code here...
    # you should return a six-element list of the joint angles in radians
    # your goal is to program the inverse kinematics so the
    # robot tracks the red circle to trace a W using the Newton-Raphson method
    # you are provided with the desired_pose
    # you do not need to use tt in this assignment
    # you have been provided with kinematic helper functions
    # for each one of the robot transforms. You can use these to form the
    # Jacobian. Note, the first z-axis in the jacobian should be for the identity
    # matrix (the first joint rotates about the z-axis). If you start with T01, you
    # will miss the
    # you are welcome to break it down with as many helper functions as necessary
    # you do not need to analytically solve for each entry of the Jacobian matrix.
    desired_pos = np.array(desired_pose[0:3])
    desired_exp = np.array(desired_pose[3:])
    q = ur5e_ik_newton(desired_pos,desired_exp,current_q,iters=5)
    return q