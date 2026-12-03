"""Kinematics helpers (pure Python + numpy, no ROS).

Source: port of v3's catcher_kinematics package (se3.py, robot.py, profiles.py), rewritten
around the lab's own code and names:
  * the PoE / SE(3) / Jacobian functions ARE the lab 7 files kin_func_skeleton.py and
    jacobian_func_skeleton.py (copied as-is into this package); they are re-exported here so
    the rest of the code uses the lab's function names (R3_to_so3, twist_to_SE3,
    forward_kinematics, adjoint, spatial_jacobian, inverse_SE3, SE3_to_se3, ...);
  * UR7E_TWISTS is the array from lab7/.../visual_servoing/main.py (base_link frame);
  * only what the labs do not provide is defined below (exp/log of SO(3) as vectors, quaternion
    helpers, damped pseudo-inverse, joint-name ordering, min-jerk profile, spatial twist helpers).

Conventions (course / lab 7): a twist is xi = [v; w] (linear first). A spatial velocity
V_s = [v_s; w] has v_s = pdot - w x p for any point p fixed to the moving body, so the same V_s
describes wrist_3_link, grasp_tcp and the camera (they are rigidly attached).
"""
import numpy as np

from .kin_func_skeleton import (  # noqa: F401  (lab 7, re-exported)
    R3_to_so3, so3_to_R3, axis_angle_to_SO3, so3_to_SO3, twist_to_se3, se3_to_twist,
    twist_to_SE3, se3_to_SE3, forward_kinematics, inverse_SE3, SE3_to_se3,
    SO3_to_axis_angle, SO3_to_so3, pR_to_g, g_to_pR,
)
from .jacobian_func_skeleton import adjoint, adjoint_inv, spatial_jacobian  # noqa: F401  (lab 7)

# Copied from lab7/src/visual_servoing/visual_servoing/main.py. Column i is the unit twist [v; w]
# of joint i in base_link at the zero configuration. (hw4/hw7 ur7e_model.py has the same twists in
# the DH "base" frame, which is a half-turn about z from ROS base_link.)
UR7E_TWISTS = np.array(
    [
        [0.0, -0.1625, -0.1625, -0.1625, -0.1333, -0.0628],
        [0.0, 0.0,    0.0,    0.0,   0.8172, 0.0],
        [0.0, 0.0,    0.4250, 0.8172, 0.0,    0.8172],
        [0.0, 0.0,    0.0,    0.0,    0.0,    0.0],
        [0.0, 1.0,    1.0,   1.0,    0.0,   1.0],
        [1.0, 0.0,    0.0,    0.0,   -1.0,    0.0],
    ]
)

# Joint order of UR7E_TWISTS and of /forward_velocity_controller/commands
# (lab 7 VisualServo.get_joint_state). /joint_states itself comes in a different order.
UR7E_JOINT_NAMES = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]


# ----------------------------------------------------------------------------- SO(3) as vectors
def exp_so3(w):
    """Rotation matrix exp(hat(w)), |w| = angle (rad). Uses the lab's axis_angle_to_SO3."""
    return axis_angle_to_SO3(np.asarray(w, dtype=float).reshape(3), 1.0)


def log_so3(R):
    """Rotation vector w (|w| = angle in [0, pi]) with exp_so3(w) = R. Uses the lab's SO3_to_axis_angle."""
    omega, theta = SO3_to_axis_angle(np.asarray(R, dtype=float))
    return np.asarray(omega, dtype=float) * float(theta)


def rotation_angle(R):
    """Angle (rad) of a rotation matrix."""
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def rotation_error_angle(R_d, R):
    """Angle of R_d R^T (rad): how far R is from R_d."""
    return rotation_angle(np.asarray(R_d) @ np.asarray(R).T)


def make_g(R, p):
    """4x4 transform from a rotation and a translation (same as the lab's pR_to_g, argument order R, p)."""
    return pR_to_g(np.asarray(p, dtype=float).reshape(3), np.asarray(R, dtype=float))


def transform_point(g, p):
    """g p for a 3D point p (homogeneous coordinates)."""
    g = np.asarray(g, dtype=float)
    return g[:3, :3] @ np.asarray(p, dtype=float) + g[:3, 3]


# ----------------------------------------------------------------------------- quaternions
def quat_to_rot(x, y, z, w):
    """Quaternion (x, y, z, w) -> rotation matrix (same formula as lab 7 quaternion_to_rotation_matrix)."""
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n > 0:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """Rotation matrix -> quaternion (x, y, z, w) with w >= 0 (v3 catcher_kinematics)."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


# ----------------------------------------------------------------------------- velocities / Jacobian
def spatial_twist(p, pdot, w):
    """Point velocity pdot of a body point p and angular velocity w -> spatial twist [pdot - w x p; w]."""
    w = np.asarray(w, dtype=float)
    return np.concatenate([np.asarray(pdot, dtype=float) - np.cross(w, p), w])


def point_velocity(V, p):
    """Velocity of the body point p under the spatial twist V = [v_s; w]: pdot = v_s + w x p."""
    V = np.asarray(V, dtype=float)
    return V[:3] + np.cross(V[3:], np.asarray(p, dtype=float))


def dls_inverse(J, lam=0.0):
    """Damped least-squares inverse J^T (J J^T + lam^2 I)^-1. lam = 0 gives np.linalg.pinv (lab 7)."""
    J = np.asarray(J, dtype=float)
    if lam <= 0.0:
        return np.linalg.pinv(J)
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(m))


def order_joint_state(names, positions, velocities=None, joint_names=UR7E_JOINT_NAMES):
    """Reorder JointState arrays into UR7E_JOINT_NAMES order (the /joint_states order is not that order)."""
    idx = [list(names).index(j) for j in joint_names]
    q = np.array([positions[i] for i in idx], dtype=float)
    if velocities is None or len(velocities) == 0:
        return q, np.zeros(len(joint_names))
    return q, np.array([velocities[i] for i in idx], dtype=float)


# ----------------------------------------------------------------------------- time profiles
def min_jerk(s):
    """Minimum-jerk blend 10s^3 - 15s^4 + 6s^5, clamped to s in [0, 1]. Goes 0 -> 1 with zero
    velocity and acceleration at both ends."""
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def min_jerk_rate(s, T):
    """d/dt of min_jerk(t / T) at s = t / T (units 1/s). Zero outside [0, 1]."""
    if T <= 0 or s <= 0.0 or s >= 1.0:
        return 0.0
    return (30 * s**2 - 60 * s**3 + 30 * s**4) / T
