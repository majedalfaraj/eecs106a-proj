"""UR7e product-of-exponentials model and spatial Jacobian.

UR7E_TWISTS is copied from the course's Lab 7 (visual_servoing/main.py): column i is
the unit twist [v; w] of joint i in base_link at the zero configuration.
"""
import numpy as np

from .se3 import exp_se3, adjoint

UR7E_JOINT_NAMES = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

UR7E_TWISTS = np.array([
    [0.0, -0.1625, -0.1625, -0.1625, -0.1333, -0.0628],
    [0.0, 0.0, 0.0, 0.0, 0.8172, 0.0],
    [0.0, 0.0, 0.4250, 0.8172, 0.0, 0.8172],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
])


def prod_exp(twists, theta):
    """exp(xi_1 th_1) ... exp(xi_n th_n) (PoE without g_st(0))."""
    twists = np.asarray(twists, dtype=float)
    g = np.eye(4)
    for i in range(twists.shape[1]):
        g = g @ exp_se3(twists[:, i] * theta[i])
    return g


def spatial_jacobian(twists, theta):
    """6xn spatial Jacobian: column i = Ad_{exp(xi_1 th_1)...exp(xi_{i-1} th_{i-1})} xi_i."""
    twists = np.asarray(twists, dtype=float)
    n = twists.shape[1]
    J = np.zeros((6, n))
    g = np.eye(4)
    for i in range(n):
        J[:, i] = adjoint(g) @ twists[:, i]
        g = g @ exp_se3(twists[:, i] * theta[i])
    return J


def dls_inverse(J, lam=0.0):
    """Damped least-squares inverse J^T (J J^T + lam^2 I)^-1. lam = 0 gives pinv for full row rank."""
    J = np.asarray(J, dtype=float)
    if lam <= 0.0:
        return np.linalg.pinv(J)
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(m))


def order_joint_state(names, positions, velocities=None, joint_names=UR7E_JOINT_NAMES):
    """Reorder a JointState's arrays into UR7E_JOINT_NAMES order (JointState order is not guaranteed)."""
    idx = [list(names).index(j) for j in joint_names]
    q = np.array([positions[i] for i in idx], dtype=float)
    if velocities is None or len(velocities) == 0:
        return q, np.zeros(len(joint_names))
    return q, np.array([velocities[i] for i in idx], dtype=float)
