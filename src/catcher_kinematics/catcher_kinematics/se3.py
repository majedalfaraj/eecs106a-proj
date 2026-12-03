"""SO(3) / SE(3) helpers: hat/vee, exp/log maps, adjoint, quaternions.

All functions take and return numpy arrays. Twists are [v; w].
"""
import numpy as np

_EPS = 1e-9


def hat(w):
    """3-vector -> 3x3 skew matrix, or 6-vector twist -> 4x4 se(3) matrix."""
    w = np.asarray(w, dtype=float).reshape(-1)
    if w.size == 3:
        return np.array([[0.0, -w[2], w[1]],
                         [w[2], 0.0, -w[0]],
                         [-w[1], w[0], 0.0]])
    if w.size == 6:
        m = np.zeros((4, 4))
        m[:3, :3] = hat(w[3:])
        m[:3, 3] = w[:3]
        return m
    raise ValueError('hat() needs a 3- or 6-vector')


def vee(m):
    """Inverse of hat for 3x3 skew or 4x4 se(3) matrices."""
    m = np.asarray(m, dtype=float)
    if m.shape == (3, 3):
        return np.array([m[2, 1], m[0, 2], m[1, 0]])
    if m.shape == (4, 4):
        return np.concatenate([m[:3, 3], vee(m[:3, :3])])
    raise ValueError('vee() needs a 3x3 or 4x4 matrix')


def exp_so3(w):
    """Rodrigues: exp(hat(w)) where |w| is the rotation angle."""
    w = np.asarray(w, dtype=float).reshape(3)
    th = np.linalg.norm(w)
    if th < _EPS:
        return np.eye(3) + hat(w)
    k = hat(w / th)
    return np.eye(3) + np.sin(th) * k + (1.0 - np.cos(th)) * (k @ k)


def log_so3(R):
    """Matrix log of a rotation, returned as a 3-vector w with |w| = angle in [0, pi]."""
    R = np.asarray(R, dtype=float)
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-7:
        return vee((R - R.T) / 2.0)
    if np.pi - th < 1e-5:
        # Near pi: axis from the largest diagonal entry of (R + I) / 2.
        B = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(B)))
        axis = B[:, i] / np.sqrt(max(B[i, i], _EPS))
        axis /= np.linalg.norm(axis)
        return th * axis
    return th / (2.0 * np.sin(th)) * vee(R - R.T)


def exp_se3(xi):
    """exp of a twist xi = [v; w] (angle folded in) -> 4x4 transform."""
    xi = np.asarray(xi, dtype=float).reshape(6)
    v, w = xi[:3], xi[3:]
    th = np.linalg.norm(w)
    g = np.eye(4)
    if th < _EPS:
        g[:3, 3] = v
        return g
    W = hat(w)
    R = exp_so3(w)
    V = (np.eye(3) + (1.0 - np.cos(th)) / th**2 * W
         + (th - np.sin(th)) / th**3 * (W @ W))
    g[:3, :3] = R
    g[:3, 3] = V @ v
    return g


def log_se3(g):
    """Matrix log of a transform, returned as a twist [v; w] (angle folded in)."""
    g = np.asarray(g, dtype=float)
    R, p = g[:3, :3], g[:3, 3]
    w = log_so3(R)
    th = np.linalg.norm(w)
    if th < _EPS:
        return np.concatenate([p, w])
    W = hat(w)
    if th < 1e-3:
        # Series of the closed form below: 1 - cos(th) underflows to 0 for th < ~2e-8 (NaN) and
        # loses all precision well before that, so use 1/12 + th^2/720 for small angles.
        a = 1.0 / 12.0 + th**2 / 720.0
    else:
        a = (1.0 / th**2) * (1.0 - (th * np.sin(th)) / (2.0 * (1.0 - np.cos(th))))
    V_inv = np.eye(3) - 0.5 * W + a * (W @ W)
    return np.concatenate([V_inv @ p, w])


def inverse_se3(g):
    g = np.asarray(g, dtype=float)
    R, p = g[:3, :3], g[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def adjoint(g):
    """6x6 adjoint of g for twists ordered [v; w]: Ad_g = [[R, p^ R], [0, R]]."""
    g = np.asarray(g, dtype=float)
    R, p = g[:3, :3], g[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[:3, 3:] = hat(p) @ R
    A[3:, 3:] = R
    return A


def make_g(R, p):
    g = np.eye(4)
    g[:3, :3] = np.asarray(R, dtype=float)
    g[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return g


def rotation_angle(R):
    """Angle (rad) of a rotation matrix."""
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def rotation_error_angle(R_d, R):
    """Angle of R_d R^T (rad)."""
    return rotation_angle(np.asarray(R_d) @ np.asarray(R).T)


def quat_to_rot(x, y, z, w):
    """Quaternion (x, y, z, w) -> rotation matrix (same formula as Lab 7)."""
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n > 0:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """Rotation matrix -> quaternion (x, y, z, w) with w >= 0."""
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


def rotation_taking_z_to(a):
    """Minimal rotation R with R @ e_z = a (unit). Used to turn the rocket axis into a rotation."""
    a = np.asarray(a, dtype=float).reshape(3)
    a = a / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, a))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    k = np.cross(z, a)
    s = np.linalg.norm(k)
    return exp_so3(k / s * np.arctan2(s, c))


def project_to_so3(M):
    """Closest rotation matrix to M (SVD), for cleaning up numeric drift."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=float))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R
