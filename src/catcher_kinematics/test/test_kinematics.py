import numpy as np
import pytest

from catcher_kinematics import (
    hat, vee, exp_so3, log_so3, exp_se3, log_se3, inverse_se3, adjoint, make_g,
    quat_to_rot, rot_to_quat, rotation_taking_z_to, rotation_error_angle,
    UR7E_TWISTS, prod_exp, spatial_jacobian, dls_inverse, order_joint_state,
    min_jerk, min_jerk_rate,
)

rng = np.random.default_rng(0)


def rand_twist(scale=1.0):
    return rng.normal(size=6) * scale


def test_hat_vee_roundtrip():
    w = rng.normal(size=3)
    assert np.allclose(vee(hat(w)), w)
    xi = rand_twist()
    assert np.allclose(vee(hat(xi)), xi)


@pytest.mark.parametrize('angle', [1e-9, 1e-4, 0.5, 2.0, np.pi - 1e-3, np.pi])
def test_so3_log_exp(angle):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = exp_so3(axis * angle)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-6)


def test_se3_log_exp_roundtrip():
    for _ in range(50):
        xi = rand_twist(0.8)
        g = exp_se3(xi)
        assert np.allclose(exp_se3(log_se3(g)), g, atol=1e-8)


@pytest.mark.parametrize('angle', [2e-9, 1e-8, 3e-8, 1e-6, 1e-4, 9e-4, 1.1e-3])
def test_se3_log_small_rotation_is_finite_and_exact(angle):
    """Tiny orientation errors (a converged controller) must not give NaN or a wrong v."""
    axis = np.array([0.6, 0.0, 0.8])
    xi = np.array([0.01, 0.02, 0.03, *(axis * angle)])
    out = log_se3(exp_se3(xi))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, xi, atol=1e-10)


def test_inverse_and_adjoint():
    g = exp_se3(rand_twist())
    assert np.allclose(g @ inverse_se3(g), np.eye(4))
    xi = rand_twist()
    # Ad_g xi  ==  vee(g hat(xi) g^-1)
    assert np.allclose(adjoint(g) @ xi, vee(g @ hat(xi) @ inverse_se3(g)))


def test_quaternion_roundtrip():
    for _ in range(20):
        R = exp_so3(rng.normal(size=3))
        assert np.allclose(quat_to_rot(*rot_to_quat(R)), R, atol=1e-9)


def test_rotation_taking_z_to():
    for a in [np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), rng.normal(size=3)]:
        a = a / np.linalg.norm(a)
        R = rotation_taking_z_to(a)
        assert np.allclose(R @ np.array([0, 0, 1.0]), a)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_rotation_error_angle():
    R = exp_so3([0, 0, 0.3])
    assert np.isclose(rotation_error_angle(R, np.eye(3)), 0.3)


def test_spatial_jacobian_matches_finite_difference():
    th = rng.uniform(-1, 1, size=6)
    J = spatial_jacobian(UR7E_TWISTS, th)
    g0 = make_g(np.eye(3), [0.3, 0.1, 0.4])  # any fixed g_st(0)
    g = prod_exp(UR7E_TWISTS, th) @ g0
    dth = rng.normal(size=6) * 1e-6
    g2 = prod_exp(UR7E_TWISTS, th + dth) @ g0
    # spatial velocity: (g2 - g) g^-1 ~ hat(J dth)
    Vs = vee((g2 - g) @ inverse_se3(g))
    assert np.allclose(Vs, J @ dth, atol=1e-10)


def test_dls_inverse():
    J = spatial_jacobian(UR7E_TWISTS, rng.uniform(-1, 1, size=6))
    V = rand_twist()
    assert np.allclose(J @ (dls_inverse(J, 0.0) @ V), V, atol=1e-8)
    # damping shrinks the solution
    assert np.linalg.norm(dls_inverse(J, 0.5) @ V) <= np.linalg.norm(dls_inverse(J, 0.0) @ V) + 1e-12


def test_order_joint_state():
    names = ['wrist_3_joint', 'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
             'wrist_1_joint', 'wrist_2_joint']
    pos = [6, 1, 2, 3, 4, 5]
    q, qd = order_joint_state(names, pos, pos)
    assert np.allclose(q, [1, 2, 3, 4, 5, 6])
    assert np.allclose(qd, [1, 2, 3, 4, 5, 6])


def test_min_jerk():
    assert min_jerk(0) == 0 and np.isclose(min_jerk(1), 1) and np.isclose(min_jerk(0.5), 0.5)
    assert min_jerk(-1) == 0 and np.isclose(min_jerk(2), 1)
    T = 2.0
    s, ds = 0.3, 1e-6
    num = (min_jerk(s + ds) - min_jerk(s)) / (ds * T)
    assert np.isclose(min_jerk_rate(s, T), num, rtol=1e-4)
