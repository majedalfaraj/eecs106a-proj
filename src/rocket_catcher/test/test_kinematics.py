"""Kinematics tests (no ROS). Ported from v3 catcher_kinematics/test/test_kinematics.py, adapted to the lab
function names, plus the lab 7 kin_func_skeleton self-test vectors and checks of UR7E_TWISTS against the
course URDF (lab3 ur7e_flattened.urdf) and the hw4/hw7 DH-base twists.

Run:  cd src/rocket_catcher && python3 -m pytest -q test
"""
import numpy as np
import pytest

from rocket_catcher.kinematics import (
    R3_to_so3, so3_to_R3, twist_to_se3, se3_to_twist, twist_to_SE3, SE3_to_se3, forward_kinematics,
    inverse_SE3, adjoint, spatial_jacobian, exp_so3, log_so3, rotation_error_angle, make_g,
    quat_to_rot, rot_to_quat, dls_inverse, order_joint_state, min_jerk, min_jerk_rate,
    spatial_twist, point_velocity, transform_point, UR7E_TWISTS, UR7E_JOINT_NAMES, axis_angle_to_SO3,
)

rng = np.random.default_rng(0)


def rand_twist(scale=1.0):
    return rng.normal(size=6) * scale


# ----------------------------------------------------------------------------- lab 7 kin_func_skeleton vectors
def test_lab_kin_func_vectors():
    """The expected values from the __main__ block of lab 7 kin_func_skeleton.py."""
    assert np.allclose(R3_to_so3(np.array([1.0, 2, 3])), [[0, -3, 2], [3, 0, -1], [-2, 1, 0]])
    assert np.allclose(so3_to_R3(np.array([[0., -3., 2.], [3., 0., -1.], [-2., 1., 0.]])), [1, 2, 3])
    assert np.allclose(axis_angle_to_SO3(np.array([2.0, 1, 3]), 0.587),
                       [[-0.1325, -0.4234, 0.8962], [0.8765, -0.4723, -0.0935], [0.4629, 0.7731, 0.4337]],
                       rtol=1e-3, atol=1e-4)
    assert np.allclose(twist_to_se3(np.array([2.0, 1, 3, 5, 4, 2])),
                       [[0, -2, 4, 2], [2, 0, -5, 1], [-4, 5, 0, 3], [0, 0, 0, 0]])
    assert np.allclose(twist_to_SE3(np.array([2.0, 1, 3, 5, 4, 2]), 0.658),
                       [[0.4249, 0.8601, -0.2824, 1.7814], [0.2901, 0.1661, 0.9425, 0.9643],
                        [0.8575, -0.4824, -0.179, 0.1978], [0, 0, 0, 1]], rtol=1e-3, atol=1e-4)
    xi = np.array([[2.0, 1, 3, 5, 4, 6], [5, 3, 1, 1, 3, 2], [1, 3, 4, 5, 2, 4]]).T
    assert np.allclose(forward_kinematics(xi, np.array([0.658, 0.234, 1.345])),
                       [[0.4392, 0.4998, 0.7466, 7.6936], [0.6599, -0.7434, 0.1095, 2.8849],
                        [0.6097, 0.4446, -0.6562, 3.3598], [0, 0, 0, 1]], rtol=1e-3, atol=1e-4)


# ----------------------------------------------------------------------------- v3 tests, lab names
def test_hat_vee_roundtrip():
    w = rng.normal(size=3)
    assert np.allclose(so3_to_R3(R3_to_so3(w)), w)
    xi = rand_twist()
    assert np.allclose(se3_to_twist(twist_to_se3(xi)), xi)


@pytest.mark.parametrize('angle', [1e-9, 1e-4, 0.5, 2.0, np.pi - 1e-3, np.pi])
def test_so3_log_exp(angle):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = exp_so3(axis * angle)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-6)


def test_se3_log_exp_roundtrip():
    """The lab's SE3_to_se3 (scipy logm) inverts twist_to_SE3."""
    for _ in range(30):
        xi = rand_twist(0.8)
        g = twist_to_SE3(xi, 1.0)
        assert np.allclose(twist_to_SE3(se3_to_twist(SE3_to_se3(g)), 1.0), g, atol=1e-8)


@pytest.mark.parametrize('angle', [1e-8, 1e-6, 1e-4, 1e-3])
def test_lab_error_twist_small_rotation_is_finite(angle):
    """A converged controller has tiny orientation errors: the lab's find_error (logm) must stay finite."""
    axis = np.array([0.6, 0.0, 0.8])
    xi = np.array([0.01, 0.02, 0.03, *(axis * angle)])
    out = se3_to_twist(SE3_to_se3(twist_to_SE3(xi, 1.0)))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, xi, atol=1e-8)


def test_inverse_and_adjoint():
    g = twist_to_SE3(rand_twist(), 1.0)
    assert np.allclose(g @ inverse_SE3(g), np.eye(4))
    xi = rand_twist()
    assert np.allclose(adjoint(g) @ xi, se3_to_twist(g @ twist_to_se3(xi) @ inverse_SE3(g)))


def test_quaternion_roundtrip():
    for _ in range(20):
        R = exp_so3(rng.normal(size=3))
        assert np.allclose(quat_to_rot(*rot_to_quat(R)), R, atol=1e-9)
    # lab 7: "Gripper pointing down corresponds to quaternion [0, 1, 0, 0]" -> wrist z points down
    assert np.allclose(quat_to_rot(0.0, 1.0, 0.0, 0.0) @ [0, 0, 1.0], [0, 0, -1.0])


def test_rotation_error_angle():
    assert np.isclose(rotation_error_angle(exp_so3([0, 0, 0.3]), np.eye(3)), 0.3)


def test_spatial_jacobian_matches_finite_difference():
    th = rng.uniform(-1, 1, size=6)
    J = spatial_jacobian(UR7E_TWISTS, th)
    g0 = make_g(np.eye(3), [0.3, 0.1, 0.4])
    g = forward_kinematics(UR7E_TWISTS, th) @ g0
    dth = rng.normal(size=6) * 1e-6
    g2 = forward_kinematics(UR7E_TWISTS, th + dth) @ g0
    Vs = se3_to_twist((g2 - g) @ inverse_SE3(g))
    assert np.allclose(Vs, J @ dth, atol=1e-10)


def test_spatial_twist_is_frame_independent():
    """Why main.py may control wrist_3_link for a grasp_tcp goal: the spatial error twist and the spatial
    velocity of the wrist and of the tcp (wrist moved 0.14 m along z) are identical."""
    G_tcp = make_g(np.eye(3), [0, 0, 0.14])
    g_w = twist_to_SE3(rand_twist(0.5), 1.0)
    gd_w = twist_to_SE3(rand_twist(0.5), 1.0)
    e_w = se3_to_twist(SE3_to_se3(gd_w @ inverse_SE3(g_w)))
    e_tcp = se3_to_twist(SE3_to_se3((gd_w @ G_tcp) @ inverse_SE3(g_w @ G_tcp)))
    assert np.allclose(e_w, e_tcp, atol=1e-9)
    # and the tcp point velocity from the spatial twist matches finite differences
    th = rng.uniform(-1, 1, 6)
    qd = rng.normal(size=6)
    g0 = make_g(exp_so3([0.3, -0.2, 0.1]), [0.8, 0.2, 0.06])
    V = spatial_jacobian(UR7E_TWISTS, th) @ qd
    h = 1e-6
    p = lambda q: (forward_kinematics(UR7E_TWISTS, q) @ g0 @ G_tcp)[:3, 3]  # noqa: E731
    assert np.allclose(point_velocity(V, p(th)), (p(th + h * qd) - p(th - h * qd)) / (2 * h), atol=1e-6)


def test_spatial_twist_helpers():
    p, pdot, w = np.array([0.3, 0.2, 0.1]), np.array([0.1, 0, 0]), np.array([0, 0, 1.0])
    assert np.allclose(point_velocity(spatial_twist(p, pdot, w), p), pdot)
    assert np.allclose(transform_point(make_g(np.eye(3), [1, 2, 3]), [1, 0, 0]), [2, 2, 3])


def test_dls_inverse():
    J = spatial_jacobian(UR7E_TWISTS, rng.uniform(-1, 1, size=6))
    V = rand_twist()
    assert np.allclose(J @ (dls_inverse(J, 0.0) @ V), V, atol=1e-8)
    assert np.allclose(dls_inverse(J, 0.0), np.linalg.pinv(J))          # lab 7 uses pinv
    assert np.linalg.norm(dls_inverse(J, 0.5) @ V) <= np.linalg.norm(dls_inverse(J, 0.0) @ V) + 1e-12


def test_order_joint_state():
    names = ['wrist_3_joint', 'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
             'wrist_1_joint', 'wrist_2_joint']
    pos = [6, 1, 2, 3, 4, 5]
    q, qd = order_joint_state(names, pos, pos)
    assert np.allclose(q, [1, 2, 3, 4, 5, 6]) and np.allclose(qd, [1, 2, 3, 4, 5, 6])
    assert UR7E_JOINT_NAMES[0] == 'shoulder_pan_joint' and UR7E_JOINT_NAMES[-1] == 'wrist_3_joint'


def test_min_jerk():
    assert min_jerk(0) == 0 and np.isclose(min_jerk(1), 1) and np.isclose(min_jerk(0.5), 0.5)
    assert min_jerk(-1) == 0 and np.isclose(min_jerk(2), 1)
    T, s, ds = 2.0, 0.3, 1e-6
    assert np.isclose(min_jerk_rate(s, T), (min_jerk(s + ds) - min_jerk(s)) / (ds * T), rtol=1e-4)


# ----------------------------------------------------------------------------- UR7E_TWISTS against course data
# hw4/ur7e_model.py and hw7/ur7e_model.py: the same twists in the DH "base" frame
# ("ROS base_link differs from the course DH base by a half-turn about z").
HW_TWISTS_DH = np.array([
    [0.0, 0.1625, 0.1625, 0.1625, 0.1333, 0.0628],
    [0.0, 0.0, 0.0, 0.0, -0.8172, 0.0],
    [0.0, 0.0, 0.4250, 0.8172, 0.0, 0.8172],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, -1.0, -1.0, 0.0, -1.0],
    [1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
])
# lab3/src/forward_kinematics/urdf/ur7e_flattened.urdf: joint origins and axes in base_link at zero.
URDF_JOINTS = [((0.0, 0.0, 0.1625), (0, 0, 1)), ((0.0, 0.0, 0.1625), (0, 1, 0)),
               ((0.425, 0.0, 0.1625), (0, 1, 0)), ((0.817, 0.1333, 0.1625), (0, 1, 0)),
               ((0.817, 0.1333, 0.06285), (0, 0, -1)), ((0.817, 0.233, 0.06285), (0, 1, 0))]


def test_lab7_twists_are_hw_twists_in_base_link():
    Rz_pi = make_g(exp_so3([0, 0, np.pi]), [0, 0, 0])
    assert np.allclose(adjoint(Rz_pi) @ HW_TWISTS_DH, UR7E_TWISTS, atol=1e-9)


def test_lab7_twists_match_the_course_urdf():
    for i, (q, w) in enumerate(URDF_JOINTS):
        w = np.array(w, float)
        v = -np.cross(w, q)
        assert np.allclose(UR7E_TWISTS[:, i], np.concatenate([v, w]), atol=6e-4), i
