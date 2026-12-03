"""Tests for controller_core.WorkspacePID (no ROS).

The arm is simulated as a perfect velocity-controlled robot (pure integrator):
    q <- q + qdot dt,      g(q) = prod_exp(UR7E_TWISTS, q) @ G_TCP0
which is what /forward_velocity_controller does to a first approximation.
"""
import numpy as np

from catcher_kinematics import (
    UR7E_TWISTS, dls_inverse, exp_so3, make_g, prod_exp, rotation_error_angle, spatial_jacobian,
)
from rocket_catcher.controller_core import DEFAULT_GAINS, WorkspacePID, pose_error_twist

DT = 0.01  # 100 Hz, the node's default rate_hz

# grasp_tcp at the zero configuration. From UR7E_TWISTS the wrist_3 axis is +y through
# (x, z) = (0.8172, 0.0628), and the wrist_2 axis sits at y = 0.1333. Put the tool frame
# 0.0996 m (wrist_3 flange) + 0.14 m (robot.yaml tcp_xyz) out along that axis with its z
# along the wrist_3 axis, like the real grasp_tcp.
G_TCP0 = make_g(exp_so3([-np.pi / 2, 0.0, 0.0]), [0.8172, 0.1333 + 0.0996 + 0.14, 0.0628])

# A bent-elbow pose well away from singularities (smallest singular value of J_s ~ 0.2).
Q0 = np.array([0.3, -1.3, 1.6, -1.7, 1.4, 0.2])


def fk(q):
    return prod_exp(UR7E_TWISTS, q) @ G_TCP0


def simulate(pid, q, ref, T, dt=DT, use_ff=True):
    """Run the loop for T seconds. ref(t) -> (g_d, V_ff). Returns final q and error history."""
    q = np.array(q, dtype=float)
    pos_err, ang_err = [], []
    for k in range(int(round(T / dt))):
        t = k * dt
        g_d, V_ff = ref(t)
        g = fk(q)
        qdot, _ = pid.step(g_d, V_ff if use_ff else np.zeros(6), g, q, dt)
        q = q + qdot * dt
        g = fk(q)
        g_d_next, _ = ref(t + dt)
        pos_err.append(np.linalg.norm(g_d_next[:3, 3] - g[:3, 3]))
        ang_err.append(rotation_error_angle(g_d_next[:3, :3], g[:3, :3]))
    return q, np.array(pos_err), np.array(ang_err)


def test_starting_pose_is_well_conditioned():
    s = np.linalg.svd(spatial_jacobian(UR7E_TWISTS, Q0), compute_uv=False)
    assert s[-1] > 0.15


# (1) Regulation to a fixed pose ------------------------------------------------------------

def test_converges_to_fixed_pose():
    g0 = fk(Q0)
    g_d = make_g(exp_so3([0.1, -0.15, 0.1]) @ g0[:3, :3], g0[:3, 3] + [0.05, -0.04, 0.06])
    pid = WorkspacePID()
    q, pos_err, ang_err = simulate(pid, Q0, lambda t: (g_d, np.zeros(6)), T=6.0)
    g = fk(q)
    assert np.linalg.norm(g[:3, 3] - g_d[:3, 3]) < 0.002          # 2 mm
    assert rotation_error_angle(g_d[:3, :3], g[:3, :3]) < np.deg2rad(0.5)
    assert pos_err[0] > 0.05                                       # it really started far away


# (2) Tracking a moving reference: feedforward vs none (Lab 7 3.4.2) ------------------------

def circle_reference(g0, radius=0.08, period=3.0, w_spin=(0.0, 0.0, 0.3)):
    """Position on a horizontal circle starting at the current tool position, orientation
    spinning at a constant spatial angular velocity. V_ff = [pdot - w x p; w] (spatial twist)."""
    c = g0[:3, 3] - np.array([radius, 0.0, 0.0])
    om = 2 * np.pi / period
    w = np.array(w_spin)

    def ref(t):
        p = c + radius * np.array([np.cos(om * t), np.sin(om * t), 0.0])
        pdot = radius * om * np.array([-np.sin(om * t), np.cos(om * t), 0.0])
        R = exp_so3(w * t) @ g0[:3, :3]
        return make_g(R, p), np.concatenate([pdot - np.cross(w, p), w])

    return ref


def test_tracks_circle_with_feedforward_and_lags_without():
    ref = circle_reference(fk(Q0))
    T, settle = 6.0, int(1.0 / DT)   # ignore the first second
    _, pos_ff, ang_ff = simulate(WorkspacePID(), Q0, ref, T, use_ff=True)
    _, pos_fb, ang_fb = simulate(WorkspacePID(), Q0, ref, T, use_ff=False)

    ff_pos, fb_pos = pos_ff[settle:].max(), pos_fb[settle:].max()
    ff_ang, fb_ang = ang_ff[settle:].max(), ang_fb[settle:].max()
    # With feedforward: essentially on the reference.
    assert ff_pos < 0.003                       # < 3 mm
    assert ff_ang < np.deg2rad(0.5)
    # Without: the arm must lag to create an error (~ speed / Kp = 0.17 m/s / 3 /s ~ 5 cm).
    assert fb_pos > 0.03
    assert fb_pos > 10 * ff_pos
    assert fb_ang > 10 * ff_ang


# (3) Integrator: reset and anti-windup ----------------------------------------------------

def test_reset_clears_integrator_and_derivative_state():
    g0 = fk(Q0)
    g_d = make_g(g0[:3, :3], g0[:3, 3] + [0.01, 0.0, 0.0])
    pid = WorkspacePID()
    for _ in range(20):
        pid.step(g_d, np.zeros(6), g0, Q0, DT)   # arm "stuck": constant error
    assert np.linalg.norm(pid.nu) > 0
    _, info = pid.step(g_d, np.zeros(6), g0, Q0, DT)
    assert np.linalg.norm(info['terms']['I']) > 0

    pid.reset()
    assert np.all(pid.nu == 0) and pid.eta_prev is None and np.all(pid.d_filt == 0)
    _, info = pid.step(g_d, np.zeros(6), g0, Q0, DT)
    assert np.allclose(info['terms']['I'], 0.0)
    assert np.allclose(info['terms']['D'], 0.0)


def test_integral_is_clamped_anti_windup():
    g0 = fk(Q0)
    g_d = make_g(exp_so3([0.0, 0.0, 0.5]) @ g0[:3, :3], g0[:3, 3] + [0.3, 0.0, 0.0])
    pid = WorkspacePID(alpha=1.0)   # no leak: the worst case for windup
    for _ in range(2000):
        _, info = pid.step(g_d, np.zeros(6), g0, Q0, DT)
    I = info['terms']['I']
    assert np.linalg.norm(I[:3]) <= DEFAULT_GAINS['i_limit_lin'] + 1e-12
    assert np.linalg.norm(I[3:]) <= DEFAULT_GAINS['i_limit_ang'] + 1e-12
    # back-calculation keeps the state itself at the clamp, not growing behind it
    assert np.linalg.norm(DEFAULT_GAINS['Ki_lin'] * pid.nu[:3]) < 2 * DEFAULT_GAINS['i_limit_lin']


# (4) Derivative: no kick, filtered ---------------------------------------------------------

def test_no_derivative_kick_on_first_step():
    g0 = fk(Q0)
    g_d = make_g(g0[:3, :3], g0[:3, 3] + [0.1, 0.0, 0.0])   # big error from the first tick
    pid = WorkspacePID()
    qdot, info = pid.step(g_d, np.zeros(6), g0, Q0, DT)
    assert np.allclose(info['terms']['D'], 0.0)
    assert np.allclose(info['V_s'], pid.Kp * info['eta'])
    J = spatial_jacobian(UR7E_TWISTS, Q0)
    assert np.allclose(qdot, dls_inverse(J, pid.dls_lambda) @ (pid.Kp * info['eta']))


def test_derivative_is_low_pass_filtered():
    g0 = fk(Q0)
    pid = WorkspacePID()
    pid.step(g0, np.zeros(6), g0, Q0, DT)                       # eta = 0, initialises eta_prev
    jump = make_g(g0[:3, :3], g0[:3, 3] + [0.01, 0.0, 0.0])    # 1 cm step in the reference
    _, info = pid.step(jump, np.zeros(6), g0, Q0, DT)
    raw = DEFAULT_GAINS['Kd_lin'] * 0.01 / DT                    # unfiltered D would be 0.05 m/s
    a = DT / (DEFAULT_GAINS['d_filter_tau'] + DT)
    assert np.isclose(info['terms']['D'][0], a * raw)            # only 1/4 of it on this tick
    assert info['terms']['D'][0] < 0.3 * raw


def test_pose_error_twist_moves_g_onto_g_d():
    from catcher_kinematics import exp_se3
    g = fk(Q0)
    g_d = make_g(exp_so3([0.2, 0.1, -0.3]) @ g[:3, :3], g[:3, 3] + [0.1, -0.2, 0.05])
    eta = pose_error_twist(g_d, g)
    assert np.allclose(exp_se3(eta) @ g, g_d, atol=1e-9)


# (5) DLS near a singularity ----------------------------------------------------------------

def test_dls_bounded_near_singularity():
    # q = 0: arm fully stretched (elbow straight) and joints 2, 3, 4, 6 all parallel -> singular.
    lam = DEFAULT_GAINS['dls_lambda']
    for q_sing in (np.zeros(6), np.array([0.0, 0.0, 1e-4, 0.0, 1e-4, 0.0])):
        J = spatial_jacobian(UR7E_TWISTS, q_sing)
        assert np.linalg.svd(J, compute_uv=False)[-1] < 1e-3
        g = fk(q_sing)
        # Ask to move further out along the stretched arm (+x) and to rotate about x:
        # directions the arm can't produce here.
        g_d = make_g(exp_so3([0.2, 0.0, 0.0]) @ g[:3, :3], g[:3, 3] + [0.05, 0.0, 0.0])
        pid = WorkspacePID()
        qdot, info = pid.step(g_d, np.zeros(6), g, q_sing, DT)
        assert np.all(np.isfinite(qdot))
        # every DLS gain sigma / (sigma^2 + lambda^2) <= 1 / (2 lambda)
        assert info['qdot_norm'] <= np.linalg.norm(info['V_s']) / (2 * lam) + 1e-9
        assert info['sigma_min'] < 1e-3

    # Next to the singularity, plain pinv (Lab 7) would command a much larger speed.
    q_near = np.array([0.0, 0.0, 1e-4, 0.0, 1e-4, 0.0])
    J = spatial_jacobian(UR7E_TWISTS, q_near)
    V = np.array([0.05, 0.0, 0.0, 0.2, 0.0, 0.0])
    assert np.linalg.norm(np.linalg.pinv(J) @ V) > 10 * np.linalg.norm(dls_inverse(J, lam) @ V)


def test_info_reports_unclamped_speed():
    g0 = fk(Q0)
    g_d = make_g(g0[:3, :3], g0[:3, 3] + [0.5, 0.0, 0.0])    # huge error -> big command
    qdot, info = WorkspacePID().step(g_d, np.zeros(6), g0, Q0, DT)
    assert np.isclose(info['qdot_norm'], np.linalg.norm(qdot))
    assert np.isclose(info['qdot_max_abs'], np.abs(qdot).max())
    assert info['qdot_max_abs'] > 1.0          # not clamped here (safety_filter's job)
