"""kf_tracker: the grasp-point Kalman filter (no ROS)."""
import math

import numpy as np
import pytest

from rocket_catcher.kf_tracker import GraspTracker, TrackerParams, ou_transition, predict_state


def test_ou_discretisation_matches_numerical_integral():
    tau, dt = 0.35, 0.05
    e, g, q11, q12, q22 = ou_transition(dt, tau)
    # Q = int_0^dt Phi(s) [0 1]^T [0 1] Phi(s)^T ds with Phi(s) = [[1, tau(1-e^{-s/tau})], [0, e^{-s/tau}]]
    n = 20000
    Q = np.zeros((2, 2))
    for k in range(n):
        s = (k + 0.5) * dt / n
        col = np.array([tau * (1 - math.exp(-s / tau)), math.exp(-s / tau)])
        Q += np.outer(col, col) * dt / n
    assert q11 == pytest.approx(Q[0, 0], rel=1e-5)
    assert q12 == pytest.approx(Q[0, 1], rel=1e-5)
    assert q22 == pytest.approx(Q[1, 1], rel=1e-5)
    assert e == pytest.approx(math.exp(-dt / tau)) and g == pytest.approx(tau * (1 - e))


def test_stationary_velocity_variance_is_q_tau_over_2():
    p = TrackerParams()
    x, P = np.zeros(6), np.zeros((6, 6))
    for _ in range(400):
        x, P = predict_state(x, P, 0.05, p.tau, p.q())
    w = p.omega
    assert P[3, 3] == pytest.approx((w * p.swing_amplitude) ** 2 / 2, rel=1e-3)   # RMS velocity of the swing


def swing(t, A=0.10, w=math.sqrt(9.81 / 0.84)):
    return np.array([0.1 + A * math.sin(w * t), 0.55 + 0.3 * A * math.cos(w * t), 0.40]), \
        np.array([A * w * math.cos(w * t), -0.3 * A * w * math.sin(w * t), 0.0])


def test_tracks_a_noisy_swing():
    rng = np.random.default_rng(0)
    tr = GraspTracker()
    errs, verrs = [], []
    for k in range(150):                      # 5 s at 30 Hz
        t = k / 30.0
        p, v = swing(t)
        tr.add_wrist(t, p + rng.normal(0, 0.015, 3))
        if t > 1.0:
            s = tr.state(t)
            errs.append(np.linalg.norm(s.p - p))
            verrs.append(np.linalg.norm(s.v - v))
    assert tr.locked(5.0)
    assert np.sqrt(np.mean(np.square(errs))) < 0.012
    assert np.sqrt(np.mean(np.square(verrs))) < 0.15
    assert 1.5 < tr.mean_nis('wrist') < 4.5


def test_prediction_at_contact_horizon_beats_holding_still():
    rng = np.random.default_rng(1)
    tr = GraspTracker()
    e_kf, e_hold = [], []
    for k in range(150):
        t = k / 30.0
        p, _ = swing(t)
        tr.add_wrist(t, p + rng.normal(0, 0.015, 3))
        if t > 1.0:
            h = 0.35
            e_kf.append(np.linalg.norm(tr.state(t + h).p - swing(t + h)[0]))
            e_hold.append(np.linalg.norm(p - swing(t + h)[0]))
    assert np.mean(e_kf) < 0.6 * np.mean(e_hold)


def test_out_of_order_stamps_give_the_same_estimate():
    rng = np.random.default_rng(2)
    meas = [(k / 30.0, swing(k / 30.0)[0] + rng.normal(0, 0.01, 3)) for k in range(60)]
    trip = [(k / 30.0 + 0.011, swing(k / 30.0 + 0.011)[0][:2] + rng.normal(0, 0.01, 2)) for k in range(60)]
    a, b = GraspTracker(), GraspTracker()
    for tr in (a, b):
        tr.offset, tr.offset_pairs, tr._offset_recent = np.zeros(2), 50, [np.zeros(2)] * 5
    events = sorted([(t, 'w', p) for t, p in meas] + [(t, 't', p) for t, p in trip], key=lambda e: e[0])
    for t, kind, z in events:
        a.add_wrist(t, z) if kind == 'w' else a.add_tripod(t, z, fuse=True)
    # b: tripod points arrive 0.05 s late (out of order with the wrist ones)
    late = sorted([(t, 'w', p, t) for t, p in meas] + [(t, 't', p, t + 0.05) for t, p in trip], key=lambda e: e[3])
    for t, kind, z, _ in late:
        b.add_wrist(t, z) if kind == 'w' else b.add_tripod(t, z, fuse=True)
    sa, sb = a.state(2.1), b.state(2.1)
    assert np.allclose(sa.p, sb.p, atol=1e-9) and np.allclose(sa.P, sb.P, atol=1e-12)


def test_outlier_rejected_and_three_in_a_row_restart():
    tr = GraspTracker()
    for k in range(30):
        tr.add_wrist(k / 30.0, [0.1, 0.5, 0.4])
    tr.add_wrist(1.0, [0.5, 0.5, 0.4])                     # 40 cm jump: rejected
    assert np.linalg.norm(tr.state(1.0).p - [0.1, 0.5, 0.4]) < 0.01
    assert tr.rejected['wrist'] == 1
    tr.add_wrist(1.033, [0.5, 0.5, 0.4])
    tr.add_wrist(1.066, [0.5, 0.5, 0.4])                   # third in a row: re-lock there
    s = tr.state(1.066)
    assert np.linalg.norm(s.p - [0.5, 0.5, 0.4]) < 1e-6 and tr.restarts == 1 and not s.locked


def test_tripod_updates_x_y_only_and_z_keeps_growing():
    tr = GraspTracker()
    for k in range(30):
        tr.add_wrist(k / 30.0, [0.1, 0.5, 0.4])
    tr.offset, tr.offset_pairs, tr._offset_recent = np.zeros(2), 50, [np.zeros(2)] * 5
    pz_before = tr.state(1.3).P[2, 2]
    for k in range(10):
        tr.add_tripod(1.0 + k * 0.033, [0.12, 0.5], fuse=True)
    s = tr.state(1.3)
    assert s.P[2, 2] == pytest.approx(pz_before, rel=1e-9)     # z never measured by the tripod
    assert s.P[0, 0] < pz_before                                 # x is
    assert s.age_wrist > 0.3 and s.age_tripod < 0.01


def test_offset_is_learned_while_hovering_and_then_removes_the_bias():
    rng = np.random.default_rng(3)
    tr = GraspTracker()
    bias = np.array([0.02, -0.01])                 # tripod reads 2 cm / -1 cm off (it sees the bottom cap)
    for k in range(90):
        t = k / 30.0
        p, _ = swing(t, A=0.05)
        tr.add_wrist(t, p + rng.normal(0, 0.01, 3))
        tr.add_tripod(t + 0.005, swing(t + 0.005, A=0.05)[0][:2] - bias + rng.normal(0, 0.01, 2), learn=True)
    assert tr.offset_ok()
    assert np.allclose(tr.offset, bias, atol=0.006)
    # wrist goes blind; the tripod alone (offset-corrected) keeps the x, y estimate unbiased
    errs = []
    for k in range(90, 105):
        t = k / 30.0
        tr.add_tripod(t, swing(t, A=0.05)[0][:2] - bias + rng.normal(0, 0.01, 2), fuse=True)
        errs.append(tr.state(t).p[:2] - swing(t, A=0.05)[0][:2])
    assert np.linalg.norm(np.mean(errs, axis=0)) < 0.008


def test_implausible_offset_disables_the_tripod():
    tr = GraspTracker()
    for k in range(60):
        t = k / 30.0
        tr.add_wrist(t, [0.1, 0.5, 0.4])
        tr.add_tripod(t + 0.005, [0.1 + 0.08, 0.5], learn=True)    # 8 cm off: calibration is wrong
    assert not tr.offset_ok() and 'NOT usable' in tr.offset_note()
    x_before = tr.state(2.0).p[0]
    tr.add_tripod(2.0, [0.18, 0.5], fuse=True)
    assert tr.state(2.0).p[0] == pytest.approx(x_before)


def test_lock_needs_time_and_points():
    tr = GraspTracker()
    tr.add_wrist(0.0, [0, 0.5, 0.4])
    tr.add_wrist(0.033, [0, 0.5, 0.4])
    assert not tr.locked(0.033)
    for k in range(2, 12):
        tr.add_wrist(k / 30.0, [0, 0.5, 0.4])
    assert tr.locked(11 / 30.0)


def test_pendulum_q_matches_fine_integration():
    from rocket_catcher.kf_tracker import pendulum_phi, pendulum_q
    w, h, qa, qc = 3.4, 0.07, 0.01, 0.002
    n = 4000
    Q = sum(pendulum_phi((k + 0.5) * h / n, w) @ np.diag([0, qa, qc]) @ pendulum_phi((k + 0.5) * h / n, w).T
            for k in range(n)) * h / n
    assert np.allclose(pendulum_q(h, w, qa, qc), Q, rtol=1e-6, atol=1e-14)


def test_pendulum_model_predicts_a_swing_better_than_constant_velocity():
    errs = {}
    for model in ('cv', 'pendulum'):
        rng = np.random.default_rng(4)
        tr = GraspTracker(TrackerParams(motion_model=model))
        e = []
        for k in range(240):
            t = k / 30.0
            tr.add_wrist(t, swing(t)[0] + rng.normal(0, 0.015, 3))
            if t > 2.0:
                e.append(np.linalg.norm((tr.state(t + 0.35).p - swing(t + 0.35)[0])[:2]))
        errs[model] = np.mean(e)
    assert errs['pendulum'] < 0.03 and errs['pendulum'] < 0.5 * errs['cv']
