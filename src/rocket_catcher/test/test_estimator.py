"""estimator tests (no ROS). Ported from v3 test/test_rocket_estimator.py; the no-depth weighting test
is gone (no such samples with a point cloud) and the detection-rate test is rewritten for the
arrival-time based rate."""
import numpy as np
import pytest

from rocket_catcher.estimator import EstimatorParams, RocketEstimator
from rocket_catcher.kinematics import exp_so3

FPS = 15.0      # ~ the point-cloud node's rate
UP = np.array([0.0, 0.0, 1.0])
P0 = np.array([0.40, -0.10, 0.50])
V0 = np.array([0.30, -0.20, 0.10])
A0 = np.array([2.0, -1.0, 3.0])


def const_acc(t):
    return P0 + V0 * t + 0.5 * A0 * t * t, V0 + A0 * t


def feed(est, ts, pos_fn, axis_fn=lambda t: UP):
    for t in ts:
        est.add_measurement(t, pos_fn(t), axis_fn(t))


def frames(t0, t1, fps=FPS):
    return np.arange(int(round(t0 * fps)), int(round(t1 * fps)) + 1) / fps


def test_constant_acceleration_recovered_exactly():
    est = RocketEstimator(EstimatorParams(latency_tau=0.0))
    ts = frames(0.0, 0.5, 30.0)
    feed(est, ts, lambda t: const_acc(t)[0])
    s = est.state(ts[-1])
    p, v = const_acc(ts[-1])
    assert s.valid and s.fit_order == 2
    np.testing.assert_allclose(s.position, p, atol=1e-6)
    np.testing.assert_allclose(s.velocity, v, atol=1e-6)
    np.testing.assert_allclose(s.acceleration, A0, atol=1e-6)
    assert s.fit_residual < 1e-9


def test_prediction_ahead_by_tau_and_capped():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 0.5, 30.0)
    feed(est, ts, lambda t: const_acc(t)[0])
    t_now = ts[-1] + 0.02
    s = est.state(t_now)
    pt, vt = const_acc(t_now + p.latency_tau)
    assert s.prediction_horizon == pytest.approx(p.latency_tau)
    np.testing.assert_allclose(s.position, pt, atol=1e-6)
    np.testing.assert_allclose(s.velocity, vt, atol=1e-6)
    s = est.state(ts[-1] + 0.25)
    assert s.stamp == pytest.approx(ts[-1] + p.max_extrapolation)


def test_accel_clamped():
    est = RocketEstimator(EstimatorParams(latency_tau=0.0, max_accel=2.0))
    ts = frames(0.0, 0.5, 30.0)
    feed(est, ts, lambda t: const_acc(t)[0])
    s = est.state(ts[-1])
    assert np.linalg.norm(s.acceleration) == pytest.approx(2.0)
    np.testing.assert_allclose(s.acceleration / 2.0, A0 / np.linalg.norm(A0), atol=1e-9)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_noisy_velocity_error_small(seed):
    """3 mm position noise at 15 Hz -> velocity RMS error < 8 cm/s (v3: < 5 cm/s at 30 Hz)."""
    rng = np.random.default_rng(seed)
    est = RocketEstimator(EstimatorParams(latency_tau=0.0))
    errs = []
    for t in frames(0.0, 6.0):
        est.add_measurement(t, P0 + V0 * t + rng.normal(0.0, 0.003, 3), UP)
        s = est.state(t)
        if t > 0.5:
            assert s.valid
            errs.append(np.linalg.norm(s.velocity - V0))
    assert np.sqrt(np.mean(np.square(errs))) < 0.08


def test_outlier_rejected_then_persistent_jump_accepted():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: P0 + V0 * t)
    dt = 1.0 / FPS
    t = ts[-1] + dt
    jump = np.array([0.0, 0.3, 0.0])
    assert not est.add_measurement(t, P0 + V0 * t + jump, UP)
    t += dt
    assert est.add_measurement(t, P0 + V0 * t, UP)
    for _ in range(p.gate_max_rejections):
        t += dt
        assert not est.add_measurement(t, P0 + V0 * t + jump, UP)
    t += dt
    assert est.add_measurement(t, P0 + V0 * t + jump, UP)
    assert est.state(t).n_points == 1


def test_duplicate_and_nan_ignored():
    est = RocketEstimator()
    assert est.add_measurement(1.0, P0)
    assert not est.add_measurement(1.0, P0)                      # same stamp again
    assert not est.add_measurement(0.9, P0)                      # out of order
    assert not est.add_measurement(1.1, [np.nan, 0, 0])


def test_detection_rate_from_arrival_times():
    est = RocketEstimator()
    ts = frames(0.0, 2.0)
    feed(est, ts, lambda t: P0)
    assert est.frame_period() == pytest.approx(1.0 / FPS, rel=1e-6)
    assert est.state(ts[-1]).detection_rate == pytest.approx(1.0, abs=0.08)
    # every third frame missing: the period estimate stays 1/FPS, the rate drops to ~2/3
    est = RocketEstimator()
    feed(est, [t for k, t in enumerate(ts) if k % 3 != 0], lambda t: P0)
    assert est.frame_period() == pytest.approx(1.0 / FPS, rel=1e-6)
    assert est.state(ts[-1]).detection_rate == pytest.approx(2.0 / 3.0, abs=0.1)
    # nothing for a while: 0
    assert est.state(ts[-1] + 1.0).detection_rate == 0.0
    # before any data: nominal period, rate 0
    assert RocketEstimator().state(0.0).detection_rate == 0.0


def test_rejected_points_lower_the_rate():
    est = RocketEstimator()
    ts = frames(0.0, 1.0)
    feed(est, ts, lambda t: P0)
    for t in frames(1.0 + 1 / FPS, 1.0 + 4 / FPS):
        est.add_measurement(t, P0 + np.array([0.5, 0, 0]), UP)    # rejected by the gate
    assert est.state(1.0 + 4 / FPS).detection_rate < 0.7


def test_valid_lost_reset_timing():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 1.0)
    for k, t in enumerate(ts[:p.min_points]):
        est.add_measurement(t, P0, UP)
        assert est.state(t).valid == (k + 1 >= p.min_points)
    t_last = ts[p.min_points - 1]
    assert est.state(t_last + p.lost_timeout - 0.01).valid
    s = est.state(t_last + p.lost_timeout + 0.01)
    assert not s.valid and s.n_points == p.min_points
    s = est.state(t_last + p.reset_after + 0.01)
    assert not s.valid and s.n_points == 0


def test_never_seen_is_invalid():
    s = RocketEstimator().state(3.0)
    assert not s.valid and s.n_points == 0 and s.measurement_age == np.inf
    np.testing.assert_allclose(s.axis, UP)
    assert s.as_dict()['valid'] is False


def test_tilting_axis_gives_omega():
    est = RocketEstimator()
    w_true = np.array([1.5, 0.0, 0.0])
    a_start = np.array([0.0, -0.3, 1.0]) / np.linalg.norm([0.0, -0.3, 1.0])
    axis_at = lambda t: exp_so3(w_true * t) @ a_start  # noqa: E731
    ts = frames(0.0, 0.5, 30.0)
    feed(est, ts, lambda t: P0, axis_at)
    s = est.state(ts[-1])
    np.testing.assert_allclose(s.angular_velocity, w_true, atol=0.03)
    np.testing.assert_allclose(s.axis, axis_at(s.stamp), atol=6e-3)   # v3: 3e-3 with a 0.25 s window


def test_no_axis_means_straight_up():
    est = RocketEstimator()
    feed(est, frames(0.0, 0.5), lambda t: P0, lambda t: None)
    s = est.state(0.5)
    np.testing.assert_allclose(s.axis, UP)
    np.testing.assert_allclose(s.angular_velocity, 0.0)


def test_axis_sign_alignment():
    est = RocketEstimator()
    a_true = np.array([0.2, 0.1, 0.9])
    a_true /= np.linalg.norm(a_true)
    feed(est, frames(0.0, 0.5, 30.0), lambda t: P0, lambda t: a_true if int(round(t * 30)) % 3 else -a_true)
    s = est.state(0.5)
    np.testing.assert_allclose(s.axis, a_true, atol=1e-9)


def creeping_rocket(est, shift=0.01, n_shift=3, fps=30.0):
    ts = frames(0.0, 0.5, fps)
    for k, t in enumerate(ts):
        off = shift * min(max(k - (len(ts) - 1 - n_shift), 0), n_shift) / n_shift
        est.add_measurement(t, P0 + np.array([0.0, off, 0.0]), UP)
    return ts[-1]


def test_constant_velocity_modes_cap_the_fit_order():
    est = RocketEstimator(EstimatorParams(latency_tau=0.0))
    ts = frames(0.0, 0.5, 30.0)
    feed(est, ts, lambda t: const_acc(t)[0])
    assert est.state(ts[-1]).fit_order == 2
    est.set_mode('CLAMP')
    s = est.state(ts[-1])
    assert s.fit_order == 1 and not np.any(s.acceleration)
    est.set_mode('VERIFY')
    assert est.state(ts[-1]).fit_order == 2


def test_creeping_centroid_gives_small_velocity_in_clamp():
    v = {}
    for mode in ('TRACK', 'CLAMP'):
        est = RocketEstimator(EstimatorParams(latency_tau=0.0))
        est.set_mode(mode)
        v[mode] = float(np.linalg.norm(est.state(creeping_rocket(est)).velocity))
    assert v['TRACK'] > 0.05
    assert v['CLAMP'] < 0.03


def test_detection_rate_with_stamp_jitter():
    """Stamps quantised to 10 ms (gaps 0.06 / 0.07 s) at a true 15 Hz: period ~1/15, rate ~1."""
    est = RocketEstimator()
    ts = np.floor(frames(0.0, 3.0) * 100.0) / 100.0
    feed(est, ts, lambda t: P0)
    assert est.frame_period() == pytest.approx(1.0 / FPS, rel=0.02)
    rates = [est.detection_rate(t) for t in np.arange(1.0, 3.0, 0.01)]
    assert min(rates) > 0.85


def test_detection_rate_counts_processed_frames():
    """Perception processes every other camera frame and finds the rocket in all of them: the rate is 1,
    not the 0.5 the arrival-time estimate would give (lab, 2026-12-03)."""
    est = RocketEstimator(EstimatorParams())
    for k in range(40):
        t = k * (2.0 / 30.0)
        est.add_frame(t)
        est.add_measurement(t, np.array([0.3, 0.5, 0.4]))
    assert est.detection_rate(t) > 0.95


def test_detection_rate_counts_misses():
    est = RocketEstimator(EstimatorParams())
    for k in range(40):
        t = k * 0.05
        est.add_frame(t)
        if k % 2 == 0:
            est.add_measurement(t, np.array([0.3, 0.5, 0.4]))
    assert 0.4 <= est.detection_rate(t) <= 0.6


# ----------------------------------------------------------------------------- swing model (2026-12-04)
import math as _m

from rocket_catcher.estimator import fit_swing, slowest_ahead, swing_timing_ok


def _swing_truth(t, L=0.5, drift=0.05):
    w = _m.sqrt(9.81 / L)
    return np.array([drift * t + 0.08 * _m.cos(w * t), 0.6 + 0.03 * _m.sin(w * t + 0.5), 0.35])


def _run(est, T=5.0, rate=15.0, noise=0.004, seed=0):
    rng = np.random.default_rng(seed)
    t = 0.0
    while t < T:
        est.add_measurement(t, _swing_truth(t) + rng.normal(0.0, noise, 3))
        t += 1.0 / rate
    return t - 1.0 / rate


def test_swing_model_finds_the_line_and_predicts_far_better_than_the_polynomial():
    errs = {}
    for swing in (False, True):
        est = RocketEstimator(EstimatorParams(latency_tau=0.0, swing_model=swing, max_extrapolation=0.6))
        t = _run(est)
        p, _ = est.predict_ahead(t, 0.4)
        errs[swing] = np.linalg.norm(p[:2] - _swing_truth(t + 0.4)[:2])
    est_fit = est.swing_fit()
    assert est_fit is not None and abs(9.81 / est_fit.omega ** 2 - 0.5) < 0.05
    assert errs[True] < 0.03 and errs[True] < 0.3 * errs[False]
    assert est.state(t).model == 'swing'


def test_swing_model_needs_enough_history_and_a_good_fit():
    p = EstimatorParams(swing_model=True)
    assert fit_swing([0.0, 0.1], [[0, 0, 0], [0, 0, 0]], p) is None
    rng = np.random.default_rng(3)
    ts = np.arange(0.0, 1.5, 1 / 15)
    junk = rng.normal(0.0, 0.2, (len(ts), 3))                # random jumps: no swing fits
    assert fit_swing(ts, junk, p) is None
    measured = EstimatorParams(swing_model=True, swing_length=0.5)
    P = np.array([_swing_truth(t, drift=0.0) for t in ts])
    assert abs(fit_swing(ts, P, measured).omega - _m.sqrt(9.81 / 0.5)) < 1e-9


def test_slowest_ahead_and_timing_rule():
    w = 4.0
    pred = lambda h: (np.zeros(3), np.array([0.3 * _m.cos(w * h), 0.0, 0.0]))   # speed 0 at h = pi / 8
    v_lead, t_min = slowest_ahead(pred, lead=0.4)
    assert abs(t_min - _m.pi / 8) < 0.02 and abs(v_lead - 0.3 * abs(_m.cos(1.6))) < 0.01
    assert swing_timing_ok(v_lead, t_min, lead=0.4)                  # 0.39 s vs 0.4 s: go
    v2, t2 = slowest_ahead(pred, lead=0.8)
    assert not swing_timing_ok(v2, t2, lead=0.8)                     # fast at 0.8 s and the minimum is at 0.39
    assert swing_timing_ok(0.05, None, lead=0.8)                     # hanging still: always fine
