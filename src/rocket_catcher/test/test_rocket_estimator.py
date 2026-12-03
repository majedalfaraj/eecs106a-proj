"""Tests for rocket_catcher.estimator_core (no ROS needed).

Run:  cd /tmp/claude-0/ws/src/rocket_catcher && python3 -m pytest -q test/test_rocket_estimator.py
"""
import numpy as np
import pytest

from catcher_kinematics import exp_so3
from rocket_catcher.estimator_core import EstimatorParams, RocketEstimator

FPS = 30.0
UP = np.array([0.0, 0.0, 1.0])

P0 = np.array([0.40, -0.10, 0.50])
V0 = np.array([0.30, -0.20, 0.10])
A0 = np.array([2.0, -1.0, 3.0])


def const_acc(t):
    return P0 + V0 * t + 0.5 * A0 * t * t, V0 + A0 * t


def feed(est, ts, pos_fn, axis_fn=lambda t: UP, depth_valid=True):
    for t in ts:
        est.add_measurement(t, True, pos_fn(t), axis_fn(t), depth_valid)


def frames(t0, t1):
    return np.arange(int(round(t0 * FPS)), int(round(t1 * FPS)) + 1) / FPS


def test_constant_acceleration_recovered_exactly():
    est = RocketEstimator(EstimatorParams(latency_tau=0.0))
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: const_acc(t)[0])
    s = est.state(ts[-1])
    p, v = const_acc(ts[-1])
    assert s.valid and s.fit_order == 2
    np.testing.assert_allclose(s.position, p, atol=1e-6)
    np.testing.assert_allclose(s.velocity, v, atol=1e-6)
    np.testing.assert_allclose(s.acceleration, A0, atol=1e-6)
    assert s.fit_residual < 1e-9


def test_prediction_ahead_by_tau_matches_truth():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: const_acc(t)[0])
    t_now = ts[-1] + 0.02                       # 20 ms after the newest image
    s = est.state(t_now)
    pt, vt = const_acc(t_now + p.latency_tau)
    assert s.prediction_horizon == pytest.approx(p.latency_tau)
    assert s.stamp == pytest.approx(t_now + p.latency_tau)
    np.testing.assert_allclose(s.position, pt, atol=1e-6)
    np.testing.assert_allclose(s.velocity, vt, atol=1e-6)

    # Extrapolation is capped at max_extrapolation past the newest sample.
    t_now = ts[-1] + 0.25
    s = est.state(t_now)
    assert s.valid
    assert s.stamp == pytest.approx(ts[-1] + p.max_extrapolation)
    assert s.prediction_horizon == pytest.approx(p.max_extrapolation - 0.25)
    np.testing.assert_allclose(s.position, const_acc(ts[-1] + p.max_extrapolation)[0], atol=1e-6)


def test_accel_clamped():
    """|a0| (3.7 m/s^2 here) is clamped to max_accel; p0, v0 are refit with the clamped a0."""
    est = RocketEstimator(EstimatorParams(latency_tau=0.0, max_accel=2.0))
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: const_acc(t)[0])
    s = est.state(ts[-1])
    assert s.valid and s.n_points == 8
    assert np.linalg.norm(s.acceleration) == pytest.approx(2.0)
    np.testing.assert_allclose(s.acceleration / 2.0, A0 / np.linalg.norm(A0), atol=1e-9)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_noisy_velocity_error_small(seed):
    """sigma = 3 mm position noise at 30 Hz -> velocity RMS error < 5 cm/s (3D)."""
    rng = np.random.default_rng(seed)
    est = RocketEstimator(EstimatorParams(latency_tau=0.0))
    errs = []
    for t in frames(0.0, 6.0):
        p_true = P0 + V0 * t
        est.add_measurement(t, True, p_true + rng.normal(0.0, 0.003, 3), UP, True)
        s = est.state(t)
        if t > 0.5:
            assert s.valid
            errs.append(np.linalg.norm(s.velocity - V0))
    assert np.sqrt(np.mean(np.square(errs))) < 0.05


def test_outlier_rejected_then_persistent_jump_accepted():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: P0 + V0 * t)
    dt = 1.0 / FPS
    t = ts[-1] + dt
    jump = np.array([0.0, 0.3, 0.0])

    # A single wild detection is rejected and the next good one is accepted.
    assert not est.add_measurement(t, True, P0 + V0 * t + jump, UP, True)
    s = est.state(t)
    np.testing.assert_allclose(s.measured_position, P0 + V0 * ts[-1], atol=1e-9)
    t += dt
    assert est.add_measurement(t, True, P0 + V0 * t, UP, True)

    # The rocket really jumps: gate_max_rejections rejections, then the window re-locks.
    for _ in range(p.gate_max_rejections):
        t += dt
        assert not est.add_measurement(t, True, P0 + V0 * t + jump, UP, True)
    t += dt
    assert est.add_measurement(t, True, P0 + V0 * t + jump, UP, True)
    assert est.state(t).n_points == 1
    for _ in range(p.min_points - 1):
        t += dt
        assert est.add_measurement(t, True, P0 + V0 * t + jump, UP, True)
    s = est.state(t)
    assert s.valid
    np.testing.assert_allclose(s.measured_position, P0 + V0 * t + jump, atol=1e-9)


def test_no_depth_samples_down_weighted():
    """Static rocket; every other sample has no depth and is 3 cm off. Down-weighting pulls the
    estimate toward the good samples; the bad ones are still accepted (inside the 5 cm gate)."""
    bias = np.array([0.0, 0.0, 0.03])

    def run(w_nodepth):
        est = RocketEstimator(EstimatorParams(latency_tau=0.0, no_depth_weight=w_nodepth))
        accepted = []
        for k, t in enumerate(frames(0.0, 0.5)):
            good = (k % 2 == 0)
            accepted.append(est.add_measurement(t, True, P0 if good else P0 + bias, UP, good))
        assert all(accepted)
        return np.linalg.norm(est.state(t).position - P0)

    err_weighted, err_equal = run(0.3), run(1.0)
    assert err_weighted < 0.6 * err_equal
    assert err_weighted < 0.012


def test_detection_rate_with_gaps():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 2.0)
    for k, t in enumerate(ts):
        est.add_measurement(t, k % 3 != 0, P0, UP, True)     # every third frame missed
    assert est.state(ts[-1]).detection_rate == pytest.approx(2.0 / 3.0, abs=0.07)

    # Camera sees nothing for a while: rate falls to 0.
    for t in frames(2.0 + 1 / FPS, 2.6):
        est.add_measurement(t, False)
    assert est.state(2.6).detection_rate == 0.0
    # No frames at all in the window (camera dead): 0, not stale.
    assert est.state(5.0).detection_rate == 0.0

    # Rejected detections do not count as detections.
    est2 = RocketEstimator(p)
    feed(est2, frames(0.0, 0.5), lambda t: P0)
    for t in frames(0.5 + 1 / FPS, 0.5 + 4 / FPS):
        est2.add_measurement(t, True, P0 + np.array([0.5, 0, 0]), UP, True)
    t_end = 0.5 + 4 / FPS
    n_frames = sum(1 for t in frames(0.0, t_end) if t > t_end - p.detection_window)
    assert est2.state(t_end).detection_rate == pytest.approx((n_frames - 4) / n_frames)


def test_valid_lost_reset_timing():
    p = EstimatorParams()
    est = RocketEstimator(p)
    ts = frames(0.0, 0.2)
    for k, t in enumerate(ts[:p.min_points]):
        est.add_measurement(t, True, P0, UP, True)
        assert est.state(t).valid == (k + 1 >= p.min_points)
    t_last = ts[p.min_points - 1]
    s = est.state(t_last + p.lost_timeout - 0.01)
    assert s.valid and s.measurement_age == pytest.approx(p.lost_timeout - 0.01)
    s = est.state(t_last + p.lost_timeout + 0.01)
    assert not s.valid and s.n_points == p.min_points        # lost, but window kept
    s = est.state(t_last + p.reset_after + 0.01)
    assert not s.valid and s.n_points == 0                    # window cleared
    assert s.measurement_age == pytest.approx(p.reset_after + 0.01)
    # Tracking restarts from scratch.
    t = t_last + p.reset_after + 0.05
    est.add_measurement(t, True, P0 + 1.0, UP, True)
    assert est.state(t).n_points == 1 and not est.state(t).valid


def test_never_seen_is_invalid():
    s = RocketEstimator().state(3.0)
    assert not s.valid and s.n_points == 0 and s.measurement_age == np.inf
    np.testing.assert_allclose(s.axis, UP)


def test_tilting_axis_gives_omega():
    p = EstimatorParams()
    est = RocketEstimator(p)
    w_true = np.array([1.5, 0.0, 0.0])                 # tilt about x, perpendicular to the axis
    a_start = np.array([0.0, -0.3, 1.0]) / np.linalg.norm([0.0, -0.3, 1.0])
    axis_at = lambda t: exp_so3(w_true * t) @ a_start
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: P0, axis_at)
    s = est.state(ts[-1])
    np.testing.assert_allclose(s.angular_velocity, w_true, atol=0.03)
    # Axis is predicted forward to the state's time.
    np.testing.assert_allclose(s.axis, axis_at(s.stamp), atol=2e-3)


def test_spin_about_axis_is_unobservable():
    est = RocketEstimator()
    w_true = np.array([0.0, 0.0, 2.0])                 # pure spin about a vertical rocket
    feed(est, frames(0.0, 0.5), lambda t: P0, lambda t: exp_so3(w_true * t) @ UP)
    np.testing.assert_allclose(est.state(0.5).angular_velocity, 0.0, atol=1e-9)


def test_axis_sign_alignment():
    est = RocketEstimator()
    a_true = np.array([0.2, 0.1, 0.9])
    a_true /= np.linalg.norm(a_true)
    # Detector flips the sign on some frames (nearly symmetric blob).
    feed(est, frames(0.0, 0.5), lambda t: P0,
         lambda t: a_true if int(round(t * FPS)) % 3 else -a_true)
    s = est.state(0.5)
    np.testing.assert_allclose(s.axis, a_true, atol=1e-9)
    np.testing.assert_allclose(s.angular_velocity, 0.0, atol=1e-9)


# ----------------------------------------------------------------------------- constant velocity in APPROACH / CLAMP
def creeping_rocket(est, shift=0.006, n_shift=3):
    """Static rocket whose visible centroid creeps by `shift` over the last n_shift frames (the gripper
    starts to cover it). Returns the newest image time."""
    ts = frames(0.0, 0.5)
    for k, t in enumerate(ts):
        off = shift * min(max(k - (len(ts) - 1 - n_shift), 0), n_shift) / n_shift
        est.add_measurement(t, True, P0 + np.array([0.0, off, 0.0]), UP, True)
    return ts[-1]


def test_constant_velocity_modes_cap_the_fit_order():
    assert EstimatorParams().constant_velocity_modes == ('CLAMP',)
    est = RocketEstimator(EstimatorParams(latency_tau=0.0, constant_velocity_modes=('APPROACH', 'CLAMP')))
    ts = frames(0.0, 0.5)
    feed(est, ts, lambda t: const_acc(t)[0])
    assert est.state(ts[-1]).fit_order == 2           # no mode known: quadratic as before
    est.set_mode('TRACK')
    assert est.state(ts[-1]).fit_order == 2
    for mode in ('APPROACH', 'CLAMP'):
        est.set_mode(mode)
        s = est.state(ts[-1])
        assert s.fit_order == 1 and not np.any(s.acceleration)
    est.set_mode('VERIFY')
    assert est.state(ts[-1]).fit_order == 2           # cache dropped on every mode change
    est = RocketEstimator(EstimatorParams(latency_tau=0.0, constant_velocity_modes=('TRACK',)))
    feed(est, ts, lambda t: const_acc(t)[0])
    est.set_mode('APPROACH')
    assert est.state(ts[-1]).fit_order == 2
    est.set_mode('TRACK')
    assert est.state(ts[-1]).fit_order == 1


def test_creeping_centroid_gives_small_velocity_in_approach():
    """~6 mm centroid creep in the last frames: the quadratic fit reads a velocity close to the readiness
    relative_speed_max (0.10 m/s); the constant-velocity fit (CLAMP by default) stays far below it."""
    v = {}
    for mode in ('TRACK', 'APPROACH', 'CLAMP'):
        est = RocketEstimator(EstimatorParams(latency_tau=0.0))      # default: CLAMP only
        est.set_mode(mode)
        t = creeping_rocket(est)
        v[mode] = float(np.linalg.norm(est.state(t).velocity))
    assert v['TRACK'] > 0.05 and v['APPROACH'] == pytest.approx(v['TRACK'])
    assert v['CLAMP'] < 0.03
    assert v['CLAMP'] < 0.4 * v['TRACK']
    est = RocketEstimator(EstimatorParams(latency_tau=0.0, constant_velocity_modes=('APPROACH', 'CLAMP')))
    est.set_mode('APPROACH')
    assert float(np.linalg.norm(est.state(creeping_rocket(est)).velocity)) < 0.03
