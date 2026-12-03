"""Tests for fake_rocket_core (run: python3 -m pytest -q test/test_fake_rocket.py)."""
import numpy as np
import pytest

from rocket_catcher.fake_rocket_core import PATTERNS, FakeRocket, noisy_measurement

DT = 0.01   # 100 Hz, the rate the node publishes RocketState at


def make(pattern, **kw):
    return FakeRocket(pattern=pattern, center=(0.0, 0.55, 0.45), amplitude=0.10, period=4.0, seed=3,
                      jerk_interval=1.0, **kw)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_continuous_and_unit_axis(pattern):
    fr = make(pattern)
    ts = np.arange(0.0, 20.0, 0.001)
    P = np.array([fr.position_axis(t)[0] for t in ts])
    A = np.array([fr.position_axis(t)[1] for t in ts])
    steps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    assert steps.max() < 2.0 * 0.001                       # < 2 m/s anywhere: no jumps
    assert np.allclose(np.linalg.norm(A, axis=1), 1.0)
    assert np.all(A[:, 2] > 0.5)                           # axis points up
    assert np.max(np.linalg.norm(np.diff(A, axis=0), axis=1)) < 0.01
    assert np.max(np.linalg.norm(P - np.array([0.0, 0.55, 0.45]), axis=1)) < 0.35


@pytest.mark.parametrize('pattern', PATTERNS)
def test_velocity_acceleration_omega_match_finite_differences(pattern):
    fr = make(pattern)
    h = 1e-3
    for t in np.linspace(0.3, 19.7, 60):
        s = fr.state(t)
        p_plus, a_plus = fr.position_axis(t + h)
        p_minus, a_minus = fr.position_axis(t - h)
        v_fd = (p_plus - p_minus) / (2 * h)
        a_fd = (p_plus - 2 * s['position'] + p_minus) / h**2
        adot_fd = (a_plus - a_minus) / (2 * h)
        assert np.allclose(s['velocity'], v_fd, atol=1e-3)
        assert np.allclose(s['acceleration'], a_fd, atol=0.05 + 0.01 * np.linalg.norm(a_fd))
        # tilt rate: adot = w x a, w perpendicular to a (no spin)
        assert np.allclose(np.cross(s['angular_velocity'], s['axis']), adot_fd, atol=1e-3)
        assert abs(s['angular_velocity'] @ s['axis']) < 1e-9


@pytest.mark.parametrize('pattern', PATTERNS)
def test_velocity_matches_100hz_samples(pattern):
    """What a subscriber would see: the reported velocity integrates to the published positions."""
    fr = make(pattern)
    ts = np.arange(0.0, 10.0, DT)
    S = [fr.state(t) for t in ts]
    P = np.array([s['position'] for s in S])
    V = np.array([s['velocity'] for s in S])
    trap = P[0] + np.concatenate([[np.zeros(3)], np.cumsum(0.5 * (V[1:] + V[:-1]) * DT, axis=0)])
    assert np.max(np.linalg.norm(trap - P, axis=1)) < 2e-3


def test_analytic_line_and_circle():
    fr = make('circle')
    for t in (0.0, 1.3, 2.9):
        s = fr.state(t)
        assert np.isclose(np.linalg.norm(s['velocity']), 2 * np.pi * 0.10 / 4.0, rtol=1e-6)
        assert np.isclose(np.linalg.norm(s['acceleration']), 0.10 * (2 * np.pi / 4.0) ** 2, rtol=1e-4)
        assert np.isclose(np.linalg.norm(s['position'][:2] - [0.0, 0.55]), 0.10)
    fr = make('line')
    s = fr.state(0.0)
    assert np.allclose(s['velocity'], [0.10 * 2 * np.pi / 4.0, 0, 0], atol=1e-8)
    s = make('static').state(5.0)
    assert np.allclose(s['velocity'], 0) and np.allclose(s['axis'], [0, 0, 1])


def test_pendulum_axis_points_to_pivot():
    fr = make('pendulum', pendulum_length=0.6)
    for t in (0.7, 3.1, 11.0):
        p, a = fr.position_axis(t)
        pivot = np.array([0.0, 0.55, 0.45 + 0.6])
        assert np.isclose(np.linalg.norm(pivot - p), 0.6)
        assert np.allclose(a, (pivot - p) / 0.6)


def test_jerky_is_seeded_and_has_quick_moves():
    a, b, c = make('jerky'), make('jerky'), FakeRocket(pattern='jerky', seed=4)
    assert np.allclose(a.position_axis(7.3)[0], b.position_axis(7.3)[0])
    assert not np.allclose(a.position_axis(7.3)[0], c.position_axis(7.3)[0])
    speeds = [np.linalg.norm(a.state(t)['velocity']) for t in np.arange(0, 20, 0.01)]
    assert max(speeds) > 0.4          # some quick moves
    assert len(a.jerks) > 3


def test_noisy_measurement_noise_and_dropout():
    fr = make('static')
    rng = np.random.default_rng(0)
    ms = [noisy_measurement(fr.state(0.0), rng, noise_std=0.003, dropout_prob=0.2) for _ in range(4000)]
    det = [m for m in ms if m['detected']]
    assert abs(1 - len(det) / len(ms) - 0.2) < 0.03
    err = np.array([m['position'] for m in det]) - np.array([0.0, 0.55, 0.45])
    assert np.allclose(err.std(axis=0), 0.003, rtol=0.1)
    assert np.all([m['axis'][2] > 0 for m in det])


def test_bad_pattern_rejected():
    with pytest.raises(ValueError):
        FakeRocket(pattern='zigzag')
