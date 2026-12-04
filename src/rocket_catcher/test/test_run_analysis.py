"""run_analysis numeric helpers (no ROS, no bag)."""
import math

import numpy as np

from rocket_catcher.run_analysis import delay_stats, estimate_lag, swing_lengths


def test_delay_stats():
    d = delay_stats([0.0, 1.0, 2.0, 3.0], [0.1, 1.1, 2.2, 3.1])
    assert abs(d['mean'] - 0.125) < 1e-9 and d['n'] == 4
    assert delay_stats([], []) is None


def test_estimate_lag_recovers_a_known_delay():
    t = np.arange(0.0, 5.0, 0.05)
    path = lambda tt: np.column_stack([0.1 * np.sin(2.0 * tt), 0.05 * np.cos(3.0 * tt), 0.0 * tt])
    out = estimate_lag(t, path(t), t, path(t - 0.12))
    assert abs(out['lag'] - 0.12) <= 0.005 and out['rms_at_lag'] < out['rms_at_zero']


def test_swing_lengths_from_a_clean_swing():
    L = 0.6
    w = math.sqrt(9.81 / L)
    t = np.arange(0.0, 5.0, 1 / 15)
    P = np.column_stack([0.07 * np.cos(w * t), 0.6 + 0.0 * t, 0.35 + 0.0 * t])
    Ls = swing_lengths(t, P)
    assert Ls and abs(np.median(Ls) - L) < 0.05
