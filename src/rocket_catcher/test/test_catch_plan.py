"""catch_plan: grasp point, move-in timing from the motion budget, the close check (no ROS)."""
import math

import numpy as np
import pytest

from rocket_catcher.catch_plan import (AxisFilter, CloseParams, StandoffProfile, approach_time, close_check,
                                       close_text, gripper_axes, grasp_point_from_top, interval_probability,
                                       predicted_relative, quintic, QUINTIC_PEAK_A, QUINTIC_PEAK_V)
from rocket_catcher.grasp_reference import build_grasp_rotation

L = 0.165
UP = np.array([0.0, 0.0, 1.0])
R = build_grasp_rotation(UP, np.array([0.0, 1.0, 0.0]), 'z', '-x')     # approaching along +y, level jaws


def test_grasp_point_is_low_on_the_rocket():
    top = np.array([0.1, 0.6, 0.5])
    g = grasp_point_from_top(top, None, L, 10.0)
    assert g == pytest.approx(top - np.array([0, 0, 0.85 * L]))
    tilted = np.array([math.sin(0.2), 0.0, math.cos(0.2)])
    g2 = grasp_point_from_top(top, tilted, L, 10.0)
    assert np.linalg.norm(top - g2) == pytest.approx(0.85 * L) and g2[0] < top[0]


def test_axis_filter_points_up_caps_tilt_and_times_out():
    f = AxisFilter(max_tilt_deg=30.0, timeout=0.5)
    f.add(0.0, [0, 0, -1])
    assert f.axis(0.1) == pytest.approx(UP)
    f.add(0.2, [1, 0, 0.2])                    # nearly horizontal: capped at 30 deg
    assert f.tilt_deg(0.2) == pytest.approx(30.0, abs=1e-6) or f.tilt_deg(0.2) < 30.0
    assert f.axis(1.0) is None


def test_quintic_peaks():
    s = np.linspace(0, 1, 20001)
    q = np.array([quintic(x) for x in s])
    v = np.gradient(q, s)
    a = np.gradient(v, s)
    assert q[0] == 0 and q[-1] == pytest.approx(1)
    assert v.max() == pytest.approx(QUINTIC_PEAK_V, rel=1e-3)
    assert np.abs(a).max() == pytest.approx(QUINTIC_PEAK_A, rel=2e-3)


def test_approach_time_from_the_budget():
    w = math.sqrt(9.81 / 0.84)
    T, note = approach_time(0.20, 0.8, 4.0, w, 0.10, 0.6, 1.4)
    assert T == pytest.approx(1.875 * 0.2 / (0.8 - w * 0.1), rel=1e-6) and 'speed' in note   # ~0.82 s
    T, note = approach_time(0.20, 0.8, 4.0, w, 0.10, 1.0, 1.4)
    assert T == 1.0 and 'minimum' in note
    T, note = approach_time(0.20, 0.3, 4.0, w, 0.10, 0.6, 1.4)
    assert T is None and 'no budget' in note           # the rocket alone needs more than v_max
    T, note = approach_time(0.20, 0.5, 4.0, w, 0.10, 0.6, 1.4)
    assert T is None and '> 1.40' in note


def test_standoff_profile():
    pr = StandoffProfile(1.0, 0.2, 0.0, 0.8)
    assert pr.at(1.0)[0] == pytest.approx(0.2) and pr.at(1.8)[0] == pytest.approx(0.0)
    assert pr.at(1.4)[1] == pytest.approx(-0.2 * 1.875 / 0.8)
    assert pr.t_arrival() == pytest.approx(1.8) and pr.done(1.8) and not pr.done(1.7)


def test_gripper_axes_level_jaws():
    c, n, k = gripper_axes(R, 'z', '-x')
    assert n == pytest.approx([0, 1, 0]) and k == pytest.approx(UP) and abs(c @ n) < 1e-12


def test_interval_probability():
    assert interval_probability(0.0, 0.01, -0.01, 0.01) == pytest.approx(0.6827, abs=1e-3)
    assert interval_probability(0.0, 0.0, -0.01, 0.01) == 1.0
    assert interval_probability(0.02, 0.0, -0.01, 0.01) == 0.0


def check(rel, sigma=0.01, v_rel=(0, 0, 0), axis=None, **kw):
    p = CloseParams(**kw)
    return close_check(np.array(rel, dtype=float), sigma ** 2 * np.eye(3), np.array(v_rel, dtype=float), R, axis,
                       p, 10.0, L)


def test_close_check_passes_when_centred_and_sure():
    ok, info = check([0, 0, 0], sigma=0.005)
    assert ok and info['p'] > 0.8 and 'ok' in close_text(info)


def test_close_check_fails_sideways():
    ok, info = check([0.035, 0, 0], sigma=0.005)        # 3.5 cm off along the closing axis (clearance 2.8)
    assert not ok and 'side' in info['fail']


def test_close_check_fails_when_still_short_of_the_rocket():
    ok, info = check([0, 0.04, 0], sigma=0.005)         # rocket 4 cm ahead of the pads (arm late)
    assert not ok and 'depth' in info['fail'] and info['depth'] == pytest.approx(-0.04)


def test_close_check_low_grasp_has_little_room_below():
    # jaws 2.5 cm BELOW the planned grasp point: at the 10th percentile that is off the bottom end
    ok, info = check([0, 0, 0.025], sigma=0.003, calib_error=0.003)
    assert info['down'] == pytest.approx(0.1 * L + 0.011 - 0.010)
    assert not ok and 'along' in info['fail']
    ok, _ = check([0, 0, -0.025], sigma=0.003, calib_error=0.003)    # 2.5 cm ABOVE: plenty of rocket
    assert ok


def test_close_check_uncertainty_blocks():
    ok, info = check([0, 0, 0], sigma=0.04)              # 4 cm sigma (stale estimate)
    assert not ok and info['p'] < 0.3


def test_close_check_tilt():
    tilted = np.array([0.0, math.sin(math.radians(30)), math.cos(math.radians(30))])
    ok, info = check([0, 0, 0], sigma=0.005, axis=tilted)
    assert not ok and 'tilt' in info['fail'] and info['tilt'] == pytest.approx(30.0)


def test_predicted_relative():
    rel = predicted_relative(0.01, [0, 1, 0], [0.02, 0, 0], 3.3, 0.3)
    assert rel == pytest.approx([0.02 * math.exp(-0.99), 0.01, 0])
    lag = predicted_relative(0.0, [0, 1, 0], [0, 0, 0], 3.3, 0.3, v_err=[0.3, 0, 0])   # arm 0.3 m/s behind
    assert lag[0] == pytest.approx(0.3 * (1 - math.exp(-0.99)) / 3.3)
