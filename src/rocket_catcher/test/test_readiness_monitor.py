"""Tests for readiness_core (module 5). Run without ROS:
    cd src/rocket_catcher && python3 -m pytest -q test/test_readiness_monitor.py
"""
import math

import numpy as np
import pytest

from catcher_kinematics import UR7E_TWISTS, exp_so3, make_g, prod_exp
from rocket_catcher.readiness_core import (CHECK_NAMES, ReadinessMonitor,
                                           reference_point_velocity, tcp_point_velocity)

DT = 0.01  # 100 Hz ticks


def g_ref():
    return make_g(exp_so3([0.0, math.pi, 0.0]), [0.4, 0.1, 0.5])


def make_ref(t, **kw):
    ref = {'time': t, 'active': True, 'g_d': g_ref(), 'twist_ff': np.zeros(6),
           'standoff': 0.10, 'reachable': True}
    ref.update(kw)
    return ref


def make_rocket(t, **kw):
    rocket = {'time': t, 'valid': True, 'velocity': np.array([0.1, 0.0, 0.0]),
              'measurement_age': 0.03, 'detection_rate': 1.0, 'fit_residual': 0.002}
    rocket.update(kw)
    return rocket


def tick(mon, t, mode='TRACK', ref_kw=None, rocket_kw=None, g_tcp=None, pdot_tcp=None):
    """One update with perfect tracking unless overridden."""
    ref = make_ref(t, **(ref_kw or {}))
    if g_tcp is None:
        g_tcp = ref['g_d']
    if pdot_tcp is None:
        pdot_tcp = reference_point_velocity(ref['g_d'][:3, 3], ref['twist_ff'])
    return mon.update(t, mode, ref, make_rocket(t, **(rocket_kw or {})), g_tcp, pdot_tcp, joint_time=t)


def run(mon, t0, n, **kw):
    out = None
    for k in range(n):
        out = tick(mon, t0 + k * DT, **kw)
    return out


def test_perfect_tracking_ready_after_exactly_hold_time():
    mon = ReadinessMonitor(hold_time=0.5)
    steps = int(round(0.5 / DT))
    for k in range(steps):           # t = 0 ... 0.49: held < hold_time
        r = tick(mon, k * DT)
        assert all(r['check_passed'])
        assert not r['ready'] and not r['abort']
        assert r['held_time'] == pytest.approx(k * DT)
    r = tick(mon, steps * DT)        # t = 0.50: held exactly hold_time
    assert r['ready']
    assert r['held_time'] == pytest.approx(0.5)
    assert r['check_names'] == list(CHECK_NAMES)
    assert r['score'] == pytest.approx(0.8)   # limited by age 0.03 s: 1 - 0.03 / 0.15


def test_one_failing_check_blocks_ready_and_resets_timer():
    mon = ReadinessMonitor(hold_time=0.5)
    r = run(mon, 0.0, 40)                                   # 0.39 s held
    assert r['held_time'] == pytest.approx(0.39)
    # one tick with a position error of 3 cm (> 2 cm threshold)
    g_bad = g_ref().copy()
    g_bad[0, 3] += 0.03
    r = tick(mon, 0.40, g_tcp=g_bad)
    assert not r['ready'] and r['held_time'] == 0.0
    assert r['check_passed'][CHECK_NAMES.index('position_error')] is False
    assert sum(not p for p in r['check_passed']) == 1
    # timer restarts: 0.5 s after recovery, not 0.5 s after the start
    r = run(mon, 0.41, 50)                                  # 0.41 .. 0.90 -> held 0.49
    assert not r['ready']
    r = tick(mon, 0.91)
    assert r['ready']
    # a failing ready-relevant rocket check also blocks it
    r = tick(mon, 0.92, rocket_kw={'fit_residual': 0.02})
    assert not r['ready'] and r['held_time'] == 0.0


@pytest.mark.parametrize('ref_kw, rocket_kw, g_shift, failing', [
    ({}, {'measurement_age': 0.12}, 0.0, 'measurement_age'),       # 0.10 < 0.12 < 0.15
    ({}, {'detection_rate': 0.75}, 0.0, 'detection_rate'),         # 0.60 < 0.75 < 0.90
    ({}, {'fit_residual': 0.013}, 0.0, 'fit_residual'),            # 0.01 < 0.013 < 0.015
    ({}, {'velocity': np.array([0.0, 0.6, 0.0])}, 0.0, 'rocket_speed'),
    ({}, {}, 0.025, 'position_error'),                             # 0.02 < 0.025 < 0.03
])
def test_hysteresis_band_not_ready_not_abort(ref_kw, rocket_kw, g_shift, failing):
    mon = ReadinessMonitor()
    g_tcp = g_ref().copy()
    g_tcp[2, 3] += g_shift
    r = None
    for k in range(100):
        r = tick(mon, k * DT, mode='APPROACH', ref_kw=ref_kw, rocket_kw=rocket_kw, g_tcp=g_tcp)
    assert not r['ready']
    assert not r['abort']
    assert r['check_passed'][CHECK_NAMES.index(failing)] is False


@pytest.mark.parametrize('rocket_kw, g_shift', [
    ({'measurement_age': 0.16}, 0.0),
    ({'detection_rate': 0.55}, 0.0),
    ({'velocity': np.array([0.8, 0.0, 0.0])}, 0.0),
    ({}, 0.031),
])
def test_beyond_abort_factor_aborts(rocket_kw, g_shift):
    mon = ReadinessMonitor()
    g_tcp = g_ref().copy()
    g_tcp[2, 3] += g_shift
    r = tick(mon, 0.0, mode='APPROACH', rocket_kw=rocket_kw, g_tcp=g_tcp)
    assert r['abort'] and not r['ready']


def test_orientation_and_relative_speed_checks():
    mon = ReadinessMonitor()
    # 12 deg tilt: between 10 and 15 deg -> fails but no abort
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(12.0), 0.0, 0.0]), [0, 0, 0])
    r = tick(mon, 0.0, mode='APPROACH', g_tcp=g_tilt)
    assert r['orientation_error'] == pytest.approx(math.radians(12.0))
    assert not r['check_passed'][1] and not r['abort']
    # 20 deg -> abort
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(20.0), 0.0, 0.0]), [0, 0, 0])
    assert tick(mon, 0.01, mode='APPROACH', g_tcp=g_tilt)['abort']
    # reference moving with w_ff about z: pdot_d = v + w x p, gripper still -> relative speed |w x p|
    w = np.array([0.0, 0.0, 0.5])   # |w x p| = 0.5 * |(0.4, 0.1)| = 0.206 m/s
    r = tick(mon, 0.02, mode='APPROACH', ref_kw={'twist_ff': np.r_[0, 0, 0, w]}, pdot_tcp=np.zeros(3))
    assert r['relative_speed'] == pytest.approx(np.linalg.norm(np.cross(w, g_ref()[:3, 3])))
    assert not r['check_passed'][2]


def test_unreachable_aborts_and_scores_zero():
    mon = ReadinessMonitor()
    r = tick(mon, 0.0, mode='APPROACH', ref_kw={'reachable': False})
    assert r['abort'] and not r['ready'] and r['score'] == 0.0
    assert r['check_passed'][-1] is False


def test_relaxed_age_near_standoff_zero():
    # blind_commit=False: with the (default) blind commit the age no longer aborts at all below
    # blind_standoff, see test_blind_commit_* below
    mon = ReadinessMonitor(hold_time=0.0, blind_commit=False)
    # age 0.3 s: way past 1.5 * 0.10, but below the relaxed 0.4 s when the gripper is almost on the rocket
    r = tick(mon, 0.0, mode='APPROACH', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.3})
    assert r['check_passed'][CHECK_NAMES.index('measurement_age')]
    assert r['ready'] and not r['abort']
    # band of the relaxed threshold: 0.4 < 0.5 < 0.6 -> not ready, not abort; 0.7 -> abort
    r = tick(mon, 0.01, mode='APPROACH', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.5})
    assert not r['ready'] and not r['abort']
    r = tick(mon, 0.02, mode='APPROACH', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.7})
    assert r['abort']
    # not relaxed at a normal standoff, nor in TRACK
    r = tick(mon, 0.03, mode='APPROACH', ref_kw={'standoff': 0.10}, rocket_kw={'measurement_age': 0.3})
    assert r['abort'] and not r['check_passed'][3]
    r = tick(mon, 0.04, mode='TRACK', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.3})
    assert not r['check_passed'][3]


def test_ready_and_abort_forced_false_outside_track_approach():
    for mode in ('INIT', 'SEARCH', 'CLAMP', 'VERIFY', 'BRAKE', 'HOLD', 'RETREAT', 'SAFE_STOP', None):
        mon = ReadinessMonitor()
        r = run(mon, 0.0, 100, mode=mode)
        assert all(r['check_passed']) and not r['ready']
        r = tick(mon, 1.0, mode=mode, ref_kw={'reachable': False})
        assert not r['abort']
        assert r['position_error'] == pytest.approx(0.0)   # values still computed


def test_mode_change_resets_hold_timer():
    mon = ReadinessMonitor(hold_time=0.5)
    r = run(mon, 0.0, 60, mode='TRACK')
    assert r['ready']
    r = tick(mon, 0.60, mode='APPROACH')
    assert r['held_time'] == 0.0 and not r['ready']
    r = run(mon, 0.61, 50, mode='APPROACH')                 # held 0.50 at t = 1.10
    assert r['ready']


def test_stale_inputs_not_ready_and_abort():
    mon = ReadinessMonitor(hold_time=0.0, stale_timeout=0.2)
    g = g_ref()
    ok_ref, ok_rocket = make_ref(1.0), make_rocket(1.0)
    pdot = np.zeros(3)
    assert mon.update(1.0, 'APPROACH', ok_ref, ok_rocket, g, pdot, joint_time=1.0)['ready']
    # old reference
    r = mon.update(1.0, 'APPROACH', make_ref(0.7), ok_rocket, g, pdot, joint_time=1.0)
    assert not r['ready'] and r['abort'] and 'stale_reference' in r['failed']
    # old rocket state
    r = mon.update(1.0, 'APPROACH', ok_ref, make_rocket(0.75), g, pdot, joint_time=1.0)
    assert not r['ready'] and r['abort']
    # old joint states, missing joint states, missing TF, missing inputs
    assert mon.update(1.0, 'APPROACH', ok_ref, ok_rocket, g, pdot, joint_time=0.7)['abort']
    assert mon.update(1.0, 'APPROACH', ok_ref, ok_rocket, g, None)['abort']
    assert mon.update(1.0, 'APPROACH', ok_ref, ok_rocket, None, pdot, joint_time=1.0)['abort']
    r = mon.update(1.0, 'APPROACH', None, None, None, None)
    assert r['abort'] and not r['ready'] and r['score'] == 0.0
    # invalid rocket / inactive reference count the same way
    assert mon.update(1.0, 'APPROACH', ok_ref, make_rocket(1.0, valid=False), g, pdot)['abort']
    assert mon.update(1.0, 'APPROACH', make_ref(1.0, active=False), ok_rocket, g, pdot)['abort']
    # ... but abort stays false outside TRACK / APPROACH
    assert not mon.update(1.0, 'SEARCH', None, None, None, None)['abort']
    # just inside the timeout is fine
    assert mon.update(1.0, 'APPROACH', make_ref(0.81), ok_rocket, g, pdot, joint_time=1.0)['ready']


def test_score_values():
    mon = ReadinessMonitor()     # abort_factor 1.5
    # perfect tcp; rocket numbers chosen so each term is known
    r = tick(mon, 0.0, rocket_kw={'measurement_age': 0.0, 'detection_rate': 1.0,
                                  'fit_residual': 0.0, 'velocity': np.zeros(3)})
    assert r['score'] == pytest.approx(1.0)
    # rocket speed 0.375 m/s -> 1 - 0.375 / 0.75 = 0.5 is the smallest term
    r = tick(mon, 0.01, rocket_kw={'measurement_age': 0.0, 'fit_residual': 0.0,
                                   'velocity': np.array([0.0, 0.375, 0.0])})
    assert r['score'] == pytest.approx(0.5)
    # position error 1 cm -> 1 - 0.01 / 0.03 = 2/3 (rocket speed 0.1 -> 1 - 0.1/0.75 = 0.867)
    g = g_ref().copy()
    g[0, 3] += 0.01
    r = tick(mon, 0.02, rocket_kw={'measurement_age': 0.0, 'fit_residual': 0.0}, g_tcp=g)
    assert r['score'] == pytest.approx(2.0 / 3.0)
    # detection rate 0.8: mirrored, x_min = 0.9 / 1.5 = 0.6 -> (0.8 - 0.6) / 0.4 = 0.5
    r = tick(mon, 0.03, rocket_kw={'measurement_age': 0.0, 'fit_residual': 0.0,
                                   'velocity': np.zeros(3), 'detection_rate': 0.8})
    assert r['score'] == pytest.approx(0.5)
    # beyond the abort limit clips to 0
    r = tick(mon, 0.04, rocket_kw={'fit_residual': 0.05})
    assert r['score'] == 0.0


def test_tcp_point_velocity_matches_finite_difference():
    rng = np.random.default_rng(0)
    g_st0 = make_g(np.eye(3), [0.0, 0.8172 + 0.14, 0.0628])   # some tool frame on the last link
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 6)
        qdot = rng.uniform(-1.0, 1.0, 6)
        h = 1e-6
        p = lambda qq: (prod_exp(UR7E_TWISTS, qq) @ g_st0)[:3, 3]  # noqa: E731
        fd = (p(q + h * qdot) - p(q - h * qdot)) / (2 * h)
        assert np.allclose(tcp_point_velocity(q, qdot, p(q)), fd, atol=1e-6)


# ----------------------------------------------------------------------------- blind commit
@pytest.mark.parametrize('rocket_kw', [
    {'detection_rate': 0.2},
    {'measurement_age': 0.9},
    {'valid': False},
    {'fit_residual': 0.05},
    {'velocity': np.array([0.0, 0.0, 0.9])},
])
def test_blind_commit_ignores_rocket_side_aborts(rocket_kw):
    mon = ReadinessMonitor()
    r = tick(mon, 0.0, mode='APPROACH', ref_kw={'standoff': 0.02}, rocket_kw=rocket_kw)
    assert r['committed'] and not r['abort']
    # the same numbers abort above blind_standoff, or with the commit switched off
    assert tick(mon, 0.01, mode='APPROACH', ref_kw={'standoff': 0.05}, rocket_kw=rocket_kw)['abort']
    off = ReadinessMonitor(blind_commit=False)
    r = tick(off, 0.0, mode='APPROACH', ref_kw={'standoff': 0.02}, rocket_kw=rocket_kw)
    assert r['abort'] and not r['committed']


def test_blind_commit_ignores_a_stale_rocket_state_but_not_the_arm_data():
    mon = ReadinessMonitor(stale_timeout=0.2)
    g = g_ref()
    ref = make_ref(1.0, standoff=0.01)
    r = mon.update(1.0, 'APPROACH', ref, make_rocket(0.5), g, np.zeros(3), joint_time=1.0)
    assert r['committed'] and not r['abort'] and 'stale_rocket_state' in r['failed']
    assert not mon.update(1.0, 'APPROACH', ref, None, g, np.zeros(3), joint_time=1.0)['abort']
    # the arm's own inputs still abort
    assert mon.update(1.0, 'APPROACH', make_ref(0.5, standoff=0.01), make_rocket(1.0), g, np.zeros(3),
                      joint_time=1.0)['abort']
    assert mon.update(1.0, 'APPROACH', ref, make_rocket(1.0), g, np.zeros(3), joint_time=0.5)['abort']
    assert mon.update(1.0, 'APPROACH', ref, make_rocket(1.0), None, np.zeros(3), joint_time=1.0)['abort']
    assert mon.update(1.0, 'APPROACH', make_ref(1.0, standoff=0.01, active=False), make_rocket(1.0), g,
                      np.zeros(3), joint_time=1.0)['abort']


def test_blind_commit_still_aborts_on_a_position_jump_pose_or_unreachable():
    mon = ReadinessMonitor()
    blind = {'standoff': 0.02}
    g_jump = g_ref().copy()
    g_jump[2, 3] += 0.06                      # target jumped 6 cm (> blind_position_error_abort 5 cm)
    r = tick(mon, 0.0, mode='APPROACH', ref_kw=blind, rocket_kw={'detection_rate': 0.2}, g_tcp=g_jump)
    assert r['committed'] and r['abort']
    # 4 cm: would abort outside the blind zone (> 1.5 * 2 cm), but not when committed
    g_4 = g_ref().copy()
    g_4[2, 3] += 0.04
    assert not tick(mon, 0.005, mode='APPROACH', ref_kw=blind, g_tcp=g_4)['abort']
    assert tick(mon, 0.006, mode='APPROACH', ref_kw={'standoff': 0.06}, g_tcp=g_4)['abort']
    assert tick(ReadinessMonitor(blind_position_error_abort=0.03), 0.0, mode='APPROACH', ref_kw=blind,
                g_tcp=g_4)['abort']
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(20.0), 0.0, 0.0]), [0, 0, 0])
    assert tick(mon, 0.01, mode='APPROACH', ref_kw=blind, g_tcp=g_tilt)['abort']
    assert tick(mon, 0.02, mode='APPROACH', ref_kw={'standoff': 0.02, 'reachable': False})['abort']
    # a 2.5 cm error is inside the abort band: no abort
    g_band = g_ref().copy()
    g_band[2, 3] += 0.025
    assert not tick(mon, 0.03, mode='APPROACH', ref_kw=blind, g_tcp=g_band)['abort']
    # blind_abort_checks is configurable (here: nothing but reachable may abort)
    mon = ReadinessMonitor(blind_abort_checks=['reachable'])
    assert not tick(mon, 0.0, mode='APPROACH', ref_kw=blind, g_tcp=g_jump)['abort']
    with pytest.raises(ValueError):
        ReadinessMonitor(blind_abort_checks=['position_eror'])


def test_blind_commit_only_in_approach():
    mon = ReadinessMonitor()
    r = tick(mon, 0.0, mode='TRACK', ref_kw={'standoff': 0.0}, rocket_kw={'detection_rate': 0.2})
    assert not r['committed'] and r['abort']


# ----------------------------------------------------------------------------- per-axis position tolerance
def shifted(e_grip):
    """tcp pose displaced by e_grip expressed in the desired gripper frame (p_d - p_tcp = R_d e)."""
    g = g_ref().copy()
    g[:3, 3] -= g[:3, :3] @ np.asarray(e_grip, dtype=float)
    return g


def test_per_axis_position_tolerance():
    mon = ReadinessMonitor(per_axis_position_error=True, position_error_max_approach=0.02,
                           position_error_max_closing=0.03, position_error_max_along=0.04,
                           approach_axis='z', closing_axis='y')
    i = CHECK_NAMES.index('position_error')
    # 2.5 cm along the closing axis (y): fails the 2 cm norm, passes the 3 cm closing tolerance
    r = tick(mon, 0.0, mode='APPROACH', g_tcp=shifted([0.0, 0.025, 0.0]))
    assert r['check_passed'][i] and r['position_error'] == pytest.approx(0.025)
    assert r['position_error_ratio'] == pytest.approx(0.025 / 0.03)
    assert not tick(ReadinessMonitor(), 0.0, mode='APPROACH', g_tcp=shifted([0.0, 0.025, 0.0]))['check_passed'][i]
    # 3.5 cm along the rocket (x here): passes the 4 cm "along" tolerance
    assert tick(mon, 0.01, mode='APPROACH', g_tcp=shifted([0.035, 0.0, 0.0]))['check_passed'][i]
    # 2.5 cm along the approach axis (z): fails, 1.25 < 1.5 -> no abort; 3.5 cm -> abort
    r = tick(mon, 0.02, mode='APPROACH', g_tcp=shifted([0.0, 0.0, 0.025]))
    assert not r['check_passed'][i] and not r['abort']
    assert tick(mon, 0.03, mode='APPROACH', g_tcp=shifted([0.0, 0.0, -0.035]))['abort']
    # score: 1 - ratio / abort_factor
    r = tick(mon, 0.04, rocket_kw={'measurement_age': 0.0, 'fit_residual': 0.0, 'velocity': np.zeros(3)},
             g_tcp=shifted([0.0, 0.015, 0.0]))
    assert r['score'] == pytest.approx(1.0 - 0.5 / 1.5)
    # other axis names: approach x, closing -z -> along is y
    mon = ReadinessMonitor(per_axis_position_error=True, position_error_max_approach=0.01,
                           position_error_max_closing=0.02, position_error_max_along=0.05,
                           approach_axis='x', closing_axis='-z')
    r = tick(mon, 0.0, mode='APPROACH', g_tcp=shifted([0.0, 0.04, 0.019]))
    assert r['check_passed'][i] and r['position_error_ratio'] == pytest.approx(0.95)
    with pytest.raises(ValueError):
        ReadinessMonitor(approach_axis='y', closing_axis='-y')
