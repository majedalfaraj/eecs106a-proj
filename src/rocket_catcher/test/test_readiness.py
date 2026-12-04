"""readiness tests (no ROS). Ported from v3 test/test_readiness_monitor.py with the v4 defaults
(measurement_age_max 0.25 s, relaxed 0.5 s, detection_rate_min 0.8) and inputs (no message stamps:
everything comes from main.py's own tick). The per-axis tolerance and stale-timeout tests are gone."""
import math

import numpy as np
import pytest

from rocket_catcher.kinematics import UR7E_TWISTS, exp_so3, forward_kinematics, make_g
from rocket_catcher.readiness import (CHECK_NAMES, ReadinessMonitor, reference_point_velocity,
                                      tcp_point_velocity)

DT = 0.01  # 100 Hz ticks, like main.py's loop


def g_ref():
    return make_g(exp_so3([0.0, math.pi, 0.0]), [0.4, 0.1, 0.5])


def make_ref(**kw):
    ref = {'active': True, 'pose': g_ref(), 'twist': np.zeros(6), 'standoff': 0.15, 'reachable': True}
    ref.update(kw)
    return ref


def make_rocket(**kw):
    rocket = {'valid': True, 'velocity': np.array([0.1, 0.0, 0.0]), 'measurement_age': 0.075,
              'detection_rate': 1.0, 'fit_residual': 0.002}
    rocket.update(kw)
    return rocket


def tick(mon, t, mode='TRACK', ref_kw=None, rocket_kw=None, g_tcp=None, pdot_tcp=None):
    """One update with perfect tracking unless overridden."""
    ref = make_ref(**(ref_kw or {}))
    if g_tcp is None:
        g_tcp = ref['pose']
    if pdot_tcp is None:
        pdot_tcp = reference_point_velocity(ref['pose'][:3, 3], ref['twist'])
    return mon.update(t, mode, ref, make_rocket(**(rocket_kw or {})), g_tcp, pdot_tcp)


def run(mon, t0, n, **kw):
    out = None
    for k in range(n):
        out = tick(mon, t0 + k * DT, **kw)
    return out


def shift_z(dz):
    g = g_ref().copy()
    g[2, 3] += dz
    return g


def test_perfect_tracking_ready_after_exactly_hold_time():
    mon = ReadinessMonitor(hold_time=0.5)
    steps = int(round(0.5 / DT))
    for k in range(steps):
        r = tick(mon, k * DT)
        assert all(r['check_passed']) and not r['ready'] and not r['abort']
        assert r['held_time'] == pytest.approx(k * DT)
    r = tick(mon, steps * DT)
    assert r['ready'] and r['held_time'] == pytest.approx(0.5)
    assert r['check_names'] == list(CHECK_NAMES)
    assert r['score'] == pytest.approx(1 - 0.1 / 0.45)  # limited by rocket speed 0.1: 1 - 0.1 / (1.5 * 0.3)


def test_one_failing_check_blocks_ready_and_resets_timer():
    mon = ReadinessMonitor(hold_time=0.5)
    assert run(mon, 0.0, 40)['held_time'] == pytest.approx(0.39)
    g_bad = g_ref().copy()
    g_bad[0, 3] += 0.03                              # 3 cm > 2 cm
    r = tick(mon, 0.40, g_tcp=g_bad)
    assert not r['ready'] and r['held_time'] == 0.0
    assert r['check_passed'][CHECK_NAMES.index('position_error')] is False
    assert sum(not p for p in r['check_passed']) == 1
    assert not run(mon, 0.41, 50)['ready']           # held 0.49 s
    assert tick(mon, 0.91)['ready']
    r = tick(mon, 0.92, rocket_kw={'fit_residual': 0.02})
    assert not r['ready'] and r['held_time'] == 0.0


@pytest.mark.parametrize('rocket_kw, g_shift, failing', [
    ({'measurement_age': 0.3}, 0.0, 'measurement_age'),          # 0.25 < 0.3 < 0.375
    ({'detection_rate': 0.7}, 0.0, 'detection_rate'),            # 0.533 < 0.7 < 0.8
    ({'fit_residual': 0.013}, 0.0, 'fit_residual'),              # 0.01 < 0.013 < 0.015
    ({'velocity': np.array([0.0, 0.4, 0.0])}, 0.0, 'rocket_speed'),
    ({}, 0.025, 'position_error'),                               # 0.02 < 0.025 < 0.03
])
def test_hysteresis_band_not_ready_not_abort(rocket_kw, g_shift, failing):
    mon = ReadinessMonitor()
    r = None
    for k in range(100):
        r = tick(mon, k * DT, mode='APPROACH', rocket_kw=rocket_kw, g_tcp=shift_z(g_shift))
    assert not r['ready'] and not r['abort']
    assert r['check_passed'][CHECK_NAMES.index(failing)] is False


@pytest.mark.parametrize('rocket_kw, g_shift', [
    ({'measurement_age': 0.4}, 0.0),
    ({'detection_rate': 0.5}, 0.0),
    ({'velocity': np.array([0.5, 0.0, 0.0])}, 0.0),
    ({}, 0.031),
])
def test_beyond_abort_factor_aborts(rocket_kw, g_shift):
    r = tick(ReadinessMonitor(), 0.0, mode='TRACK', rocket_kw=rocket_kw, g_tcp=shift_z(g_shift))
    assert r['abort'] and not r['ready']


@pytest.mark.parametrize('rocket_kw', [
    {'measurement_age': 0.4}, {'detection_rate': 0.5}, {'velocity': np.array([0.5, 0.0, 0.0])},
])
def test_approach_still_aborts_on_rocket_checks(rocket_kw):
    r = tick(ReadinessMonitor(), 0.0, mode='APPROACH', rocket_kw=rocket_kw)
    assert r['abort']


def test_approach_tolerates_arm_lag_but_not_a_big_error():
    """Lab 2026-12-04: the arm trails the moving approach reference by a few cm and m/s fractions."""
    mon = ReadinessMonitor()
    lag = tick(mon, 0.0, mode='APPROACH', g_tcp=shift_z(0.04), pdot_tcp=np.array([0.0, 0.25, 0.0]))
    assert not lag['abort']
    assert not lag['check_passed'][0] and not lag['check_passed'][2]       # still reported as failing
    assert tick(mon, 0.01, mode='APPROACH', g_tcp=shift_z(0.07))['abort']    # past 6 cm
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(30.0), 0.0, 0.0]), [0, 0, 0])
    assert tick(mon, 0.02, mode='APPROACH', g_tcp=g_tilt)['abort']          # past 25 deg
    assert tick(mon, 0.03, mode='TRACK', g_tcp=shift_z(0.04))['abort']      # TRACK keeps the 1.5x limit


def test_orientation_and_relative_speed_checks():
    mon = ReadinessMonitor()
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(12.0), 0.0, 0.0]), [0, 0, 0])
    r = tick(mon, 0.0, mode='TRACK', g_tcp=g_tilt)
    assert r['orientation_error'] == pytest.approx(math.radians(12.0))
    assert not r['check_passed'][1] and not r['abort']
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(20.0), 0.0, 0.0]), [0, 0, 0])
    assert tick(mon, 0.01, mode='TRACK', g_tcp=g_tilt)['abort']
    w = np.array([0.0, 0.0, 0.5])
    r = tick(mon, 0.02, mode='APPROACH', ref_kw={'twist': np.r_[0, 0, 0, w]}, pdot_tcp=np.zeros(3))
    assert r['relative_speed'] == pytest.approx(np.linalg.norm(np.cross(w, g_ref()[:3, 3])))
    assert not r['check_passed'][2]


def test_unreachable_aborts_and_scores_zero():
    r = tick(ReadinessMonitor(), 0.0, mode='APPROACH', ref_kw={'reachable': False})
    assert r['abort'] and not r['ready'] and r['score'] == 0.0 and r['check_passed'][-1] is False


def test_relaxed_age_near_standoff_zero():
    mon = ReadinessMonitor(hold_time=0.0, blind_commit=False)
    i = CHECK_NAMES.index('measurement_age')
    r = tick(mon, 0.0, mode='APPROACH', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.45})
    assert r['check_passed'][i] and r['ready'] and not r['abort']
    r = tick(mon, 0.01, mode='APPROACH', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.6})
    assert not r['ready'] and not r['abort']          # 0.5 < 0.6 < 0.75
    assert tick(mon, 0.02, mode='APPROACH', ref_kw={'standoff': 0.0}, rocket_kw={'measurement_age': 0.8})['abort']
    r = tick(mon, 0.03, mode='APPROACH', ref_kw={'standoff': 0.15}, rocket_kw={'measurement_age': 0.45})
    assert r['abort'] and not r['check_passed'][i]
    assert not tick(mon, 0.04, mode='TRACK', ref_kw={'standoff': 0.0},
                    rocket_kw={'measurement_age': 0.45})['check_passed'][i]


def test_ready_and_abort_forced_false_outside_track_approach():
    for mode in ('SEARCH', 'CLAMP', 'VERIFY', 'BRAKE', 'HOLD', 'RETREAT', 'STOP', None):
        mon = ReadinessMonitor()
        r = run(mon, 0.0, 100, mode=mode)
        assert all(r['check_passed']) and not r['ready']
        r = tick(mon, 1.0, mode=mode, ref_kw={'reachable': False})
        assert not r['abort'] and r['position_error'] == pytest.approx(0.0)


def test_mode_change_resets_hold_timer():
    mon = ReadinessMonitor(hold_time=0.5)
    assert run(mon, 0.0, 60, mode='TRACK')['ready']
    r = tick(mon, 0.60, mode='APPROACH')
    assert r['held_time'] == 0.0 and not r['ready']
    assert run(mon, 0.61, 50, mode='APPROACH')['ready']


def test_missing_inputs_not_ready_and_abort():
    mon = ReadinessMonitor(hold_time=0.0)
    g, pdot = g_ref(), np.zeros(3)
    assert mon.update(1.0, 'APPROACH', make_ref(), make_rocket(), g, pdot)['ready']
    assert mon.update(1.0, 'APPROACH', make_ref(), make_rocket(), g, None)['abort']
    assert mon.update(1.0, 'APPROACH', make_ref(), make_rocket(), None, pdot)['abort']
    r = mon.update(1.0, 'APPROACH', None, None, None, None)
    assert r['abort'] and not r['ready'] and r['score'] == 0.0
    assert {'no_reference', 'no_rocket_state', 'no_arm_data'} <= set(r['failed'])
    r = mon.update(1.0, 'TRACK', make_ref(), make_rocket(valid=False), g, pdot)
    assert r['abort'] and 'rocket_invalid' in r['failed']
    # in APPROACH a short invalid blip (fresh measurement) is not an abort; an old measurement still is
    r = mon.update(1.0, 'APPROACH', make_ref(), make_rocket(valid=False), g, pdot)
    assert not r['abort'] and not r['ready'] and 'rocket_invalid' in r['failed']
    r = mon.update(1.0, 'APPROACH', make_ref(), make_rocket(valid=False, measurement_age=0.6), g, pdot)
    assert r['abort'] and 'measurement_age' in r['aborted_by']
    assert mon.update(1.0, 'APPROACH', make_ref(active=False), make_rocket(), g, pdot)['abort']
    assert not mon.update(1.0, 'SEARCH', None, None, None, None)['abort']


def test_score_values():
    mon = ReadinessMonitor()     # abort_factor 1.5
    still = {'measurement_age': 0.0, 'fit_residual': 0.0, 'velocity': np.zeros(3)}
    assert tick(mon, 0.0, rocket_kw=still)['score'] == pytest.approx(1.0)
    r = tick(mon, 0.01, rocket_kw=dict(still, velocity=np.array([0.0, 0.225, 0.0])))
    assert r['score'] == pytest.approx(0.5)                     # 1 - 0.225 / 0.45
    g = g_ref().copy()
    g[0, 3] += 0.01
    assert tick(mon, 0.02, rocket_kw=still, g_tcp=g)['score'] == pytest.approx(2.0 / 3.0)
    # detection rate: x_min = 0.8 / 1.5; (0.8 - x_min) / (1 - x_min)
    x_min = 0.8 / 1.5
    r = tick(mon, 0.03, rocket_kw=dict(still, detection_rate=0.8))
    assert r['score'] == pytest.approx((0.8 - x_min) / (1 - x_min))
    assert tick(mon, 0.04, rocket_kw={'fit_residual': 0.05})['score'] == 0.0


def test_tcp_point_velocity_matches_finite_difference():
    rng = np.random.default_rng(0)
    g_st0 = make_g(np.eye(3), [0.0, 0.8172 + 0.14, 0.0628])
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 6)
        qdot = rng.uniform(-1.0, 1.0, 6)
        h = 1e-6
        p = lambda qq: (forward_kinematics(UR7E_TWISTS, qq) @ g_st0)[:3, 3]  # noqa: E731
        fd = (p(q + h * qdot) - p(q - h * qdot)) / (2 * h)
        assert np.allclose(tcp_point_velocity(q, qdot, p(q)), fd, atol=1e-6)


# ----------------------------------------------------------------------------- blind commit
@pytest.mark.parametrize('rocket_kw', [
    {'detection_rate': 0.2},
    {'measurement_age': 0.9},
    {'valid': False, 'measurement_age': 0.9},   # a fresh invalid blip alone no longer aborts above blind
    {'fit_residual': 0.05},
    {'velocity': np.array([0.0, 0.0, 0.9])},
])
def test_blind_commit_ignores_rocket_side_aborts(rocket_kw):
    mon = ReadinessMonitor()
    r = tick(mon, 0.0, mode='APPROACH', ref_kw={'standoff': 0.02}, rocket_kw=rocket_kw)
    assert r['committed'] and not r['abort']
    assert tick(mon, 0.01, mode='APPROACH', ref_kw={'standoff': 0.10}, rocket_kw=rocket_kw)['abort']
    r = tick(ReadinessMonitor(blind_commit=False), 0.0, mode='APPROACH', ref_kw={'standoff': 0.02},
             rocket_kw=rocket_kw)
    assert r['abort'] and not r['committed']


def test_blind_commit_ignores_a_missing_rocket_state_but_not_the_arm_data():
    mon = ReadinessMonitor()
    g = g_ref()
    ref = make_ref(standoff=0.01)
    assert not mon.update(1.0, 'APPROACH', ref, None, g, np.zeros(3))['abort']
    assert mon.update(1.0, 'APPROACH', ref, make_rocket(), None, np.zeros(3))['abort']
    assert mon.update(1.0, 'APPROACH', ref, make_rocket(), g, None)['abort']


def test_blind_commit_still_aborts_on_a_position_jump_pose_or_unreachable():
    mon = ReadinessMonitor()
    blind = {'standoff': 0.02}
    r = tick(mon, 0.0, mode='APPROACH', ref_kw=blind, rocket_kw={'detection_rate': 0.2}, g_tcp=shift_z(0.065))
    assert r['committed'] and r['abort']                       # 6.5 cm > blind_position_error_abort 6 cm
    assert r['aborted_by'] == ['position_error']
    assert not tick(mon, 0.005, mode='APPROACH', ref_kw=blind, g_tcp=shift_z(0.04))['abort']
    # lab 2026-12-04: the arm trailed by 5.5 cm just inside blind_standoff and the old 5 cm limit aborted it
    assert not tick(mon, 0.0055, mode='APPROACH', ref_kw={'standoff': 0.078}, g_tcp=shift_z(0.055))['abort']
    assert tick(mon, 0.006, mode='APPROACH', ref_kw={'standoff': 0.10}, g_tcp=shift_z(0.07))['abort']
    assert tick(ReadinessMonitor(blind_position_error_abort=0.03), 0.0, mode='APPROACH', ref_kw=blind,
                g_tcp=shift_z(0.04))['abort']
    g_tilt = g_ref() @ make_g(exp_so3([math.radians(20.0), 0.0, 0.0]), [0, 0, 0])
    assert tick(mon, 0.01, mode='APPROACH', ref_kw=blind, g_tcp=g_tilt)['abort']
    assert tick(mon, 0.02, mode='APPROACH', ref_kw={'standoff': 0.02, 'reachable': False})['abort']
    assert not tick(mon, 0.03, mode='APPROACH', ref_kw=blind, g_tcp=shift_z(0.025))['abort']


def test_blind_commit_only_in_approach():
    r = tick(ReadinessMonitor(), 0.0, mode='TRACK', ref_kw={'standoff': 0.0}, rocket_kw={'detection_rate': 0.2})
    assert not r['committed'] and r['abort']


def test_bad_abort_factor_rejected():
    with pytest.raises(ValueError):
        ReadinessMonitor(abort_factor=0.9)
