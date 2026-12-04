"""fsm tests (no ROS): state machine, gripper model, jaw region, grasp check and slip watch.
Replaces v3 test_supervisor.py and test_gripper_manager.py (states, commands and the 3D checks ported;
the pixel-based checks and INIT / SAFE_STOP are gone)."""
import numpy as np
import pytest

from rocket_catcher.fsm import (APPROACH, BRAKE, CLAMP, HOLD, RETREAT, SEARCH, STOP, TRACK, VERIFY,
                                CatcherFSM, FsmInputs, FsmParams, GraspCheck, GripperModel, JawRegion,
                                SlipWatch, held_axis_tcp, make_jaw_region, parse_command)
from rocket_catcher.grasp_reference import build_grasp_rotation

DT = 0.01


def seen(**kw):
    base = dict(rocket_valid=True, rocket_age=0.05, detection_rate=1.0, standoff=0.15, gripper='open')
    base.update(kw)
    return FsmInputs(**base)


def transitions(actions):
    return [a[2] for a in actions if a[0] == 'transition']


def grips(actions):
    return [a[1] for a in actions if a[0] == 'gripper']


class Clock:
    def __init__(self, fsm):
        self.fsm, self.t = fsm, 0.0

    def step(self, inputs=None, dt=DT):
        self.t += dt
        return self.fsm.step(self.t, inputs if inputs is not None else seen())

    def run_until(self, state, inputs_fn, t_max=10.0):
        actions = []
        t_end = self.t + t_max
        while self.fsm.state != state and self.t < t_end:
            actions += self.step(inputs_fn())
        assert self.fsm.state == state, f'stuck in {self.fsm.state}'
        return actions


def to_approach(fsm=None):
    fsm = fsm or CatcherFSM()
    c = Clock(fsm)
    acts = c.step(seen(detection_rate=0.0))
    assert transitions(acts) == [SEARCH] and grips(acts) == ['open']
    c.run_until(TRACK, seen)
    assert c.fsm.time_in_state() == 0.0
    c.run_until(APPROACH, lambda: seen(ready=True))
    return c


# ----------------------------------------------------------------------------- commands
def test_parse_command():
    assert parse_command(' X ') == 'stop' and parse_command('q') == 'stop' and parse_command('stop') == 'stop'
    assert parse_command('r') == 'release' and parse_command('g') == 'go'
    assert parse_command('s') is None and parse_command('jump') is None


# ----------------------------------------------------------------------------- FSM
def test_search_needs_steady_detection():
    fsm = CatcherFSM()
    c = Clock(fsm)
    for _ in range(100):
        c.step(seen(detection_rate=0.5))                 # below search_min_detection
    assert fsm.state == SEARCH
    for _ in range(int(fsm.p.search_confirm_time / DT) - 2):
        c.step()
    assert fsm.state == SEARCH
    c.step(seen(rocket_valid=False))                     # a gap restarts the confirm timer
    for _ in range(int(fsm.p.search_confirm_time / DT) - 2):
        c.step()
    assert fsm.state == SEARCH
    c.run_until(TRACK, seen, t_max=0.1)


def test_happy_path_and_stats():
    c = to_approach()
    fsm = c.fsm
    assert fsm.approaches == 1
    acts = c.run_until(CLAMP, lambda: seen(standoff=max(0.0, 0.15 - 0.3 * fsm.time_in_state())))
    assert grips(acts) == ['close']
    assert transitions(c.step(seen(standoff=0.0, gripper='closed'))) == [VERIFY]
    assert transitions(c.step(seen(standoff=0.0, gripper='closed', grasp_result='holding'))) == [BRAKE]
    c.step(seen(gripper='closed', brake_done=True))      # too early: brake_min_time
    assert fsm.state == BRAKE
    acts = c.run_until(HOLD, lambda: seen(gripper='closed', brake_done=True))
    assert fsm.successes == 1 and fsm.retry_count == 0 and 'catches 1/1' in fsm.stats_text()
    assert any(a[0] == 'info' for a in acts)
    # stays in HOLD until release, then opens and goes home (no retry counted)
    for _ in range(100):
        c.step(seen(gripper='closed', rocket_valid=False))
    assert fsm.state == HOLD
    acts = c.step(FsmInputs(gripper='closed', commands=['r']))
    assert transitions(acts) == [RETREAT] and grips(acts) == ['open']
    assert fsm.reference_mode() == HOLD                  # jaws not open yet: do not move
    c.step(FsmInputs(gripper='opening'))
    assert fsm.reference_mode() == HOLD
    c.step(FsmInputs(gripper='open'))
    assert fsm.reference_mode() == RETREAT
    acts = c.step(FsmInputs(gripper='open', at_search_pose=True))
    assert transitions(acts) == [SEARCH] and fsm.misses == 0 and not fsm.waiting_for_go


def test_track_loses_rocket_and_waits_for_open_jaws():
    c = Clock(CatcherFSM())
    c.run_until(TRACK, seen)
    c.step(seen(ready=True, gripper='closing'))           # ready, but the jaws are not open
    assert c.fsm.state == TRACK
    assert transitions(c.step(seen(rocket_age=0.6))) == [SEARCH]


def test_approach_abort_is_a_miss_and_lost_only_above_blind_standoff():
    c = to_approach()
    acts = c.step(seen(abort=True, standoff=0.1))
    assert transitions(acts) == [RETREAT] and c.fsm.retry_count == 1 and c.fsm.misses == 1
    c = to_approach()
    c.step(seen(rocket_valid=False, standoff=0.05))        # blind: keep going
    assert c.fsm.state == APPROACH
    assert transitions(c.step(seen(rocket_valid=False, standoff=0.1))) == []      # one bad tick: not lost yet
    assert transitions(c.step(seen(rocket_valid=False, standoff=0.1), dt=0.7)) == [SEARCH]
    assert c.fsm.retry_count == 0


def test_track_survives_brief_invalid_ticks():
    """Lab 2026-12-03: one invalid estimator tick flipped TRACK -> SEARCH. Only invalid for longer than
    lost_timeout (0.5 s) is lost."""
    c = Clock(CatcherFSM())
    c.run_until(TRACK, seen)
    for _ in range(3):
        c.step(seen(rocket_valid=False))
        assert c.fsm.state == TRACK
        c.step(seen())
    c.step(seen(rocket_valid=False))
    assert transitions(c.step(seen(rocket_valid=False), dt=0.6)) == [SEARCH]


def test_clamp_and_verify_timeouts_and_missed_grasp():
    p = FsmParams()
    c = to_approach()
    c.step(seen(standoff=0.0))
    assert c.fsm.state == CLAMP
    acts = c.run_until(RETREAT, lambda: seen(standoff=0.0, gripper='closing'))
    assert c.fsm.time_in_state() == 0.0 and grips(acts) == ['open']
    assert c.t == pytest.approx(c.fsm.entered)
    c = to_approach()
    c.step(seen(standoff=0.0))
    c.step(seen(gripper='closed'))
    assert c.fsm.state == VERIFY
    assert transitions(c.step(seen(gripper='closed', grasp_result='missed'))) == [RETREAT]
    c = to_approach()
    c.step(seen(standoff=0.0))
    c.step(seen(gripper='closed'))
    t0 = c.t
    c.run_until(RETREAT, lambda: seen(gripper='closed'))
    assert c.t - t0 == pytest.approx(p.verify_timeout, abs=1.5 * DT)


@pytest.mark.parametrize('where', [BRAKE, HOLD])
def test_slip_is_a_miss(where):
    c = to_approach()
    c.step(seen(standoff=0.0))
    c.step(seen(gripper='closed'))
    c.step(seen(gripper='closed', grasp_result='holding'))
    if where == HOLD:
        c.run_until(HOLD, lambda: seen(gripper='closed', brake_done=True))
    acts = c.step(seen(gripper='closed', slipped=True))
    assert transitions(acts) == [RETREAT] and grips(acts) == ['open'] and c.fsm.retry_count == 1


def test_max_retries_then_go():
    fsm = CatcherFSM(FsmParams(max_retries=2))
    c = Clock(fsm)
    for k in range(2):
        c.run_until(TRACK, seen)
        c.run_until(APPROACH, lambda: seen(ready=True))
        c.step(seen(abort=True))
        c.run_until(SEARCH, lambda: FsmInputs(gripper='open', at_search_pose=True))
    assert fsm.waiting_for_go and fsm.retry_count == 2
    for _ in range(100):
        c.step()
    assert fsm.state == SEARCH                            # does not lock on while waiting
    acts = c.step(seen(commands=['g']))
    assert not fsm.waiting_for_go and fsm.retry_count == 0 and any(a[0] == 'info' for a in acts)
    c.run_until(TRACK, seen)


def test_approach_timeout_is_a_miss():
    c = to_approach()
    t0 = c.t
    acts = c.run_until(RETREAT, lambda: seen(standoff=0.05, rocket_valid=False))   # blind and stuck
    assert c.t - t0 == pytest.approx(c.fsm.p.approach_timeout, abs=1.5 * DT)
    assert any(a[0] == 'transition' and a[3] == 'approach timeout' for a in acts) and c.fsm.misses == 1


def test_retreat_timeout():
    c = to_approach()
    c.step(seen(abort=True))
    t0 = c.t
    c.run_until(SEARCH, lambda: FsmInputs(gripper='open'))
    assert c.t - t0 == pytest.approx(c.fsm.p.retreat_timeout, abs=1.5 * DT)


def test_stop_from_any_state_is_final_and_release_ignored_elsewhere():
    c = to_approach()
    acts = c.step(seen(commands=['r']))
    assert any(a[0] == 'info' and 'release' in a[1] for a in acts) and c.fsm.state == APPROACH
    acts = c.step(seen(commands=['nonsense']))
    assert any(a[0] == 'info' and 'unknown' in a[1] for a in acts)
    assert transitions(c.step(seen(commands=['x']))) == [STOP]
    assert c.step(seen(commands=['g'])) == [] and c.fsm.state == STOP


def test_retreat_opens_jaws_only_when_not_open():
    c = to_approach()
    assert grips(c.step(seen(abort=True, gripper='open'))) == []


# ----------------------------------------------------------------------------- gripper model
def test_gripper_timed_toggles():
    g = GripperModel('open', close_time=0.5, open_time=0.4)
    assert not g.request('open', 0.0)
    assert g.request('close', 0.0) and g.state == 'closing' and g.toggles_in_flight == 1
    assert not g.request('close', 0.1)
    assert not g.tick(0.49) and g.tick(0.5) and g.is_closed()
    assert not g.on_result(True)
    assert g.request('open', 1.0) and g.tick(1.4) and g.is_open()
    with pytest.raises(ValueError):
        g.request('wiggle', 0.0)
    with pytest.raises(ValueError):
        GripperModel('half')


def test_gripper_failed_toggle_rolls_back_or_becomes_unknown():
    g = GripperModel('open')
    g.request('close', 0.0)
    assert g.on_result(False) and g.is_open()            # newest in flight: roll back
    g.request('close', 1.0)
    g.request('open', 1.1)                               # second toggle while the first is in flight
    assert g.toggles_in_flight == 2
    assert g.on_result(False) and g.state == 'unknown'   # parity lost
    assert not g.request('close', 2.0)                   # never close blind
    assert g.request('open', 2.0) and g.tick(3.0) and g.is_open()   # opening from unknown is assumed
    assert not g.on_result(True)                         # nothing pending is fine


# ----------------------------------------------------------------------------- jaw region / checks
def test_held_axis_and_jaw_region_geometry():
    # v4 default roll: approach z, closing -x -> held axis along tcp +-y, upward in base_link
    a, n = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    R = build_grasp_rotation(a, n, 'z', '-x')
    ax = held_axis_tcp('z', '-x', R)
    assert np.allclose(np.abs(ax), [0, 1, 0]) and (R @ ax)[2] > 0.99
    reg = make_jaw_region('z', '-x', -0.03, R, rocket_length=0.15, max_tilt_deg=20.0)
    on_axis = 0.03 * ax                                   # the tracked point (centroid) when held as planned
    assert reg.inside(on_axis, 0.01)
    s, d = reg.coords(on_axis + np.array([0.0, 0.0, 0.02]))
    assert np.isclose(s, 0.03) and np.isclose(d, 0.02)
    assert not reg.inside(np.array([0.0, 0.0, 0.10]), 0.03)       # hanging 10 cm in front of the jaws
    assert not reg.inside(0.3 * ax, 0.03)                         # beyond the rocket length
    assert reg.inside(0.10 * ax + np.array([0.03, 0, 0]), 0.0)    # tilted in the jaws: inside the cone
    r2 = JawRegion([0, 0, 0], [0, 2.0, 0])
    assert np.allclose(r2.n, [0, 1, 0])


def test_grasp_check_outcomes():
    reg = JawRegion([0, 0.03, 0], [0, 1, 0])
    rng = np.random.default_rng(0)
    gc = GraspCheck(verify_window=0.4)
    gc.start(1.0, reg)
    for k in range(5):
        gc.add(1.0 + 0.07 * k, [0, 0.03, 0] + rng.normal(0, 0.002, 3))
    assert gc.update(1.2) is None
    res = gc.update(1.4)
    assert res.result == 'holding' and res.samples == 5 and not gc.running
    gc.start(2.0, reg)
    for k in range(5):
        gc.add(2.0 + 0.07 * k, [0, 0.03, 0.12])           # in front of the jaws
    res = gc.update(2.5)
    assert res.result == 'missed' and 'off the jaw axis' in res.reason
    gc.start(3.0, reg)
    for k in range(5):
        gc.add(3.0 + 0.07 * k, np.array([0, 0.03, 0.03 * (-1) ** k]))   # mean inside, scattered
    res = gc.update(3.5)
    assert res.result == 'missed' and 'spread' in res.reason
    gc.start(4.0, reg)
    gc.add(3.9, [0, 0, 0])                                # before the window: ignored
    assert gc.update(4.5).result == 'holding'             # unseen -> unseen_result
    gm = GraspCheck(unseen_result='missed')
    gm.start(0.0, reg)
    assert gm.update(1.0).result == 'missed'
    with pytest.raises(ValueError):
        GraspCheck(unseen_result='maybe')


def test_slip_watch():
    reg = JawRegion([0, 0.03, 0], [0, 1, 0])
    sw = SlipWatch(slip_tol=0.05, slip_time=0.2)
    sw.add(0.0, [0, 0, 1.0])                              # not started: ignored
    assert not sw.check(1.0)
    sw.start(reg)
    sw.add(0.0, [0, 0.03, 0.0])
    sw.add(0.1, [0, 0.03, 0.2])                           # out
    assert not sw.check(0.25)
    sw.add(0.25, [0, 0.03, 0.0])                          # back in: timer reset
    assert not sw.check(0.5)
    sw.add(0.6, [0, 0.03, 0.2])
    assert not sw.check(0.75) and sw.check(0.85) and 'off the jaw axis' in sw.reason
    sw.start(reg)
    assert not sw.check(5.0)                              # seeing nothing is not a slip


def test_early_close_commits_the_approach():
    c = to_approach(CatcherFSM(FsmParams(close_standoff=0.04)))
    assert grips(c.step(seen(standoff=0.06))) == []
    acts = c.step(seen(standoff=0.035))
    assert grips(acts) == ['close'] and c.fsm.state == APPROACH
    # committed: neither an abort nor a lost rocket ends it while the jaws close
    assert transitions(c.step(seen(standoff=0.02, gripper='closing', abort=True))) == []
    assert transitions(c.step(seen(standoff=0.01, gripper='closing', rocket_valid=False), dt=0.7)) == []
    acts = c.step(seen(standoff=0.002, gripper='closing'))
    assert transitions(acts) == [CLAMP] and grips(acts) == ['close']    # GripperModel ignores the 2nd close
    # off by default: no early close
    c = to_approach()
    assert grips(c.step(seen(standoff=0.01))) == []


def test_retrack_after_a_miss_and_unlimited_retries():
    c = to_approach(CatcherFSM(FsmParams(retrack=True, max_retries=0)))
    for k in range(8):
        c.step(seen(abort=True, standoff=0.1))
        assert c.fsm.state == RETREAT
        c.step(seen(gripper='opening'))
        assert c.fsm.state == RETREAT                          # jaws not open yet
        assert transitions(c.step(seen())) == [TRACK]         # open + rocket in view: straight back
        c.run_until(APPROACH, lambda: seen(ready=True))
    assert c.fsm.retry_count == 8 and not c.fsm.waiting_for_go
    # without the rocket in view it still goes home
    c.step(seen(abort=True, standoff=0.1))
    assert transitions(c.step(seen(rocket_valid=False, rocket_age=1.0))) == []
    assert c.fsm.state == RETREAT


def test_swing_timing_waits_for_a_good_moment_then_gives_up():
    c = Clock(CatcherFSM(FsmParams(swing_timing=True, max_timing_wait=0.5)))
    c.step(seen(detection_rate=0.0))
    c.run_until(TRACK, seen)
    for _ in range(20):
        assert transitions(c.step(seen(ready=True, timing_ok=False))) == []
    acts = c.step(seen(ready=True, timing_ok=True, timing_note='slow'))
    assert transitions(acts) == [APPROACH] and 'timed' in acts[0][3]
    # never a good moment: go after max_timing_wait of continuous readiness
    c = Clock(CatcherFSM(FsmParams(swing_timing=True, max_timing_wait=0.5)))
    c.step(seen(detection_rate=0.0))
    c.run_until(TRACK, seen)
    acts = c.run_until(APPROACH, lambda: seen(ready=True, timing_ok=False))
    assert 'anyway' in [a for a in acts if a[0] == 'transition'][0][3]
