"""Tests for the catch supervisor state machine (supervisor_core, no ROS).

A small simulator drives time in 20 ms ticks (the node's 50 Hz) and plays the other nodes:
by default the rocket/readiness/reference topics are fresh every tick and the grasp
reference reports the mode it was made for one tick late (as it would on the real system).
"""
import math

import pytest

from rocket_catcher import topics
from rocket_catcher.supervisor_core import (
    APPROACH, BRAKE, CLAMP, DATA_STATES, HOLD, INIT, RETREAT, SAFE_STOP, SEARCH, STATES, TRACK,
    VERIFY, SupervisorCore, SupervisorInputs, SupervisorParams, feedforward_point_speed)

DT = 0.02


class Sim:
    def __init__(self, **params):
        self.p = SupervisorParams(**params)
        self.core = SupervisorCore(self.p)
        self.t = 0.0
        self.i = SupervisorInputs()
        self.fresh = True             # rocket / readiness / reference arrive every tick
        self.follow_mode = True       # reference.mode = supervisor state of the previous tick
        self.actions = []             # every action ever emitted, with its time
        self.i.rocket_valid = True
        self.i.rocket_measurement_age = 0.01
        self.i.rocket_detection_rate = 1.0
        self.i.standoff = 0.10
        self.i.gripper_state = 'unknown'

    @property
    def state(self):
        return self.core.state

    def step(self, *ops):
        self.t += DT
        if self.fresh:
            self.i.rocket_rx = self.t
            self.i.readiness_rx = self.t
            self.i.reference_rx = self.t
        if self.follow_mode:
            self.i.reference_mode = self.core.state
        self.i.operator = list(ops)
        out = self.core.step(self.t, self.i)
        self.i.operator = []
        self.actions.extend((self.t, a) for a in out)
        return out

    def run(self, seconds, *ops):
        out = []
        n = int(round(seconds / DT))
        for k in range(n):
            out += self.step(*(ops if k == 0 else ()))
        return out

    def run_until(self, state, max_seconds=10.0):
        out = []
        for _ in range(int(max_seconds / DT)):
            out += self.step()
            if self.state == state:
                return out
        raise AssertionError(f'never reached {state}, stuck in {self.state}')

    def count(self, action, since=-1.0):
        return sum(1 for (t, a) in self.actions if a == action and t > since)

    def transitions(self):
        return [(a[1], a[2]) for (_, a) in self.actions if a[0] == 'transition']

    # ---- canned scenario pieces
    def to_search(self):
        self.step()
        self.i.gripper_state = 'open'
        self.step('g')
        assert self.state == SEARCH

    def to_track(self):
        self.to_search()
        self.run_until(TRACK)

    def to_approach(self):
        self.to_track()
        self.i.ready = True
        self.step()
        assert self.state == APPROACH
        self.i.ready = False

    def to_clamp(self):
        self.to_approach()
        self.i.standoff = 0.002
        self.run_until(CLAMP)

    def to_verify(self):
        self.to_clamp()
        self.i.gripper_state = 'closing'
        self.run(0.1)
        self.i.gripper_state = 'closed'
        self.step()
        assert self.state == VERIFY

    def to_brake(self):
        self.to_verify()
        self.i.gripper_state = 'holding'
        self.i.reference_v_ff = (0.2, 0.0, 0.0)
        self.step()
        assert self.state == BRAKE

    def to_hold(self):
        self.to_brake()
        self.i.reference_v_ff = (0.0, 0.0, 0.0)
        self.run_until(HOLD)

    def finish_retreat(self):
        """Grasp reference backs off to d0 and the gripper reports open."""
        assert self.state == RETREAT
        self.i.gripper_state = 'open'
        self.i.standoff = 0.10


# --------------------------------------------------------------------------- basics

def test_states_match_topics():
    assert STATES == topics.STATES
    assert set(DATA_STATES) == {TRACK, APPROACH, CLAMP, VERIFY}


def test_feedforward_point_speed():
    # pdot = v_s + w x p: pure rotation about z through the origin moves p=(1,0,0) at speed |w|.
    assert feedforward_point_speed((0, 0, 0), (0, 0, 2.0), (1.0, 0, 0)) == pytest.approx(2.0)
    # a spatial twist describing pure rotation about z through p has v_s = -w x p -> point at rest
    w, p = (0.0, 0.0, 1.0), (0.5, 0.2, 0.3)
    v = tuple(-c for c in (w[1] * p[2] - w[2] * p[1], w[2] * p[0] - w[0] * p[2], w[0] * p[1] - w[1] * p[0]))
    assert feedforward_point_speed(v, w, p) == pytest.approx(0.0, abs=1e-12)


def test_init_requests_open_once_and_waits_for_g():
    s = Sim()
    out = s.step()
    assert ('transition', '', INIT, 'startup') in out
    assert out.count(('gripper', 'open')) == 1
    s.run(1.0)
    assert s.state == INIT                      # gripper not open yet
    s.step('g')                                 # 'g' before the gripper is open is remembered
    assert s.state == INIT
    s.i.gripper_state = 'open'
    s.step()
    assert s.state == SEARCH
    assert s.count(('gripper', 'open')) == 1


def test_auto_start():
    s = Sim(auto_start=True)
    s.step()
    s.i.gripper_state = 'open'
    s.step()
    assert s.state == SEARCH


# --------------------------------------------------------------------------- happy path

def test_full_happy_path():
    s = Sim()
    s.to_search()
    # SEARCH -> TRACK needs search_confirm_time (0.3 s) of steady detection
    s.run(0.26)
    assert s.state == SEARCH
    s.run_until(TRACK, max_seconds=0.1)
    s.i.ready = True
    s.step()
    assert s.state == APPROACH
    assert s.core.approaches == 1
    # the reference still reports the previous mode on the first APPROACH tick -> no clamp yet
    s.i.standoff = 0.05
    s.run(0.2)
    assert s.state == APPROACH
    s.i.standoff = 0.002
    s.step()
    assert s.state == CLAMP
    t_clamp = s.t
    assert s.count(('gripper', 'close')) == 1
    s.i.gripper_state = 'closing'
    s.run(0.3)
    s.i.gripper_state = 'closed'
    s.step()
    assert s.state == VERIFY
    s.i.gripper_state = 'holding'
    s.i.reference_v_ff = (0.3, 0.0, 0.0)
    s.step()
    assert s.state == BRAKE
    s.run(0.5)
    assert s.state == BRAKE                     # reference still moving
    s.i.reference_v_ff = (0.001, 0.0, 0.0)
    s.step()
    assert s.state == HOLD
    assert s.core.successes == 1 and s.core.retry_count == 0
    assert s.core.success_rate() == 1.0
    assert s.transitions() == [('', INIT), (INIT, SEARCH), (SEARCH, TRACK), (TRACK, APPROACH),
                               (APPROACH, CLAMP), (CLAMP, VERIFY), (VERIFY, BRAKE), (BRAKE, HOLD)]
    # entry actions exactly once
    assert s.count(('gripper', 'close')) == 1
    assert s.count(('gripper', 'open'), since=t_clamp) == 0
    s.run(2.0)
    assert s.state == HOLD                      # HOLD stays until 'r' / slip / stop


def test_brake_waits_min_time():
    s = Sim()
    s.to_brake()
    s.i.reference_v_ff = (0.0, 0.0, 0.0)        # already at rest
    t0 = s.t
    s.run_until(HOLD)
    assert s.t - t0 >= s.p.brake_min_time - 1e-9


def test_approach_needs_open_gripper():
    s = Sim()
    s.to_track()
    s.i.gripper_state = 'closed'
    s.i.ready = True
    s.run(0.5)
    assert s.state == TRACK


# --------------------------------------------------------------------------- misses and retries

def test_abort_in_approach_retreats_then_retries():
    s = Sim()
    s.to_approach()
    s.i.abort = True
    s.step()
    s.i.abort = False
    assert s.state == RETREAT
    assert s.core.retry_count == 1 and s.core.misses == 1
    t_retreat = s.t
    assert s.count(('gripper', 'open'), since=t_retreat - 1e-9) == 1
    # gripper already open and the reference is still at d0 -> done once the reference is in RETREAT
    s.run_until(TRACK, max_seconds=0.2)
    assert s.core.retry_count == 1
    assert s.transitions()[-2:] == [(APPROACH, RETREAT), (RETREAT, TRACK)]
    assert s.count(('gripper', 'open'), since=t_retreat - 1e-9) == 1   # no extra open on TRACK


def test_missed_grasp():
    s = Sim()
    s.to_verify()
    s.i.gripper_state = 'missed'
    s.step()
    assert s.state == RETREAT and s.core.retry_count == 1
    s.i.standoff = 0.05
    s.run(0.5)
    assert s.state == RETREAT                   # still backing off
    s.finish_retreat()
    s.step()
    assert s.state == TRACK
    assert s.core.success_rate() == 0.0


def test_clamp_goes_straight_to_verify_if_closed_was_skipped():
    s = Sim()
    s.to_clamp()
    s.i.gripper_state = 'missed'
    s.step()
    assert s.state == VERIFY
    s.step()
    assert s.state == RETREAT


def test_slip_in_hold_and_brake():
    for start in ('to_hold', 'to_brake'):
        s = Sim()
        getattr(s, start)()
        s.i.gripper_state = 'slipped'
        s.step()
        assert s.state == RETREAT
        assert s.core.retry_count == 1
        s.finish_retreat()
        s.step()
        assert s.state == TRACK


def test_max_retries_parks_in_search_until_g():
    s = Sim(max_retries=5)
    s.to_approach()
    for k in range(1, 6):
        s.i.abort = True
        s.step()
        s.i.abort = False
        assert s.state == RETREAT and s.core.retry_count == k
        s.finish_retreat()
        s.step()
        if k < 5:
            assert s.state == TRACK
            s.i.ready = True
            s.step()
            s.i.ready = False
            assert s.state == APPROACH
    assert s.state == SEARCH
    assert s.core.waiting_for_operator
    s.run(3.0)                                  # rocket in view, but parked
    assert s.state == SEARCH
    s.step('g')
    assert not s.core.waiting_for_operator and s.core.retry_count == 0
    s.run_until(TRACK)
    assert s.core.approaches == 5 and s.core.successes == 0


def test_success_resets_retry_count():
    s = Sim()
    s.to_approach()
    s.i.abort = True
    s.step()
    s.i.abort = False
    s.finish_retreat()
    s.step()
    assert s.state == TRACK and s.core.retry_count == 1
    s.i.ready = True
    s.step()
    s.i.ready = False
    s.i.standoff = 0.002
    s.run_until(CLAMP)
    s.i.gripper_state = 'closed'
    s.step()
    s.i.gripper_state = 'holding'
    s.step()
    s.run_until(HOLD)
    assert s.core.retry_count == 0
    assert s.core.success_rate() == pytest.approx(0.5)


# --------------------------------------------------------------------------- lost / stale

def test_lost_rocket_in_track():
    s = Sim()
    s.to_track()
    s.i.rocket_valid = False
    s.step()
    assert s.state == SEARCH
    # aging measurement (valid flag still true) also counts as lost
    s.i.rocket_valid = True
    s.run_until(TRACK)
    s.i.rocket_measurement_age = 0.35
    s.step()
    assert s.state == SEARCH


def test_lost_rocket_in_approach_uses_longer_timeout():
    s = Sim()
    s.to_approach()
    s.i.rocket_measurement_age = 0.4           # lost for TRACK, fine for APPROACH
    s.run(0.2)
    assert s.state == APPROACH
    s.i.rocket_measurement_age = 0.55
    s.step()
    assert s.state == SEARCH
    assert s.core.retry_count == 0              # not a miss


def test_search_needs_continuous_detection():
    s = Sim()
    s.to_search()
    for _ in range(5):
        s.i.rocket_detection_rate = 0.9
        s.run(0.2)
        s.i.rocket_detection_rate = 0.5         # streak broken before 0.3 s
        s.step()
    assert s.state == SEARCH
    s.i.rocket_detection_rate = 0.9
    s.run_until(TRACK, max_seconds=0.4)


@pytest.mark.parametrize('stage', ['to_track', 'to_approach', 'to_clamp', 'to_verify'])
def test_stale_inputs_go_to_search(stage):
    s = Sim()
    getattr(s, stage)()
    s.fresh = False
    t0 = s.t
    s.run_until(SEARCH, max_seconds=1.0)        # (in TRACK the aging rocket counts as lost first)
    assert s.t - t0 <= s.p.stale_timeout + DT + 1e-9
    assert s.transitions()[-1][1] == SEARCH
    assert s.core.retry_count == 0


def test_stale_reference_alone_triggers():
    s = Sim()
    s.to_track()
    s.fresh = False
    s.i.rocket_rx = s.i.readiness_rx = s.t + 10.0     # these keep "arriving"
    s.run(0.6)
    assert s.state == SEARCH


# --------------------------------------------------------------------------- timeouts

def test_clamp_timeout():
    s = Sim()
    s.to_clamp()
    t0 = s.t
    s.run_until(RETREAT, max_seconds=3.0)
    assert s.t - t0 == pytest.approx(s.p.clamp_timeout, abs=DT + 1e-9)
    assert s.core.retry_count == 1


def test_verify_timeout():
    s = Sim()
    s.to_verify()
    t0 = s.t
    s.run_until(RETREAT, max_seconds=3.0)
    assert s.t - t0 == pytest.approx(s.p.verify_timeout, abs=DT + 1e-9)
    assert s.core.retry_count == 1


def test_retreat_timeout():
    s = Sim()
    s.to_verify()
    s.i.gripper_state = 'missed'
    s.step()
    assert s.state == RETREAT
    t0 = s.t
    s.i.standoff = 0.02                         # never backs off, gripper never reports open
    s.run_until(TRACK, max_seconds=4.0)
    assert s.t - t0 == pytest.approx(s.p.retreat_timeout, abs=DT + 1e-9)
    # jaws were not confirmed open -> TRACK re-requests open, exactly once
    assert s.actions[-1][1] == ('gripper', 'open')
    t_track = s.t
    s.run(1.0)
    assert s.count(('gripper', 'open'), since=t_track) == 0


# --------------------------------------------------------------------------- SAFE_STOP

@pytest.mark.parametrize('stage', ['step', 'to_search', 'to_track', 'to_approach', 'to_clamp',
                                   'to_verify', 'to_brake', 'to_hold'])
def test_operator_stop_from_any_state_and_reset(stage):
    s = Sim()
    getattr(s, stage)()
    s.step('x')
    assert s.state == SAFE_STOP
    assert s.count(('stop',)) == 1
    s.run(1.0, 'x')                             # repeated 'x' does nothing more
    s.i.rocket_valid = False
    s.i.gripper_state = 'slipped'
    s.run(1.0, 'g')                             # nothing but 'reset' leaves SAFE_STOP
    assert s.state == SAFE_STOP
    assert s.count(('stop',)) == 1
    out = s.step('reset')
    assert s.state == INIT
    assert ('stop_reset',) in out and ('gripper', 'open') in out
    assert s.transitions()[-2:] == [(s.transitions()[-2][0], SAFE_STOP), (SAFE_STOP, INIT)]


def test_safety_fault_and_reset_grace():
    s = Sim()
    s.to_approach()
    s.i.safety_status, s.i.safety_rx = 'workspace', s.t   # not a fault status by default
    s.step()
    assert s.state == APPROACH
    s.i.safety_status, s.i.safety_rx = 'latched', s.t
    s.step()
    assert s.state == SAFE_STOP and s.count(('stop',)) == 1
    s.step('reset')
    assert s.state == INIT
    # the filter still says 'latched' for a moment (async unlatch): ignored ...
    s.i.safety_rx = s.t + DT
    s.run(0.3)
    assert s.state == INIT
    # ... then it reports ok, and a later fault counts again immediately
    s.i.safety_status, s.i.safety_rx = 'ok', s.t + DT
    s.step()
    s.i.gripper_state = 'open'
    s.step('g')
    assert s.state == SEARCH
    s.i.safety_status, s.i.safety_rx = 'latched', s.t + DT
    s.step()
    assert s.state == SAFE_STOP


def test_failed_reset_returns_to_safe_stop_after_grace():
    s = Sim()
    s.to_track()
    s.i.safety_status, s.i.safety_rx = 'latched', s.t
    s.step()
    s.step('reset')
    assert s.state == INIT
    t0 = s.t
    s.i.safety_rx = s.t + 100.0                 # keeps saying 'latched'
    s.run_until(SAFE_STOP, max_seconds=2.0)
    assert s.t - t0 == pytest.approx(s.p.safety_reset_grace, abs=DT + 1e-9)


# --------------------------------------------------------------------------- release

def test_release_from_hold_is_not_a_miss():
    s = Sim()
    s.to_hold()
    approaches = s.core.approaches
    t_r = s.t
    out = s.step('r')
    assert s.state == RETREAT
    assert out.count(('gripper', 'open')) == 1
    assert s.core.retry_count == 0 and s.core.misses == 0
    s.i.gripper_state = 'opening'
    s.i.standoff = 0.03
    s.run(0.5)
    assert s.state == RETREAT
    s.finish_retreat()
    s.step()
    assert s.state == SEARCH
    assert not s.core.waiting_for_operator
    assert s.core.retry_count == 0 and s.core.misses == 0
    assert s.count(('gripper', 'open'), since=t_r) == 1
    # a fresh catch cycle starts on its own
    s.run_until(TRACK)
    assert s.core.approaches == approaches


def test_r_ignored_outside_hold():
    s = Sim()
    s.to_brake()
    out = s.step('r')
    assert s.state == BRAKE
    assert any(a[0] == 'info' for a in out)


def test_unknown_operator_command_ignored():
    s = Sim()
    s.to_track()
    out = s.step('jump')
    assert s.state == TRACK
    assert any(a[0] == 'info' and 'jump' in a[1] for a in out)


def test_entry_actions_exactly_once_per_entry():
    s = Sim()
    s.to_clamp()
    s.run(1.0)
    assert s.count(('gripper', 'close')) == 1
    s.run_until(RETREAT, max_seconds=2.0)       # clamp timeout
    t0 = s.t - 1e-9
    s.run(0.5)
    assert s.count(('gripper', 'open'), since=t0) == 1
    assert s.count(('gripper', 'close')) == 1
    # every transition carries its entry actions in the same step, never later
    for (t, a) in s.actions:
        if a[0] == 'gripper' and a[1] == 'close':
            assert (t, ('transition', APPROACH, CLAMP, 'standoff closed')) in s.actions
    assert not math.isnan(s.core.entered)


def test_wants_gripper_hook():
    """The node re-sends a refused gripper request only while the state still wants it."""
    s = Sim()
    s.step()
    assert s.core.wants_gripper('open') and not s.core.wants_gripper('close')   # INIT
    s.i.gripper_state = 'open'
    s.step('g')
    s.run_until(TRACK)
    s.i.ready = True
    s.step()
    s.i.standoff = 0.002
    s.run_until(CLAMP)
    assert s.core.wants_gripper('close') and not s.core.wants_gripper('open')   # CLAMP
    s.run_until(RETREAT, max_seconds=3.0)                                          # clamp timeout
    assert s.core.wants_gripper('open') and not s.core.wants_gripper('close')
    s.step('x')
    assert not s.core.wants_gripper('open') and not s.core.wants_gripper('close')  # SAFE_STOP


# --------------------------------------------------------------------------- blind commit in APPROACH
def test_lost_rocket_below_blind_standoff_does_not_end_the_attempt():
    s = Sim()                                   # blind_standoff 0.04
    s.to_approach()
    s.step()                                    # reference now made for APPROACH
    s.i.standoff = 0.02
    s.i.rocket_valid = False                    # gripper housing hides the rocket
    s.i.rocket_measurement_age = 0.8
    s.run(0.3)
    assert s.state == APPROACH
    s.i.standoff = 0.002
    s.step()
    assert s.state == CLAMP
    assert s.core.retry_count == 0


def test_lost_rocket_above_blind_standoff_still_counts():
    s = Sim(blind_standoff=0.04)
    s.to_approach()
    s.step()
    s.i.standoff = 0.06
    s.i.rocket_valid = False
    s.step()
    assert s.state == SEARCH


def test_blind_needs_a_reference_made_for_approach():
    """Right after TRACK -> APPROACH the reference still carries TRACK: no blind commit from a stale standoff."""
    s = Sim()
    s.to_track()
    s.i.standoff = 0.0                          # (a TRACK reference would never say this; worst case)
    s.i.ready = True
    s.follow_mode = False
    s.i.reference_mode = TRACK
    s.step()
    assert s.state == APPROACH
    s.i.rocket_valid = False
    s.step()
    assert s.state == SEARCH


def test_blind_commit_keeps_abort_and_safety():
    s = Sim()
    s.to_approach()
    s.step()
    s.i.standoff = 0.02
    s.i.abort = True                            # readiness still aborts on a jump / bad pose
    s.step()
    assert s.state == RETREAT
    s = Sim()
    s.to_approach()
    s.step()
    s.i.standoff = 0.02
    s.i.rocket_valid = False
    s.i.safety_rx = s.t
    s.i.safety_status = 'latched'
    s.step()
    assert s.state == SAFE_STOP
