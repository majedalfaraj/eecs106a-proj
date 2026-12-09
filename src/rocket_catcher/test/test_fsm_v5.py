"""fsm_v5: go / close / recovery / verification (no ROS)."""
import numpy as np

from rocket_catcher.fsm_v5 import (APPROACH, BRAKE, CLOSE, HOLD, INSPECT, RELEASE, SEARCH, STOP, TRACK, VERIFY,
                                   CatcherFsmV5, FsmV5Inputs, VerifyV5, parse_command, top_jaw_region)
from rocket_catcher.grasp_reference import build_grasp_rotation


def inp(**kw):
    base = dict(locked=True, age_wrist=0.05, age_any=0.05, gripper='open')
    base.update(kw)
    return FsmV5Inputs(**base)


def to_state(fsm, state):
    fsm.state = state
    fsm.t_entry = fsm.t


def test_search_track_approach():
    f = CatcherFsmV5()
    assert f.step(0.0, inp(locked=False)) == [] and f.state == SEARCH
    f.step(0.1, inp())
    assert f.state == TRACK
    f.step(0.2, inp(go_ok=False))
    assert f.state == TRACK
    f.step(0.3, inp(go_ok=True, go_reason='T 0.8 s'))
    assert f.state == APPROACH and f.stats['approaches'] == 1


def test_close_sends_the_toggle_only_when_the_check_passes():
    f = CatcherFsmV5()
    to_state(f, APPROACH)
    assert f.step(1.0, inp(close_window=True, close_ok=False, close_reason='P 0.1 -> FAIL side')) == []
    acts = f.step(1.01, inp(close_window=True, close_ok=True, close_reason='P 0.5 -> ok'))
    assert f.state == CLOSE and ('gripper', 'close') in acts


def test_skipped_close_backs_off_without_a_toggle():
    f = CatcherFsmV5()
    to_state(f, APPROACH)
    acts = f.step(2.0, inp(close_window=True, close_ok=False, close_late=True, close_reason='P 0.1 -> FAIL depth,side'))
    assert f.state == TRACK and not any(a[0] == 'gripper' for a in acts)
    assert f.stats['skipped'] == 1 and f.skip_reasons == {'depth': 1, 'side': 1}


def test_blind_end_of_the_approach_is_expected_but_bounded():
    f = CatcherFsmV5()
    to_state(f, APPROACH)
    f.step(1.0, inp(age_wrist=0.4, age_any=0.4, blind_expected=True))
    assert f.state == APPROACH                         # inside the blind zone: keep going on the prediction
    f.step(1.1, inp(age_wrist=0.4, age_any=0.4, blind_expected=False))
    assert f.state == APPROACH                         # stale before the blind zone: commits (lab Dec 8)
    to_state(f, APPROACH)
    f.step(1.2, inp(age_wrist=1.1, age_any=1.1, blind_expected=True))
    assert f.state == TRACK                            # nothing from either camera for > blind_max


def test_after_the_toggle_anything_unclear_goes_to_inspect():
    f = CatcherFsmV5()
    to_state(f, CLOSE)
    f.step(1.0, inp(gripper='open'))                   # toggle failed and rolled back
    assert f.state == INSPECT
    to_state(f, VERIFY)
    f.step(2.0, inp(gripper='closed', verify_result='unverified', verify_reason='nothing seen'))
    assert f.state == RELEASE and f.stats['unverified'] == 1          # opens and retries by itself


def test_close_then_verify_then_brake_hold_release():
    f = CatcherFsmV5()
    to_state(f, CLOSE)
    f.step(0.0, inp(gripper='closing'))
    acts = f.step(0.6, inp(gripper='closing'))
    assert f.state == VERIFY and ('verify', 'start') in acts
    f.step(1.0, inp(gripper='closed', verify_result='held', verify_reason='wrist'))
    assert f.state == BRAKE
    f.step(1.5, inp(gripper='closed', brake_done=True))
    assert f.state == HOLD
    acts = f.step(2.0, inp(gripper='closed', commands=['r']))
    assert f.state == RELEASE and ('gripper', 'open') in acts
    f.step(2.6, inp(gripper='open'))
    assert f.state == TRACK


def test_missed_opens_and_tracks_again():
    f = CatcherFsmV5()
    to_state(f, VERIFY)
    acts = f.step(1.0, inp(gripper='closed', verify_result='missed', verify_reason='swinging away'))
    assert f.state == RELEASE and ('gripper', 'open') in acts and f.stats['missed'] == 1


def test_inspect_commands_and_stop():
    f = CatcherFsmV5()
    to_state(f, INSPECT)
    f.step(1.0, inp(gripper='closed', commands=['h']))
    assert f.state == HOLD and f.stats['held'] == 1
    f.step(1.1, inp(gripper='closed', commands=['x']))
    assert f.state == STOP
    assert parse_command('R') == 'release' and parse_command('?') is None


def test_track_loses_the_rocket_and_goes_home():
    f = CatcherFsmV5()
    to_state(f, TRACK)
    f.step(1.0, inp(age_wrist=2.5, age_any=2.5))
    assert f.state == TRACK                     # lost_hold 3 s (Dec 9; was 1.5)
    f.step(2.0, inp(age_wrist=3.1, age_any=3.1))
    assert f.state == SEARCH


def test_verify_wrist_tripod_and_unverified():
    R = build_grasp_rotation(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), 'z', '-x')
    region = top_jaw_region('z', '-x', R, 10.0, 0.165)
    up = 0.85 * 0.165 * region.n
    v = VerifyV5()
    v.start(0.0, region)
    for k in range(5):
        v.add_wrist(0.05 * k, up + 0.002 * k)
    assert v.update(0.3) is None
    assert v.update(0.4)[0] == 'held'
    v.start(1.0, region)
    for k in range(5):
        v.add_wrist(1.0 + 0.05 * k, up + np.array([0.0, 0.10, 0.0]))     # 10 cm in front of the jaws
    assert v.update(1.5)[0] == 'missed'
    v.start(2.0, region)
    for k in range(5):
        v.add_tripod(2.0 + 0.05 * k, 0.01)
    assert v.update(2.5)[0] == 'held'
    v.start(3.0, region)
    assert v.update(3.5)[0] == 'unverified'
