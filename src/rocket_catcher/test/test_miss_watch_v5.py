"""Continuous miss watch (Dec 9) and the --pose jaw record helpers (no ROS)."""
import math

import numpy as np

from rocket_catcher.catch_plan import UP
from rocket_catcher.catcher_core import CatcherCore, CoreParams, MissWatch
from rocket_catcher.fsm import find_open_service, jaw_word, read_jaw_record, write_jaw_record
from rocket_catcher.fsm_v5 import BRAKE, HOLD, RELEASE, VERIFY
from rocket_catcher.grasp_reference import build_grasp_rotation

RATE = 1 / 20.0


def feed(w, pts_fn, T=1.0):
    fired, t = False, 0.0
    while t < T and not fired:
        g = pts_fn(t)
        if g is not None:
            w.add(t, g)
        fired = w.check(t)
        t += RATE
    return fired


def test_held_rocket_or_nothing_seen_never_fires():
    w = MissWatch()
    assert not feed(w, lambda t: None, 3.0)
    rng = np.random.default_rng(0)
    # a rocket inside the jaws (moves with them) seen with 1 cm jitter
    assert not feed(MissWatch(), lambda t: np.array([0.0, 0.0, 0.03]) + rng.normal(0, 0.01, 3), 3.0)


def test_still_far_blob_with_depth_jitter_does_not_fire():
    rng = np.random.default_rng(1)
    for _ in range(20):
        assert not feed(MissWatch(), lambda t: np.array([0.05, 0.0, 0.30]) + rng.normal(0, 0.02, 3), 5.0)


def test_backoff_from_a_still_missed_rocket_fires():
    def seen(t):                                   # jaws back off 15 cm in 0.8 s, the rocket stays put
        s = min(t / 0.8, 1.0)
        return np.array([0.0, 0.0, 0.10 + 0.15 * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)])
    assert feed(MissWatch(), seen, 1.5)


def test_rocket_swinging_away_from_the_jaws_fires():
    # missed rocket hanging on its line, swinging 8 cm at ~0.55 Hz, seen ~25 cm in front of the jaws
    w = MissWatch()
    assert feed(w, lambda t: np.array([0.08 * math.sin(3.4 * t), 0.0, 0.25]), 1.5)
    assert 'moving' in w.reason


def test_background_and_few_points_do_not_fire():
    assert not feed(MissWatch(), lambda t: np.array([0.3 * math.sin(3 * t), 0.0, 1.2]), 2.0)   # beyond max_dist
    w = MissWatch()
    for k in range(4):                                       # only 4 points in the window
        w.add(0.1 * k, np.array([0.05 * k, 0.0, 0.3]))
        assert not w.check(0.1 * k)


def _core_in(state):
    core = CatcherCore(CoreParams())
    R = build_grasp_rotation(UP, np.array([0.0, 1.0, 0.0]))
    p = np.array([0.0, 0.5, 0.4])
    core.set_search_pose(p, R)
    core.gripper.state = 'closed'
    core.fsm.state = state
    core.fsm.t_entry = 0.0
    core.mwatch.reset()
    return core, p, R


def _run(core, p, R, rocket_fn, T=2.0):
    t, seen = 0.0, []
    next_cam = 0.0
    while t < T:
        if t >= next_cam:
            next_cam += RATE
            top = rocket_fn(t)
            if top is not None:
                core.add_top(t, top)
        out = core.tick(t + 0.1, 0.01, dict(p=p.copy(), R=R.copy(), v=np.zeros(3)))
        seen += [s for _, s in out.logs]
        if core.fsm.state == RELEASE:
            return True, seen
        t += 0.01
    return False, seen


def test_hold_with_a_moving_rocket_in_view_releases_like_r():
    for st in (HOLD, BRAKE):
        core, p, R = _core_in(st)
        front = p + 0.30 * R[:, 2]
        fired, logs = _run(core, p, R, lambda t: front + np.array([0.08 * math.sin(3.4 * t), 0, 0.12]))
        assert fired, st
        assert any('miss watch' in s for s in logs)


def test_hold_with_nothing_in_view_or_a_still_blob_stays():
    core, p, R = _core_in(HOLD)
    assert not _run(core, p, R, lambda t: None)[0]
    core, p, R = _core_in(HOLD)
    rng = np.random.default_rng(2)
    still = p + 0.30 * R[:, 2] + np.array([0, 0, 0.12])
    assert not _run(core, p, R, lambda t: still + rng.normal(0, 0.01, 3))[0]
    assert core.fsm.state == HOLD


def test_jaw_word_and_record(tmp_path):
    assert jaw_word('Gripper opened') == 'open'
    assert jaw_word('Gripper closed') == 'closed'
    assert jaw_word('ok') is None
    f = str(tmp_path / 'jaws')
    assert read_jaw_record(f) == (None, None)
    write_jaw_record('closed', f)
    assert read_jaw_record(f)[0] == 'closed'
    write_jaw_record('unknown', f)                 # ignored
    assert read_jaw_record(f)[0] == 'closed'
    write_jaw_record('open', f)
    assert read_jaw_record(f)[0] == 'open'


def test_find_open_service_ignores_the_toggle():
    svc = [('/toggle_gripper', ['std_srvs/srv/Trigger']), ('/set_io', ['ur_msgs/srv/SetIO'])]
    assert find_open_service(svc) is None
    assert find_open_service(svc + [('/gripper/open', ['std_srvs/srv/Trigger'])]) == '/gripper/open'
    reset = ('/reset_gripper', ['std_srvs/srv/Trigger'])
    assert find_open_service(svc + [reset]) == '/reset_gripper'
    assert find_open_service(svc + [reset, ('/gripper/open', ['std_srvs/srv/Trigger'])]) == '/gripper/open'
    assert find_open_service(svc + [('/reset_gripper', ['std_srvs/srv/Empty'])]) is None
