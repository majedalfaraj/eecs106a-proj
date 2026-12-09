"""Lab Dec 9: (1) a hand-moved rocket left the view, the arm held still, went home after 1.5 s and never saw it
again -> lost_hold 3 s and a 10 cm back-off for a wider view first; (2) "snappier, more aggression ONLY on that
last part" -> approach_speed_gain / approach_accel_gain (APPROACH / CLOSE only); that faulted C306A3 on a go in
the lab (9:30 AM), so the gains are 1.0 (off) again."""

import numpy as np

from rocket_catcher.catch_plan import UP
from rocket_catcher.catcher_core import CatcherCore, CoreParams
from rocket_catcher.controller_v5 import CartesianController
from rocket_catcher.fsm_v5 import FsmV5Params
from rocket_catcher.grasp_reference import build_grasp_rotation

R_FACING = build_grasp_rotation(UP, np.array([0.0, 1.0, 0.0]))
ROCKET = np.array([0.0, 0.70, 0.40])


def run(T, see_until=1e9, seed=0, **kw):
    rng = np.random.default_rng(seed)
    core = CatcherCore(CoreParams(**kw), controller=CartesianController(v_max=0.4, a_max=1.2))
    p, vel = np.array([0.0, 0.45, 0.40]), np.zeros(3)
    core.set_search_pose(p, R_FACING)
    t, dt, next_cam = 0.0, 0.01, 0.0
    log = []
    while t < T:
        if t >= next_cam and t < see_until:
            next_cam += 0.05
            core.add_top(t - 0.1, ROCKET + np.array([0, 0, 0.85 * 0.165]) + rng.normal(0, 0.005, 3))
        out = core.tick(t, dt, dict(p=p.copy(), R=R_FACING.copy(), v=vel.copy()))
        for kind in out.gripper:
            core.gripper.on_result(True)
        vel = out.v if out.active else np.zeros(3)
        p = p + vel * dt
        log.append((t, core.fsm.state, out.speed_gain, out.accel_gain, core.ctrl.v_max, core.ctrl.a_max,
                    p.copy(), float(np.linalg.norm(vel))))
        t += dt
    return core, log


def test_no_approach_boost_by_default():
    # the 1.4 / 1.35 approach boost with t_min 0.9 faulted C306A3 on a go (lab Dec 9, 9:30 AM): off again
    core, log = run(6.0, t_min=1.2)
    assert 'APPROACH' in [s for _, s, *_ in log]
    for _, s, sg, ag, vm, am, _, _ in log:
        assert sg == 1.0 and ag == 1.0 and abs(vm - 0.4) < 1e-9 and abs(am - 1.2) < 1e-9
    assert abs(core.T_go - 1.2) < 1e-6
    assert CoreParams().t_min == 1.2 and CoreParams().push_speed == 0.08


def test_approach_boost_switch_only_touches_the_approach():
    core, log = run(6.0, t_min=0.9, approach_speed_gain=1.4, approach_accel_gain=1.35)
    for _, s, sg, ag, vm, am, _, _ in log:
        if s in ('APPROACH', 'CLOSE'):
            assert sg == 1.4 and abs(vm - 0.56) < 1e-9 and abs(am - 1.62) < 1e-9
        else:
            assert sg == 1.0 and abs(vm - 0.4) < 1e-9 and abs(am - 1.2) < 1e-9


def test_lost_rocket_backs_off_then_goes_home_after_3_s():
    # tracks (t_max 0: never goes in), then the camera stops seeing it at 2.0 s
    core, log = run(6.5, see_until=2.0, t_max=0.0)
    by_t = {round(t, 2): (s, p) for t, s, _, _, _, _, p, _ in log}
    assert by_t[1.9][0] == 'TRACK'
    p_hover = by_t[1.9][1]
    n = (ROCKET - p_hover)
    n[2] = 0.0
    n /= np.linalg.norm(n)
    # short dropout: no motion yet (lost after lost_timeout 0.3 s, back-off starts 0.5 s later)
    assert np.linalg.norm(by_t[2.5][1] - p_hover) < 0.01
    # still TRACK at 4.5 s (lost_hold 3 s), backed off ~10 cm along -n
    s, p = by_t[4.5]
    assert s == 'TRACK'
    assert 0.08 < float((p_hover - p) @ n) < 0.12
    # then home
    assert by_t[5.3][0] == 'SEARCH'
    assert FsmV5Params().lost_hold == 3.0


def test_rocket_back_in_view_resumes_tracking_without_going_home():
    # camera off 2.0-3.5 s, then back: never SEARCH
    rng = np.random.default_rng(1)
    core = CatcherCore(CoreParams(t_max=0.0), controller=CartesianController(v_max=0.4, a_max=1.2))
    p, vel = np.array([0.0, 0.45, 0.40]), np.zeros(3)
    core.set_search_pose(p, R_FACING)
    t, dt, next_cam, states = 0.0, 0.01, 0.0, []
    while t < 6.0:
        if t >= next_cam:
            next_cam += 0.05
            if not (2.0 <= t < 3.5):
                core.add_top(t - 0.1, ROCKET + np.array([0, 0, 0.85 * 0.165]) + rng.normal(0, 0.005, 3))
        out = core.tick(t, dt, dict(p=p.copy(), R=R_FACING.copy(), v=vel.copy()))
        vel = out.v if out.active else np.zeros(3)
        p = p + vel * dt
        states.append(core.fsm.state)
        t += dt
    assert 'SEARCH' not in states[100:]
    assert states[-1] == 'TRACK'
    # back at hover (0.20 m short of the grasp point)
    assert abs(float(np.linalg.norm((ROCKET - p)[:2])) - 0.20) < 0.03
