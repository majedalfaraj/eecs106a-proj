"""Lab Dec 8: main v5 was "super jerky and hit a joint limit almost instantly". Checks of the fixes:
pose blend at the start of tracking, reference low-pass, wrist acceleration limit, refusing a start that
needs a big wrist turn, and the joint guard in main."""

import numpy as np

from rocket_catcher.catch_plan import UP
from rocket_catcher.catcher_core import CatcherCore, CoreParams
from rocket_catcher.controller_v5 import CartesianController, joint_guard, joint_text
from rocket_catcher.grasp_reference import build_grasp_rotation
from rocket_catcher.kinematics import exp_so3


def run_core(R0, p0=(0.0, 0.40, 0.40), rocket=(0.0, 0.70, 0.40), T=3.0, noise=0.015, seed=0, ctrl=None, **kw):
    rng = np.random.default_rng(seed)
    core = CatcherCore(CoreParams(t_max=0.0, **kw), controller=ctrl)      # t_max 0: never goes in (tracking only)
    p, R, vel = np.array(p0, dtype=float), np.array(R0, dtype=float), np.zeros(3)
    core.set_search_pose(p, R)
    t, dt, next_cam = 0.0, 0.01, 0.0
    vs, ws, states = [], [], []
    while t < T:
        if t >= next_cam:
            next_cam += 0.05
            core.add_top(t - 0.1, np.array(rocket) + np.array([0, 0, 0.85 * 0.165]) + rng.normal(0, noise, 3))
        out = core.tick(t, dt, dict(p=p.copy(), R=R.copy(), v=vel.copy()))
        v = out.v if out.active else np.zeros(3)
        w = out.w if out.active else np.zeros(3)
        vel = v
        p = p + v * dt
        R = exp_so3(w * dt) @ R
        vs.append(v.copy())
        ws.append(w.copy())
        states.append(core.fsm.state)
        t += dt
    return core, np.array(vs), np.array(ws), states


R_FACING = build_grasp_rotation(UP, np.array([0.0, 1.0, 0.0]))


OLD = dict(ref_tau=0.0, blend_min=0.0, blend_speed=1e9, blend_rate=1e9, hover_deadband=0.0,
           hover_ff_deadband=0.0)                                             # before Dec 8 night


def test_tracking_starts_without_a_step():
    def accel(**kw):
        _, vs, ws, states = run_core(exp_so3(np.array([0, 0, 0.3])) @ R_FACING, **kw)
        return _accel(vs, ws, states)

    def accel_old():
        ctrl = CartesianController(v_max=0.8, a_max=4.0, w_max=1.0, alpha_max=1e9, out_tau=0.0)
        _, vs, ws, states = run_core(exp_so3(np.array([0, 0, 0.3])) @ R_FACING, ctrl=ctrl, **OLD)
        return _accel(vs, ws, states)

    def _accel(vs, ws, states):
        i0 = states.index('TRACK')
        dv = np.linalg.norm(np.diff(vs, axis=0), axis=1) / 0.01
        dw = np.linalg.norm(np.diff(ws, axis=0), axis=1) / 0.01
        return dv[i0 - 1:i0 + 30].max(), np.sqrt((dv[i0:] ** 2).mean()), dw.max()
    new, old = accel(), accel_old()
    assert old[0] > 3.9 and new[0] < 2.0       # m/s^2 in the first 0.3 s: was a_max (4) at once
    assert new[1] < 0.5 * old[1]               # rms command change while tracking
    assert new[2] <= 3.0 + 1e-6                # rad/s^2: alpha_max


def test_reference_low_pass_cuts_hover_jitter():
    def jitter(tau):
        _, vs, _, states = run_core(R_FACING, p0=(0.0, 0.50, 0.40), T=4.0, ref_tau=tau)
        return float(np.std(np.diff(vs[200:], axis=0)))
    assert jitter(0.08) < 0.7 * jitter(0.0)


def test_a_camera_down_start_is_refused():
    down = build_grasp_rotation(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0]))   # tool z down
    core, vs, ws, states = run_core(down)
    assert 'TRACK' in states and 'APPROACH' not in states
    assert core.turn_note and 'turn' in core.turn_note
    assert np.abs(vs).max() < 1e-9 and np.abs(ws).max() < 1e-9       # holds the start pose


def test_angular_acceleration_limit():
    c = CartesianController(alpha_max=3.0, w_max=0.8, out_tau=0.0)
    R_ref = exp_so3(np.array([0, 0, 1.0]))
    _, w1, _ = c.step(0.01, np.zeros(3), np.zeros(3), R_ref, np.zeros(3), np.eye(3))
    assert abs(np.linalg.norm(w1) - 0.03) < 1e-9


def test_joint_guard():
    q = np.radians([90, -90, 90, -90, -90, 0])
    assert joint_guard(q, np.zeros(6), 0.2) == ''
    q_elbow = np.radians([90, -90, 172, -90, -90, 0])
    assert 'elbow' in joint_guard(q_elbow, np.array([0, 0, 0.5, 0, 0, 0]), 0.2)
    assert joint_guard(q_elbow, np.array([0, 0, -0.5, 0, 0, 0]), 0.2) == ''      # moving away is fine
    assert 'singularity' in joint_guard(q, np.zeros(6), 0.01)
    assert 'elbow' in joint_text(q_elbow, 0.2)
