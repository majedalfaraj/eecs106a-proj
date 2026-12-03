"""Tests for safety_core.SafetyFilter (module 7). Pure Python, no ROS.

Run: cd /tmp/claude-0/ws/src/rocket_catcher && python3 -m pytest -q test/test_safety_filter.py
"""
import numpy as np
import pytest

from catcher_kinematics import UR7E_TWISTS, spatial_jacobian
from rocket_catcher.safety_core import SafetyFilter, cap_speed, point_jacobian

DT = 1.0 / 125.0
Q0 = np.array([0.1, -1.2, 1.3, -1.5, -1.5, 0.2])   # a generic, non-singular UR7e configuration
P_INSIDE = np.array([0.40, 0.10, 0.50])             # well inside the robot.yaml box


BOX_MAX = (0.70, 0.70, 0.90)   # the wall tests below were written for a +x wall at 0.70 (robot.yaml now has 0.90)


def make(**kw):
    kw.setdefault('workspace_max', BOX_MAX)
    return SafetyFilter(**kw)


def run(f, t0, n, q=Q0, p=P_INSIDE, cmd=None):
    """Tick the filter n times from t0 (sending cmd every tick if given). Returns (t, outs, statuses)."""
    t = t0
    outs, sts = [], []
    for _ in range(n):
        t += DT
        if cmd is not None:
            f.set_command(t, cmd)
        out, st = f.step(t, q, p, DT)
        outs.append(out)
        sts.append(st)
    return t, np.array(outs), sts


def J_p(q=Q0, p=P_INSIDE):
    return point_jacobian(spatial_jacobian(UR7E_TWISTS, q), p)


def qdot_for(pdot, q=Q0, p=P_INSIDE):
    """Joint velocity giving the tcp point velocity pdot (min-norm least squares)."""
    return np.linalg.pinv(J_p(q, p)) @ np.asarray(pdot, dtype=float)


# ----------------------------------------------------------------------------- speed cap
def test_speed_cap_scales_whole_vector_and_keeps_direction():
    v = np.array([3.0, -1.5, 0.5, 0.0, 2.0, -0.3])
    out = cap_speed(v, 1.0)
    assert np.max(np.abs(out)) == pytest.approx(1.0)
    assert abs(out[0]) == pytest.approx(1.0)                 # the biggest joint sits at the limit
    assert np.allclose(out / np.linalg.norm(out), v / np.linalg.norm(v))   # same direction
    small = np.array([0.5, -0.2, 0, 0, 0, 0])
    assert np.allclose(cap_speed(small, 1.0), small)         # under the cap: untouched


def test_speed_cap_in_filter_steady_state():
    f = make(workspace_enabled=False, joint_limits_enabled=False)
    cmd = np.array([2.0, -1.0, 0.5, 0.0, 0.0, 0.0])
    _, outs, sts = run(f, 0.0, 200, cmd=cmd)
    assert sts[-1] == 'ok'
    assert np.max(np.abs(outs[-1])) == pytest.approx(1.0)
    assert np.allclose(outs[-1], cmd / 2.0)


# ----------------------------------------------------------------------------- acceleration
def test_accel_limit_ramps_up_in_a_straight_line():
    f = make(workspace_enabled=False, joint_limits_enabled=False, max_joint_accel=4.0)
    cmd = np.array([1.0, 0.5, 0.0, -0.25, 0.0, 0.0])
    _, outs, _ = run(f, 0.0, 100, cmd=cmd)
    steps = np.abs(np.diff(np.vstack([np.zeros(6), outs]), axis=0))
    assert np.all(steps <= 4.0 * DT + 1e-12)                 # never more than a_max * dt per tick
    assert np.max(np.abs(outs[0])) == pytest.approx(4.0 * DT)
    # Ramping from rest keeps the output parallel to the command.
    for o in outs[:5]:
        assert np.allclose(o / np.linalg.norm(o), cmd / np.linalg.norm(cmd))
    # Reaches the command after |1.0| / 4.0 = 0.25 s (~32 ticks).
    k = int(np.ceil(0.25 / DT))
    assert not np.allclose(outs[k - 3], cmd)
    assert np.allclose(outs[k + 1], cmd)


# ----------------------------------------------------------------------------- watchdog
def test_watchdog_decelerates_to_zero_with_stop_decel():
    f = make(workspace_enabled=False, joint_limits_enabled=False, stop_decel=8.0,
             watchdog_timeout=0.05)
    cmd = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t, outs, sts = run(f, 0.0, 60, cmd=cmd)
    assert np.allclose(outs[-1], cmd) and sts[-1] == 'ok'
    # Stop sending commands.
    t, outs, sts = run(f, t, 60)
    n_ok = int(0.05 / DT)                                    # still fresh for watchdog_timeout
    assert all(s == 'ok' for s in sts[:n_ok - 1])
    assert sts[-1] == 'watchdog'
    i = sts.index('watchdog')
    prev = outs[i - 1][0]
    assert prev == pytest.approx(1.0)
    # Decelerates at stop_decel (not a step, not the gentler max_joint_accel).
    assert outs[i][0] == pytest.approx(prev - 8.0 * DT)
    assert np.all(np.diff(outs[i:, 0]) <= 1e-12)
    assert np.allclose(outs[-1], 0.0)
    assert np.all(outs[i:, 0] >= 0.0)                        # no overshoot


def test_no_command_ever_is_watchdog_and_zero():
    f = make()
    _, outs, sts = run(f, 0.0, 5)
    assert all(s == 'watchdog' for s in sts)
    assert np.allclose(outs, 0.0)


def test_no_joint_states_outputs_zeros_immediately():
    f = make(workspace_enabled=False, joint_limits_enabled=False)
    t, outs, _ = run(f, 0.0, 60, cmd=np.array([0.8, 0, 0, 0, 0, 0]))
    assert outs[-1][0] == pytest.approx(0.8)
    f.set_command(t + DT, [0.8, 0, 0, 0, 0, 0])
    out, st = f.step(t + DT, None, P_INSIDE, DT)
    assert st == 'no_joint_states'
    assert np.allclose(out, 0.0)


# ----------------------------------------------------------------------------- latch
def test_latch_holds_zero_until_reset():
    f = make(workspace_enabled=False, joint_limits_enabled=False, stop_decel=8.0)
    cmd = np.array([0.0, 0.6, 0.0, 0.0, 0.0, 0.0])
    t, outs, _ = run(f, 0.0, 50, cmd=cmd)
    assert np.allclose(outs[-1], cmd)
    f.latch()
    # The controller keeps commanding motion: the filter ignores it.
    t, outs, sts = run(f, t, 200, cmd=cmd)
    assert all(s == 'latched' for s in sts)
    assert outs[0][1] == pytest.approx(0.6 - 8.0 * DT)       # firm ramp down, not a step
    assert np.allclose(outs[-150:], 0.0)
    f.reset()
    out, st = f.step(t + DT, Q0, P_INSIDE, DT)               # old command dropped on reset
    assert st == 'watchdog' and np.allclose(out, 0.0)
    t, outs, sts = run(f, t + DT, 50, cmd=cmd)               # fresh commands move it again
    assert sts[-1] == 'ok' and np.allclose(outs[-1], cmd)


# ----------------------------------------------------------------------------- workspace
def predicted(f, q, p, qdot):
    return p + f.lookahead * (J_p(q, p) @ qdot)


def test_outward_command_is_reduced_to_stay_inside_box():
    f = make(joint_limits_enabled=False)
    p = np.array([0.68, 0.10, 0.50])                         # 2 cm from the +x wall (0.70)
    pdot_cmd = np.array([0.5, 0.2, 0.0])                     # 0.05 m out in lookahead
    cmd = qdot_for(pdot_cmd, p=p)
    cmd = cmd * min(1.0, 0.8 / np.max(np.abs(cmd)))          # keep under the speed cap
    pdot_cmd = J_p(p=p) @ cmd
    assert predicted(f, Q0, p, cmd)[0] > 0.70               # unfiltered: would leave
    safe, active = f.workspace_filter(Q0, p, cmd)
    assert active
    p_next = predicted(f, Q0, p, safe)
    assert p_next[0] <= 0.70 + 1e-4                          # stays inside
    assert p_next[0] == pytest.approx(0.70, abs=1e-3)        # only the outward part is removed
    assert np.linalg.norm(safe) > 0.1 * np.linalg.norm(cmd)  # still allowed to move
    # Through the full step (after the ramp settles) the output obeys the wall too.
    _, outs, sts = run(f, 0.0, 150, p=p, cmd=cmd)
    assert sts[-1] == 'workspace'
    assert predicted(f, Q0, p, outs[-1])[0] <= 0.70 + 1e-4


def test_inward_command_passes_unchanged():
    f = make(joint_limits_enabled=False)
    p = np.array([0.68, 0.10, 0.50])
    cmd = qdot_for([-0.3, 0.0, 0.0], p=p)
    cmd = cmd * min(1.0, 0.8 / np.max(np.abs(cmd)))
    safe, active = f.workspace_filter(Q0, p, cmd)
    assert not active and np.allclose(safe, cmd)
    _, outs, sts = run(f, 0.0, 150, p=p, cmd=cmd)
    assert sts[-1] == 'ok' and np.allclose(outs[-1], cmd)


def test_min_radius_keeps_tool_away_from_base_axis():
    f = make(joint_limits_enabled=False)
    p = np.array([0.27, 0.0, 0.50])                          # 2 cm outside r_min = 0.25
    cmd = qdot_for([-0.5, 0.0, 0.0], p=p)
    cmd = cmd * min(1.0, 0.8 / np.max(np.abs(cmd)))
    assert np.hypot(*predicted(f, Q0, p, cmd)[:2]) < 0.25
    safe, active = f.workspace_filter(Q0, p, cmd)
    assert active
    assert np.hypot(*predicted(f, Q0, p, safe)[:2]) >= 0.25 - 1e-4


def test_box_corner_both_walls_respected():
    f = make(joint_limits_enabled=False)
    p = np.array([0.69, 0.69, 0.89])                         # 1 cm from three walls
    cmd = qdot_for([0.4, 0.4, 0.4], p=p)
    cmd = cmd * min(1.0, 0.8 / np.max(np.abs(cmd)))
    assert np.all(predicted(f, Q0, p, cmd) > f.workspace_max)   # unfiltered: leaves through all 3
    safe, active = f.workspace_filter(Q0, p, cmd)
    assert active
    assert np.all(predicted(f, Q0, p, safe) <= f.workspace_max + 1e-4)


def test_already_outside_stops_unless_moving_back_in():
    f = make(joint_limits_enabled=False)
    p = np.array([0.72, 0.10, 0.50])                         # 2 cm past the +x wall
    tangential = qdot_for([0.0, 0.3, 0.0], p=p)
    safe, active = f.workspace_filter(Q0, p, tangential)
    assert active and np.allclose(safe, 0.0)
    inward = qdot_for([-0.3, 0.0, 0.0], p=p)
    safe, active = f.workspace_filter(Q0, p, inward)
    assert np.allclose(safe, inward)


def test_missing_tcp_pose_stops():
    f = make(joint_limits_enabled=False)
    _, outs, sts = run(f, 0.0, 100, p=None, cmd=np.array([0.5, 0, 0, 0, 0, 0]))
    assert sts[-1] == 'workspace' and np.allclose(outs[-1], 0.0)


# ----------------------------------------------------------------------------- joint limits
def test_joint_limit_blocks_motion_past_limit():
    f = make(workspace_enabled=False, lookahead=0.1)
    cmd = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0])          # elbow toward +pi
    q_near = Q0.copy()
    q_near[2] = np.pi - 0.01
    _, outs, _ = run(f, 0.0, 100, q=q_near, cmd=cmd)
    assert outs[-1][2] == pytest.approx(0.01 / 0.1)          # slowed: (limit - q) / lookahead
    assert f.joint_limit_active
    q_past = Q0.copy()
    q_past[2] = np.pi + 0.01
    _, outs, _ = run(f, 1.0, 100, q=q_past, cmd=cmd)
    assert outs[-1][2] == pytest.approx(0.0, abs=1e-12)      # blocked
    _, outs, _ = run(f, 2.0, 100, q=q_past, cmd=-cmd)
    assert outs[-1][2] == pytest.approx(-0.5)                # moving back is allowed
    f2 = make(workspace_enabled=False, joint_limits_enabled=False)
    _, outs, _ = run(f2, 0.0, 100, q=q_past, cmd=cmd)
    assert outs[-1][2] == pytest.approx(0.5)                 # disabled -> untouched


# ----------------------------------------------------------------------------- robustness
def test_output_always_finite_and_bounded():
    rng = np.random.default_rng(0)
    f = make()
    t = 0.0
    bad_cmds = [np.full(6, np.nan), np.array([np.inf, 0, 0, 0, 0, 0]), np.zeros(5)]
    for cmd in bad_cmds:
        assert not f.set_command(t, cmd)                     # rejected
    prev = np.zeros(6)
    for k in range(2000):
        t += DT
        if k % 3:
            f.set_command(t, rng.normal(scale=3.0, size=6))
        q = Q0 + rng.normal(scale=0.5, size=6)
        p = rng.uniform(-1.0, 1.0, size=3)
        if k % 97 == 0:
            q = np.full(6, np.nan)
        if k % 89 == 0:
            p = np.array([np.nan, 0.0, 0.0])
        dt = DT if k % 101 else float('inf')
        out, st = f.step(t, q, p, dt)
        assert np.all(np.isfinite(out))
        assert np.max(np.abs(out)) <= 1.0 + 1e-9
        assert st in ('ok', 'watchdog', 'workspace', 'latched', 'no_joint_states')
        if st != 'no_joint_states':
            assert np.max(np.abs(out - prev)) <= 8.0 * 0.1 + 1e-9   # dt is clamped to max_dt
        prev = out


# ----------------------------------------------------------------------------- default (placeholder) box
def test_default_box_matches_robot_yaml_and_leaves_room_past_the_rocket():
    """The rocket hangs ~0.70 m in front of the base and the hand moves it ~10 cm further: the +x wall
    must not sit on it (it used to be exactly 0.70 and clamped the final approach)."""
    import inspect
    import os

    import yaml

    from rocket_catcher.grasp_reference_core import GraspReference
    cfg = os.path.join(os.path.dirname(__file__), '..', 'config', 'robot.yaml')
    with open(cfg) as f:
        rp = yaml.safe_load(f)['/**']['ros__parameters']
    f_def = SafetyFilter()
    ref_defaults = inspect.signature(GraspReference.__init__).parameters
    for key in ('workspace_min', 'workspace_max'):
        np.testing.assert_allclose(getattr(f_def, key), rp[key])
        np.testing.assert_allclose(ref_defaults[key].default, rp[key])
    assert rp['workspace_max'][0] >= 0.80
    # tcp at x = 0.72 (past the old wall) pushing outward: the default filter leaves it alone
    p = np.array([0.72, 0.0, 0.50])
    cmd = qdot_for([0.2, 0.0, 0.0], p=p)
    cmd = cmd * min(1.0, 0.8 / np.max(np.abs(cmd)))
    safe, active = SafetyFilter(joint_limits_enabled=False).workspace_filter(Q0, p, cmd)
    assert not active and np.allclose(safe, cmd)
