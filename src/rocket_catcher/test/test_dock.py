"""Docking logic (rocket_catcher/dock.py) on a fake arm that follows the commands exactly (joint commands in
joint space, Cartesian commands on the tcp; no ROS)."""
import math

import numpy as np

from rocket_catcher.dock import Docker, DockParams, JointMove, tcp_z

START = np.radians([264, -61, -102, -37, 91, -180])
DOCK = np.radians([240, -70, -95, -50, 91, -180])


def run(force_fn=None, q_touch=None, T=40.0, dt=0.01):
    d = Docker(DOCK, START, q_touch)
    q = START.copy()
    p = np.array([0.2, 0.5, 0.5])
    R = np.eye(3)
    t, phases, events, opened_at = 0.0, [], [], None
    max_qd = 0.0
    while t < T:
        mode, cmd, ev = d.tick(t, dict(p=p.copy(), R=R.copy(), q=q.copy()), force_fn(p) if force_fn else None)
        if mode == 'joint':
            q = q + cmd * dt
            max_qd = max(max_qd, float(np.max(np.abs(cmd))))
        elif mode == 'cart':
            p = p + cmd[0] * dt
        events += ev
        if 'open' in ev:
            opened_at = p.copy()
        if not phases or phases[-1] != d.phase:
            phases.append(d.phase)
        if 'done' in ev:
            break
        t += dt
    return d, phases, opened_at, q, max_qd


def test_full_sequence_with_force_contact():
    table_z = 0.42                                        # contact 8 cm below the dock height
    d, phases, opened, q, max_qd = run(lambda p: np.array([0, 0, 10.0 if p[2] <= table_z else 0.0]))
    assert phases == ['to_dock', 'down_fast', 'down_slow', 'settle', 'open', 'lift', 'to_start', 'done']
    assert 'force bump' in d.contact
    assert abs(opened[2] - table_z) < 0.005               # stopped at the touch (2 cm/s, 10 ms ticks)
    assert np.max(np.abs(q - START)) < math.radians(1.0)  # back at start
    assert max_qd < 1.0                                   # slow joint moves (main also caps and ramps)


def test_no_force_data_stops_at_the_expected_drop():
    d, phases, opened, _, _ = run(None)
    assert 'floor' in d.contact
    assert abs(opened[2] - (0.5 - DockParams().expected_drop)) < 0.005


def test_dock_touch_pose_sets_the_heights():
    q_touch = DOCK.copy()
    q_touch[1] -= math.radians(4)                          # a little lower
    drop = tcp_z(DOCK) - tcp_z(q_touch)
    assert 0.0 < drop < 0.2
    d, phases, opened, _, _ = run(None, q_touch=q_touch)
    assert abs(d.z_touch - (0.5 - drop)) < 1e-6
    assert abs(opened[2] - (d.z_touch - DockParams().press_max)) < 0.005


def test_joint_move_timing():
    m = JointMove(0.0, START, DOCK, DockParams())
    assert m.T == max(2.0, float(np.max(np.abs(DOCK - START))) / 0.35)
    assert np.allclose(m.cmd(0.0, START), 0.0)            # starts from rest
