"""Saved poses (rocket_catcher/poses.py): file round trip, joint order, move time."""
import math

import pytest

from rocket_catcher.poses import (JOINT_NAMES, describe, entry_joints, load_poses, make_entry, move_time, ordered,
                                  save_poses)


def test_save_load_round_trip(tmp_path):
    f = str(tmp_path / 'poses.yaml')
    assert load_poses(f) == {}
    q = [math.radians(x) for x in (264, -61, -102, -37, 91, -180)]
    save_poses(f, {'start': make_entry(q, 'facing the rocket')})
    back = load_poses(f)
    assert back['start']['joints_deg'] == [264.0, -61.0, -102.0, -37.0, 91.0, -180.0]
    assert entry_joints(back['start']) == pytest.approx(q)


def test_joint_states_are_reordered():
    names = ['elbow_joint', 'shoulder_lift_joint', 'shoulder_pan_joint', 'wrist_1_joint', 'wrist_2_joint',
             'wrist_3_joint']
    assert ordered(names, [3, 2, 1, 4, 5, 6]) == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        ordered(JOINT_NAMES[:5], [0] * 5)


def test_move_time_is_slow_and_never_wraps():
    now = [0.0] * 6
    assert move_time(now, [0.1] + [0.0] * 5, 0.35) == 2.0                 # at least 2 s
    assert move_time(now, [math.pi] + [0.0] * 5, 0.35) == pytest.approx(math.pi / 0.35)
    # exact saved angles (no shortest-way wrap): -180 -> 180 is a full turn and takes that long
    assert move_time([-math.pi] + [0.0] * 5, [math.pi] + [0.0] * 5, 0.35) == pytest.approx(2 * math.pi / 0.35)
    assert 'pan' in describe(now, [0.1] + [0.0] * 5)


def test_bad_entry():
    with pytest.raises(ValueError):
        entry_joints({'joints_deg': [1, 2, 3]})
