"""Saved arm poses: free-drive the arm somewhere once, save it, and send it back there later (instead of tuck +
free-drive every run).

    ros2 run rocket_catcher pose save start        # save the arm's current joints as 'start'
    ros2 run rocket_catcher pose go start          # move back there (shows the move, asks y/N first)
    ros2 run rocket_catcher pose list
    ros2 run rocket_catcher pose delete start

Poses live in ~/rocket_poses.yaml (joint angles in degrees, editable by hand; --file to use another file).
'go' switches to the scaled joint trajectory controller (what `main` switches back to when it exits) and sends
one smooth (quintic, zero speed at both ends) joint-space move to the EXACT saved angles, so the arm comes back
in the same configuration (no wrist flip). It is slow on purpose: the slowest joint takes max(2 s,
|change| / --speed). The path is a straight line in joint space, not a planned one: watch the arm, keep a hand
on the e-stop, and Ctrl-C stops it (the goal is cancelled). Do not run it while `main` is running.
"""
import argparse
import math
import os
import subprocess
import sys
import time

import yaml

JOINT_NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint',
               'wrist_3_joint']
SHORT = ['pan', 'lift', 'elbow', 'wrist1', 'wrist2', 'wrist3']
DEFAULT_FILE = '~/rocket_poses.yaml'
ACTION = '/scaled_joint_trajectory_controller/follow_joint_trajectory'
BIG_MOVE_DEG = 90.0


# ----------------------------------------------------------------------------- pure helpers (tested)
def load_poses(path):
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return {str(k): v for k, v in data.items()}


def save_poses(path, poses):
    path = os.path.expanduser(path)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        yaml.safe_dump(poses, f, sort_keys=True)
    os.replace(tmp, path)


def make_entry(q_rad, note=''):
    return {'joints_deg': [round(math.degrees(x), 3) for x in q_rad], 'saved': time.strftime('%Y-%m-%d %H:%M'),
            'note': note}


def entry_joints(entry):
    """Saved joints in radians, controller order."""
    q = entry['joints_deg'] if isinstance(entry, dict) else entry
    if len(q) != 6:
        raise ValueError(f'a pose needs 6 joint angles, got {len(q)}')
    return [math.radians(float(x)) for x in q]


def ordered(names, positions):
    """/joint_states comes in its own order: put it in JOINT_NAMES order."""
    d = dict(zip(names, positions))
    missing = [n for n in JOINT_NAMES if n not in d]
    if missing:
        raise ValueError(f'/joint_states has no {missing}')
    return [float(d[n]) for n in JOINT_NAMES]


def move_time(q_now, q_goal, speed, t_min=2.0):
    """Duration of the move: the joint that moves most goes at about `speed` rad/s on average."""
    dq = max(abs(a - b) for a, b in zip(q_goal, q_now))
    return max(t_min, dq / max(speed, 1e-3))


def describe(q_now, q_goal):
    parts = []
    for s, a, b in zip(SHORT, q_now, q_goal):
        parts.append(f'{s} {math.degrees(a):7.1f} -> {math.degrees(b):7.1f} ({math.degrees(b - a):+6.1f})')
    return '\n  '.join(parts)


# ----------------------------------------------------------------------------- ROS part
def read_joints(node, timeout=5.0):
    import rclpy
    from sensor_msgs.msg import JointState
    got = {}
    sub = node.create_subscription(JointState, '/joint_states', lambda m: got.setdefault('m', m), 10)
    t_end = time.monotonic() + timeout
    while 'm' not in got and time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    if 'm' not in got:
        raise RuntimeError('no /joint_states in 5 s: is the robot driver (bringup) running?')
    return ordered(list(got['m'].name), list(got['m'].position))


def activate_trajectory_controller():
    cmd = ['ros2', 'control', 'switch_controllers', '--deactivate', 'forward_velocity_controller',
           '--activate', 'scaled_joint_trajectory_controller']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if r.returncode != 0 and 'already active' not in (r.stderr + r.stdout):
        print(f'(controller switch said: {(r.stderr or r.stdout).strip()[:200]})')


def go(node, q_goal, T):
    import rclpy
    from rclpy.action import ActionClient
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    client = ActionClient(node, FollowJointTrajectory, ACTION)
    if not client.wait_for_server(timeout_sec=5.0):
        raise RuntimeError(f'{ACTION} is not available (robot driver running? external control program playing?)')
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINT_NAMES
    pt = JointTrajectoryPoint()
    pt.positions = list(q_goal)
    pt.velocities = [0.0] * 6
    pt.accelerations = [0.0] * 6
    pt.time_from_start = Duration(sec=int(T), nanosec=int((T - int(T)) * 1e9))
    goal.trajectory.points = [pt]
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    handle = fut.result()
    if handle is None or not handle.accepted:
        raise RuntimeError('the trajectory controller rejected the move')
    res = handle.get_result_async()
    try:
        while not res.done():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print('\nCtrl-C: cancelling the move')
        c = handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node, c, timeout_sec=2.0)
        raise
    r = res.result().result
    if r.error_code != 0:
        raise RuntimeError(f'move ended with error {r.error_code}: {r.error_string}')


def main(argv=None):
    p = argparse.ArgumentParser(description='Save the arm pose and go back to it later.')
    p.add_argument('cmd', choices=['save', 'go', 'list', 'delete'])
    p.add_argument('name', nargs='?', default='start')
    p.add_argument('--file', default=DEFAULT_FILE)
    p.add_argument('--speed', type=float, default=0.35, help='rad/s, average speed of the joint that moves most')
    p.add_argument('--yes', '-y', action='store_true', help='do not ask before moving')
    p.add_argument('--note', default='')
    a = p.parse_args(argv if argv is not None else [x for x in sys.argv[1:] if not x.startswith('--ros-args')])

    poses = load_poses(a.file)
    if a.cmd == 'list':
        if not poses:
            print(f'no poses in {os.path.expanduser(a.file)}')
        for k, v in poses.items():
            print(f"{k:12s} {' '.join(f'{x:7.1f}' for x in v['joints_deg'])}  ({v.get('saved', '')}) {v.get('note', '')}")
        return
    if a.cmd == 'delete':
        if poses.pop(a.name, None) is None:
            print(f'no pose {a.name!r}')
            return
        save_poses(a.file, poses)
        print(f'deleted {a.name!r}')
        return
    if a.cmd == 'go' and a.name not in poses:
        print(f'no pose {a.name!r} in {os.path.expanduser(a.file)} (have: {", ".join(poses) or "none"})')
        sys.exit(1)

    import rclpy
    rclpy.init()
    node = rclpy.create_node('rocket_pose')
    try:
        q_now = read_joints(node)
        if a.cmd == 'save':
            if a.name in poses:
                print(f'overwriting {a.name!r}')
            poses[a.name] = make_entry(q_now, a.note)
            save_poses(a.file, poses)
            print(f"saved {a.name!r}: {' '.join(f'{x:.1f}' for x in poses[a.name]['joints_deg'])} deg -> "
                  f'{os.path.expanduser(a.file)}')
            return
        q_goal = entry_joints(poses[a.name])
        T = move_time(q_now, q_goal, a.speed)
        print(f'Move to {a.name!r} in {T:.1f} s (straight line in joint space, NOT collision-checked):\n  '
              + describe(q_now, q_goal))
        if max(abs(x - y) for x, y in zip(q_goal, q_now)) < math.radians(0.5):
            print('already there')
            return
        if max(abs(x - y) for x, y in zip(q_goal, q_now)) > math.radians(BIG_MOVE_DEG):
            print(f'NOTE: a joint turns more than {BIG_MOVE_DEG:.0f} deg; check the path is clear.')
        if not a.yes and input('Move? [y/N] ').strip().lower() != 'y':
            print('not moving')
            return
        activate_trajectory_controller()
        go(node, q_goal, T)
        print(f'at {a.name!r}')
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        print(f'pose {a.cmd}: {e}')
        sys.exit(1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
