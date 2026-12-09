#!/usr/bin/env python3
"""Passively record the EECS106A wrist catcher. Run in the sourced ROS 2 lab shell."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime, timezone

TOPICS = (
    '/catcher/measurement', '/catcher/state', '/catcher/goal', '/catcher/tcp', '/catcher/command', '/catcher/stop',
    '/forward_velocity_controller/commands', '/joint_states', '/rocket_pose', '/rocket_top',
    '/rocket_axis', '/rocket_points', '/tf', '/tf_static', '/rosout',
    '/camera/camera/color/camera_info', '/camera/camera/depth/camera_info',
    '/speed_scaling_state_broadcaster/speed_scaling_factor', '/clock',
)
ESSENTIAL = ('/catcher/state', '/catcher/goal', '/catcher/tcp', '/joint_states',
             '/forward_velocity_controller/commands', '/rocket_pose')
QOS = """/tf_static:
  history: keep_last
  depth: 100
  reliability: reliable
  durability: transient_local
"""
GUIDE = """events.csv.gz is a CSV with one row per message, or per transform on /tf and /tf_static.
bag_ns is the recorder timestamp. source_ns is the message header or log timestamp, when present.
Unstamped state and velocity commands have bag time only. /catcher/tcp and /catcher/goal are
stamped by main at publication. They are not independently synchronized sensor measurements.
data_json retains ROS field names. Point cloud rows summarize dimensions and count only;
the SQLite bag retains filtered XYZ points. No full RGB/depth image or raw scene cloud is recorded.
JointState names map to position (rad), velocity (rad/s) and effort when reported. Command arrays
follow the active controller's joint order. Pose translations are meters, orientations quaternions.
Gripper requests, service responses, abort reasons and startup options can appear in /rosout.
A program log or modeled gripper state is not a measurement of finger contact. Record observed
outcomes in --note, or supply them with the bundle. Optional and late-start topics may be absent.
"""


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def event_rows(topic, msg, bag_ns, fields):
    messages = msg.transforms if topic in ('/tf', '/tf_static') else (msg,)
    for item in messages:
        header = getattr(item, 'header', None)
        stamp = header.stamp if header is not None else getattr(item, 'stamp', None)
        if topic == '/rocket_points':
            payload = dict(width=item.width, height=item.height, points=item.width * item.height)
        else:
            payload = fields(item)
        yield (topic, bag_ns, stamp_ns(stamp) if stamp is not None else '',
               header.frame_id if header is not None else '',
               json.dumps(payload, separators=(',', ':')))


def export(run, note):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.convert import message_to_ordereddict
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(run / 'bag'), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    counts = Counter()
    with gzip.open(run / 'events.csv.gz', 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('topic', 'bag_ns', 'source_ns', 'frame_id', 'data_json'))
        while reader.has_next():
            topic, data, ns = reader.read_next()
            counts[topic] += 1
            writer.writerows(event_rows(topic, deserialize_message(data, types[topic]), ns,
                                        message_to_ordereddict))
    missing = [topic for topic in ESSENTIAL if not counts[topic]]
    summary = dict(note=note, messages={topic: counts[topic] for topic in TOPICS},
                   essential_topics_without_messages=missing)
    (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (run / 'README.txt').write_text(GUIDE)
    if missing:
        print('Incomplete capture. No messages on:', ', '.join(missing), file=sys.stderr)
    return sum(counts.values())


def record(run, seconds):
    qos = run / 'qos.yaml'
    qos.write_text(QOS)
    cmd = ['ros2', 'bag', 'record', '-s', 'sqlite3', '-o', str(run / 'bag'),
           '--qos-profile-overrides-path', str(qos), *TOPICS]
    proc = subprocess.Popen(cmd, start_new_session=True)
    print('Recording to', run, '— Ctrl+C finishes this recorder.', flush=True)
    try:
        return proc.wait(timeout=seconds)
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        return proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, help='finish automatically after this many seconds')
    parser.add_argument('--note', default='', help='trial conditions or observed outcome')
    parser.add_argument('--out', type=Path, default=Path.home() / 'catch_runs')
    args = parser.parse_args()
    if args.seconds is not None and not 0 < args.seconds < float('inf'):
        parser.error('--seconds must be positive and finite')
    if not shutil.which('ros2'):
        parser.error('ros2 missing. Use the same sourced ROS 2 environment as the catcher.')
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.convert import message_to_ordereddict
        from rosidl_runtime_py.utilities import get_message
    except ImportError as exc:
        parser.error(f'Use the ROS system Python in the sourced lab shell: {exc}')
    root = args.out.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    tag = datetime.now(timezone.utc).strftime('catch_%Y%m%dT%H%M%SZ_')
    run = Path(tempfile.mkdtemp(prefix=tag, dir=root))
    print('Run directory:', run, flush=True)
    (run / 'conditions.json').write_text(json.dumps({
        'note': args.note, 'ros_distro': os.getenv('ROS_DISTRO'),
        'ros_domain_id': os.getenv('ROS_DOMAIN_ID', '0'), 'requested_seconds': args.seconds,
        'requested_topics': TOPICS}, indent=2))
    rc = record(run, args.seconds)
    if not (run / 'bag' / 'metadata.yaml').exists():
        print('Recorder did not finalize a bag. Inspect:', run, file=sys.stderr)
        return 1
    count = export(run, args.note)
    archive = run.with_suffix('.tar.gz')
    partial = archive.with_suffix('.partial')
    with tarfile.open(partial, 'w:gz', compresslevel=1) as dest:
        dest.add(run, arcname=run.name)
    partial.replace(archive)
    print(f'{count} messages. Share this archive:\n{archive}')
    return 0 if count and rc in (0, 130, -signal.SIGINT) else 1


if __name__ == '__main__':
    sys.exit(main())
