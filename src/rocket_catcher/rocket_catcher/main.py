#!/usr/bin/env python3
"""
main (v5): the rocket catcher. ROS input / output only; the logic is in catcher_core.py (tested without ROS).

Kept from lab 7 (lab7/src/visual_servoing/visual_servoing/main.py, Daniel Municio, Spring 2026):
switch_controllers(), the TF lookup of wrist_3_link in base_link, the lab spatial Jacobian of wrist_3_link
(UR7E_TWISTS), send_velocity() / send_zero() on /forward_velocity_controller/commands, the ~100 Hz loop
and the finally block. From lab 5: the /toggle_gripper std_srvs/Trigger client, GRIPPER_LENGTH = 0.14 m.
From main_v4 (Dec 4-8 lab fixes): the TF listener on its own thread, spin_pending, camera stamps.

What v5 changes (plan reviewed Dec 8): the tracked point is the GRASP point low on the rocket (from
/rocket_top and the rocket length), estimated by a Kalman filter on the camera stamps (kf_tracker.py);
the arm follows it with target-velocity feedforward + P (controller_v5.py); going in and closing are
separate decisions (catch_plan.py); recovery depends on whether the toggle was sent (fsm_v5.py).
Old behaviour: `ros2 run rocket_catcher main_v4` (config/catcher_v4.yaml).

Run:  ros2 run rocket_catcher main [--dry_run]          (option defaults: config/catcher.yaml)
Keys (type + Enter): x = stop, r = release / open and track again, h = it is holding (after INSPECT).
Topics in:  /rocket_top, /rocket_axis (wrist perception), /tripod/rocket_pose_base (calibrate_tripod),
            /joint_states, /speed_scaling_state_broadcaster/speed_scaling, /catcher/stop, /catcher/command.
Topics out: /catcher/state, /catcher/goal, /catcher/tcp, /catcher/grasp_point, /catcher/debug
            (Float64MultiArray, fields in catcher_core.DEBUG_FIELDS: record it with ros2 bag).
"""

import argparse
import logging
import os
import select
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3Stamped, WrenchStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64, Float64MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

import rocket_catcher.jacobian_func_skeleton as jfs

from . import perception_core as pcore
from .catch_plan import CloseParams
from .catcher_config import apply_config
from .catcher_core import DEBUG_FIELDS, CatcherCore, CoreParams
from .controller_v5 import (JOINT_NAMES, CartesianController, cap_joint_speeds, dls_joint_velocities, joint_guard,
                            joint_text)

try:
    from ur_dashboard_msgs.msg import SafetyMode           # ur_robot_driver: /io_and_status_controller/safety_mode
except ImportError:
    SafetyMode = None
SAFETY_MODES = {1: 'NORMAL', 2: 'REDUCED', 3: 'PROTECTIVE_STOP', 4: 'RECOVERY', 5: 'SAFEGUARD_STOP',
                6: 'SYSTEM_EMERGENCY_STOP', 7: 'ROBOT_EMERGENCY_STOP', 8: 'VIOLATION', 9: 'FAULT',
                10: 'VALIDATE_JOINT_ID', 11: 'UNDEFINED', 12: 'AUTOMATIC_MODE_SAFEGUARD_STOP',
                13: 'SYSTEM_THREE_POSITION_ENABLING_STOP'}
from .fsm import (GRIPPER_STATE_FILE, GripperModel, find_open_service, jaw_word, read_jaw_record,
                  write_jaw_record)
from .fsm_v5 import STOP, FsmV5Params
from .kf_tracker import TrackerParams
from .kinematics import UR7E_TWISTS, quat_to_rot, rot_to_quat, spatial_twist
from . import poses as saved_poses
from .dock import Docker
from .readiness import tcp_point_velocity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GRIPPER_LENGTH = 0.14                 # wrist_3_link -> grasp_tcp along z (lab 5; static_tf_transform.py)
G_TCP = np.eye(4)
G_TCP[2, 3] = GRIPPER_LENGTH
JOINT_STATE_TIMEOUT = 0.1             # s
TF_TIMEOUT = 0.2                      # s
SPEED_SCALING_TOPIC = '/speed_scaling_state_broadcaster/speed_scaling'
FORCE_TOPIC = '/force_torque_sensor_broadcaster/wrench'
# rad/s^2, largest change of any joint speed command per second. Lab Dec 8, 11:15 PM: the robot powered off with
# C306A3 "received joint acceleration target is invalid" (then C271A1 / C281A3 joint fault): the commands stepped
# (go, back-off, zero on a stop). Every command, zeros included, now ramps at this rate (whole vector scaled, so
# the tcp keeps its direction). 6 rad/s^2 still faulted (11:24 PM, per-tick changes up to 8.7 rad/s^2 at
# 0.8 m/s, 4 m/s^2); 2.5 goes with a_max 1 m/s^2 (~2 rad/s^2 at a 0.5 m lever). Raise both together.
JOINT_ACC_PER_A = 2.5      # joint acceleration cap = this x --a_max (rad/s^2 per m/s^2), so raising a_max raises both
# Dec 9 ("snappier, ONLY on that last part"): in APPROACH / CLOSE the core raises v_max / a_max by its approach
# gains (TickOut.speed_gain / accel_gain); the joint speed and acceleration caps go up by the same factors, the
# acceleration cap at most to this (well under the ~6 rad/s^2 that faulted)
JOINT_ACC_BOOST_MAX = 4.0  # rad/s^2
# Dec 9, 4:30 PM (C306A3 while backing off in a stretched pose, shoulder + elbow at the cap for many ticks): the big
# joints (pan, lift, elbow: most inertia) get this share of the acceleration cap, and one command never changes
# by more than cap x JOINT_DT_MAX however late the tick (3.0 x 0.016 = 0.048 rad/s ran fine; 0.064 faulted)
JOINT_ACC_SHARE = np.array([0.8, 0.8, 0.8, 1.0, 1.0, 1.0])
JOINT_DT_MAX = 0.016       # s
# near a singularity small tool motions need big joint motions: below SING_SLOW the joint command is scaled down,
# linearly to SING_SCALE_MIN at SING_FLOOR (the run that faulted sat at s_min 0.14; normal poses 0.17-0.21)
SING_SLOW, SING_FLOOR, SING_SCALE_MIN = 0.15, 0.06, 0.4


def singular_scale(s_min):
    """1 above SING_SLOW, down to SING_SCALE_MIN at SING_FLOOR and below."""
    x = (float(s_min) - SING_FLOOR) / (SING_SLOW - SING_FLOOR)
    return float(min(1.0, max(SING_SCALE_MIN, SING_SCALE_MIN + (1.0 - SING_SCALE_MIN) * x)))


def ramp_step(q_prev, q_target, acc_cap, dt):
    """Next joint command: q_target, or the step toward it scaled (whole vector) so no joint changes by more
    than acc_cap x JOINT_ACC_SHARE x dt, with dt clamped to [0.002, JOINT_DT_MAX]."""
    dt = min(max(float(dt), 0.002), JOINT_DT_MAX)
    step = np.asarray(q_target, dtype=float) - np.asarray(q_prev, dtype=float)
    k = float(np.max(np.abs(step) / (acc_cap * JOINT_ACC_SHARE * dt)))
    if k > 1.0:
        step = step / k
    return np.asarray(q_prev, dtype=float) + step


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class RocketCatcherV5(Node):
    def __init__(self, args):
        super().__init__('rocket_catcher')
        self.args = args
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)   # see main_v4
        self.current_joint_state = None
        self.joint_state_time = None
        self._callbacks_run = 0
        self._warned_frame = False

        a = args
        cp = CoreParams(grasp_percentile=a.grasp_percentile, rocket_length=a.rocket_length,
                        approach_axis=a.approach_axis, closing_axis=a.closing_axis, standoff=a.standoff,
                        blind_distance=a.blind_distance, lead=a.lead, t_min=a.t_min, t_max=a.t_max,
                        back_time=a.back_time, swing_amplitude=a.swing_amplitude, line_length=a.line_length,
                        search_speed=a.search_speed, brake_decel=a.brake_decel, lost_timeout=a.lost_timeout,
                        min_speed_scaling=a.min_speed_scaling, workspace_min=tuple(a.workspace_min),
                        workspace_max=tuple(a.workspace_max), tripod_mode=a.tripod_mode)
        tp = TrackerParams(tau=a.tau, swing_amplitude=a.swing_amplitude, line_length=a.line_length,
                           motion_model=a.motion_model, accel_noise=a.accel_noise, pivot_speed=a.pivot_speed,
                           sigma_wrist=a.sigma_wrist, sigma_tripod=a.sigma_tripod, offset_max=a.tripod_offset_max)
        closep = CloseParams(contact_time=a.contact_time, jaw_open_width=a.jaw_open_width,
                             finger_width=a.finger_width, min_overlap=a.min_overlap, depth_in=a.depth_in,
                             depth_out=a.depth_out, calib_error=a.calib_error, tilt_max_deg=a.tilt_max,
                             close_wait=a.close_wait, kp=a.Kp, p_min=a.p_min)
        fp = FsmV5Params(stale_age=a.stale_age, blind_max=a.blind_max, lost_hold=a.lost_hold,
                         contact_time=a.contact_time, follow_time=a.follow_time)
        ctrl = CartesianController(kp=a.Kp, ki=a.Ki, v_max=a.v_max, a_max=a.a_max)
        self.core = CatcherCore(cp, tp, closep, fp, ctrl, GripperModel(a.gripper_start, a.close_time, a.open_time))

        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 1)
        self.create_subscription(PointStamped, '/rocket_top', self.top_callback, 10)
        self.create_subscription(Vector3Stamped, '/rocket_axis', self.axis_callback, 10)
        if a.tripod_mode != 'off':
            self.create_subscription(PointStamped, '/tripod/rocket_pose_base', self.tripod_callback, 10)
        self.create_subscription(Float64, SPEED_SCALING_TOPIC, self.scaling_callback, 10)
        # docking ('d' + Enter while holding): UR7e built-in force/torque sensor for the touch-down
        self.dock = None
        self._force, self._force_t = None, -1.0
        self._q_start0 = None
        self.create_subscription(WrenchStamped, FORCE_TOPIC, self.force_callback, 10)
        self._scaling_prev = 1.0
        self._safety_prev = 1
        self._hist = []
        if SafetyMode is not None:
            self.create_subscription(SafetyMode, '/io_and_status_controller/safety_mode', self.safety_callback, 10)
        self.create_subscription(Empty, '/catcher/stop', lambda _: self.core.command('x'), 10)
        self.create_subscription(String, '/catcher/command', lambda m: self.core.command(m.data), 10)
        self._velocity_pub = self.create_publisher(Float64MultiArray, '/forward_velocity_controller/commands', 10)
        self._q_sent = np.zeros(6)
        self._gains = (1.0, 1.0)              # (speed, accel) approach gains of the last tick
        self._t_sent = time.monotonic()
        self.gripper_cli = self.create_client(Trigger, '/toggle_gripper')
        self.state_pub = self.create_publisher(String, '/catcher/state', 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/catcher/goal', 10)
        self.tcp_pub = self.create_publisher(PoseStamped, '/catcher/tcp', 10)
        self.grasp_pub = self.create_publisher(PointStamped, '/catcher/grasp_point', 10)
        self.debug_pub = self.create_publisher(Float64MultiArray, '/catcher/debug', 10)
        self._tripod_seen = False

    # ------------------------------------------------------------------ callbacks
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def joint_state_callback(self, msg):
        self._callbacks_run += 1
        self.current_joint_state = msg
        self.joint_state_time = self.now_s()

    def _check_stamp(self, msg, name):
        if msg.header.frame_id not in ('base_link', ''):
            if not self._warned_frame:
                self.get_logger().error(f'{name} is in {msg.header.frame_id}, expected base_link: ignored')
                self._warned_frame = True
            return None
        t = stamp_s(msg.header.stamp)
        skew = self.now_s() - t
        if skew > self.args.max_stamp_skew:
            self.get_logger().warn(f'{name} is {skew:+.2f} s old when it reaches main (perception or main falling '
                                   'behind: close RViz point-cloud displays)', throttle_duration_sec=2.0)
        return t

    def top_callback(self, msg):
        self._callbacks_run += 1
        t = self._check_stamp(msg, '/rocket_top')
        if t is None:
            return
        g = self.core.add_top(t, [msg.point.x, msg.point.y, msg.point.z])
        out = PointStamped()
        out.header = msg.header
        out.point.x, out.point.y, out.point.z = (float(v) for v in g)
        self.grasp_pub.publish(out)

    def axis_callback(self, msg):
        self._callbacks_run += 1
        self.core.add_axis(stamp_s(msg.header.stamp), [msg.vector.x, msg.vector.y, msg.vector.z])

    def tripod_callback(self, msg):
        self._callbacks_run += 1
        t = self._check_stamp(msg, '/tripod/rocket_pose_base')
        if t is None:
            return
        if not self._tripod_seen:
            self._tripod_seen = True
            self.get_logger().info(f'Tripod points arriving (tripod_mode {self.args.tripod_mode}: x, y only)')
        self.core.add_tripod(t, [msg.point.x, msg.point.y])

    def scaling_callback(self, msg):
        self._callbacks_run += 1
        v = float(msg.data)
        v = v / 100.0 if v > 1.5 else v                                                # percent or fraction
        if v < 0.01 and self._scaling_prev >= 0.01:
            self.report_stop('robot speed scaling went to 0 (protective / safeguard stop or paused program)')
        if v < 0.01:
            self._q_sent = np.zeros(6)          # the robot is not moving: ramp up from rest when it resumes
        self._scaling_prev = v
        self.core.set_speed_scaling(self.now_s(), v)

    def safety_callback(self, msg):
        self._callbacks_run += 1
        mode = int(msg.mode)
        if mode != self._safety_prev:
            name = SAFETY_MODES.get(mode, str(mode))
            (self.get_logger().info if mode == 1 else self.get_logger().error)(f'Robot safety mode: {name}')
            if mode != 1:
                self.report_stop(f'safety mode {name}')
        self._safety_prev = mode

    def note_command(self, t, qdot, v, w, arm):
        """Last 1 s of what we sent and what the arm did (for report_stop)."""
        self._hist.append((t, np.asarray(qdot, dtype=float).copy(), float(np.linalg.norm(v)),
                           float(np.linalg.norm(w)), np.asarray(arm['qdot'], dtype=float).copy()))
        while self._hist and t - self._hist[0][0] > 1.0:
            self._hist.pop(0)

    def report_stop(self, why):
        """When the robot stops itself: the largest speeds we commanded in the second before, so they can be
        compared with the limits on the teach pendant (Installation > Safety > Robot limits / Joints)."""
        if not self._hist:
            self.get_logger().error(f'ROBOT STOPPED ({why}); nothing commanded in the last second')
            return
        qc = np.array([h[1] for h in self._hist])
        qm = np.array([h[4] for h in self._hist])
        j = int(np.argmax(np.max(np.abs(qc), axis=0)))
        step = np.abs(np.diff(qc, axis=0)).max(axis=0) if len(qc) > 1 else np.zeros(6)   # rad/s per command
        ts = np.array([h[0] for h in self._hist])
        acc = ((np.abs(np.diff(qc, axis=0)) / np.maximum(np.diff(ts), 1e-3)[:, None]).max(axis=0)
               if len(qc) > 1 else np.zeros(6))
        self.get_logger().error(
            f'ROBOT STOPPED ({why}). Last 1 s: tcp speed command up to {max(h[2] for h in self._hist):.2f} m/s, '
            f'turn {np.degrees(max(h[3] for h in self._hist)):.0f} deg/s; joint speed command up to '
            f'{np.degrees(np.max(np.abs(qc))):.0f} deg/s ({JOINT_NAMES[j]}), measured up to '
            f'{np.degrees(np.max(np.abs(qm))):.0f} deg/s; per joint cmd deg/s: '
            + ' '.join(f'{np.degrees(x):.0f}' for x in np.max(np.abs(qc), axis=0))
            + '; largest change per command rad/s (0.048 ran fine, 0.064 faulted): '
            + ' '.join(f'{x:.3f}' for x in step)
            + '; largest acceleration rad/s^2: ' + ' '.join(f'{x:.1f}' for x in acc)
            + '. Compare with the pendant limits and read its log tab for the exact reason')

    # ------------------------------------------------------------------ lab 7 helpers
    def find_g(self, source_frame):
        tf = self.tf_buffer.lookup_transform('base_link', source_frame, rclpy.time.Time())
        r, p = tf.transform.rotation, tf.transform.translation
        G = np.eye(4)
        G[:3, :3] = quat_to_rot(r.x, r.y, r.z, r.w)
        G[:3, 3] = [p.x, p.y, p.z]
        return G, tf

    def get_joint_state(self):
        d = {n: (self.current_joint_state.position[i], self.current_joint_state.velocity[i])
             for i, n in enumerate(self.current_joint_state.name)}
        names = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint',
                 'wrist_3_joint']
        return np.array([d[n][0] for n in names]), np.array([d[n][1] for n in names])

    def send_velocity(self, qdot):
        qdot = np.asarray(qdot, dtype=float)
        if not np.all(np.isfinite(qdot)):
            self.get_logger().error('Non-finite joint velocity command, sending zero', throttle_duration_sec=1.0)
            self.send_zero()
            return
        qdot = cap_joint_speeds(qdot, self.joint_speed_cap())
        now = time.monotonic()
        dt = now - self._t_sent
        self._t_sent = now
        self._q_sent = ramp_step(self._q_sent, qdot, self.joint_acc_cap(), dt)
        if self.args.print_velocities:
            print(self._q_sent)
        self._velocity_pub.publish(Float64MultiArray(data=self._q_sent.tolist()))

    def joint_speed_cap(self):
        return min(float(self.args.max_joint_speed) * self._gains[0], 3.0)

    def joint_acc_cap(self):
        base = JOINT_ACC_PER_A * float(self.args.a_max)
        return base if self._gains[1] <= 1.0 else max(base, min(base * self._gains[1], JOINT_ACC_BOOST_MAX))

    def send_zero(self):
        """Zero joint speeds, reached at the joint acceleration cap (call every tick; ramp_to_zero blocks until stopped)."""
        self.send_velocity(np.zeros(6))

    def ramp_to_zero(self, timeout=1.0):
        t_end = time.monotonic() + timeout
        while np.max(np.abs(self._q_sent)) > 1e-4 and time.monotonic() < t_end:
            self.send_zero()
            time.sleep(0.008)
        self._q_sent = np.zeros(6)
        self._velocity_pub.publish(Float64MultiArray(data=[0.0] * 6))

    def spin_pending(self, max_callbacks=50):
        for _ in range(max_callbacks):
            before = self._callbacks_run
            rclpy.spin_once(self, timeout_sec=0.0)
            if self._callbacks_run == before:
                break

    def wait_for_state(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.current_joint_state is None:
                continue
            try:
                self.find_g('wrist_3_link')
                return
            except Exception:
                pass

    def arm_state(self, t):
        """dict(p, R, v, q, qdot) of grasp_tcp if the joint states and the wrist TF are fresh, else None."""
        if self.current_joint_state is None or t - self.joint_state_time > JOINT_STATE_TIMEOUT:
            return None
        try:
            g_w3, tf = self.find_g('wrist_3_link')
            if t - stamp_s(tf.header.stamp) > TF_TIMEOUT:
                return None
            q, qdot = self.get_joint_state()
        except Exception:
            return None
        g = g_w3 @ G_TCP
        return dict(p=g[:3, 3].copy(), R=g[:3, :3].copy(), v=tcp_point_velocity(q, qdot, g[:3, 3], UR7E_TWISTS),
                    q=q, qdot=qdot)

    # ------------------------------------------------------------------ gripper, slider, colour, keys
    def check_gripper_service(self):
        if not self.args.dry_run and not self.gripper_cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().error('Gripper service /toggle_gripper not available: every close will fail '
                                    '(-> INSPECT)')

    def toggle_gripper(self, kind):
        if self.args.dry_run:
            self.get_logger().info(f'[dry_run] would call /toggle_gripper ({kind})')
            self.core.gripper.on_result(True)
            return
        if not self.gripper_cli.service_is_ready():
            self.get_logger().error('Gripper service not available')
            self.core.gripper.on_result(False)
            return
        self.gripper_cli.call_async(Trigger.Request()).add_done_callback(self._on_toggle_done)

    def _on_toggle_done(self, future):
        res = None
        try:
            res = future.result()
            ok = res is not None and res.success
        except Exception as e:
            self.get_logger().error(f'/toggle_gripper failed: {e}')
            ok = False
        self.core.gripper.on_result(ok)
        if not ok:
            self.get_logger().warn(f'Gripper toggle FAILED, jaws now {self.core.gripper.state}')
        # remember the jaw state for the next --pose (the gripper's own answer wins over our toggle count)
        g = self.core.gripper.state
        model = 'closed' if g in ('closing', 'closed') else ('open' if g in ('opening', 'open') else None)
        write_jaw_record(jaw_word(getattr(res, 'message', '')) or model)

    def _toggle_sync(self, timeout=5.0):
        """One /toggle_gripper call, waited for (before the control loop only). Returns (ok, message)."""
        if not self.gripper_cli.wait_for_service(timeout_sec=timeout):
            return False, '/toggle_gripper not available'
        fut = self.gripper_cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        res = fut.result() if fut.done() else None
        return (res is not None and res.success), (res.message if res is not None else 'no answer')

    def open_gripper_for_pose(self):
        """--pose: make sure the jaws are OPEN without blindly toggling them (Majed, Dec 9).
        1. an explicit open service (a 'grip' + 'open' Trigger, else the lab's /reset_gripper) -> call it;
        2. else the last state main recorded (~/.rocket_gripper_state, written on every toggle, using the
           gripper's own answer text when it says opened/closed): toggle ONLY if it says closed;
        3. unknown -> do nothing and say how to open by hand."""
        log = self.get_logger()
        if self.args.dry_run:
            log.info('[dry_run] --pose: not touching the gripper')
            return
        name = find_open_service(self.get_service_names_and_types())
        if name is not None:
            cli = self.create_client(Trigger, name)
            ok = False
            if cli.wait_for_service(timeout_sec=3.0):
                fut = cli.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(self, fut, timeout_sec=8.0)
                ok = fut.done() and fut.result() is not None and fut.result().success
            log.info(f'--pose: gripper opened with {name}' if ok else
                     f'--pose: {name} failed or timed out: falling back to the recorded jaw state')
            if ok:
                write_jaw_record('open')
                self.core.gripper.state = 'open'
                return
        state, when = read_jaw_record()
        age = f', recorded {(time.time() - when) / 60:.0f} min ago' if when else ''
        if state == 'open':
            log.info(f'--pose: jaws already open (last state main sent{age}): not toggling')
            self.core.gripper.state = 'open'
            return
        if state is None:
            ans = ''
            if sys.stdin is not None and sys.stdin.isatty():
                ans = input(f'--pose: jaw state unknown (no {GRIPPER_STATE_FILE} yet). '
                            'Are the jaws CLOSED? y = open them, Enter = leave them: ').strip().lower()
            if ans not in ('y', 'yes'):
                log.warn('--pose: jaw state unknown: NOT toggling. If they are closed: '
                         'ros2 service call /toggle_gripper std_srvs/srv/Trigger')
                return
        log.info(f'--pose: jaws closed ({"you said so" if state is None else "last state main sent" + age}): '
                 'opening (one toggle)')
        ok, msg = self._toggle_sync()
        if ok and jaw_word(msg) == 'closed':       # the record was wrong: they were open and just closed
            log.warn(f'--pose: gripper says {msg!r}: they were open, toggling back')
            ok, msg = self._toggle_sync()
        if ok:
            write_jaw_record(jaw_word(msg) or 'open')
            self.core.gripper.state = 'open'
            log.info(f'--pose: gripper open ({msg})' if msg else '--pose: gripper open')
        else:
            log.error(f'--pose: could not open the gripper ({msg})')

    def set_speed_slider(self, fraction):
        """Set the pendant speed slider ONCE at startup to a fixed value (never adjusted while running, and the
        commands are never divided by the reported scaling: the robot's own safety slow-downs show up there)."""
        cmd = ['ros2', 'service', 'call', '/io_and_status_controller/set_speed_slider',
               'ur_msgs/srv/SetSpeedSliderFraction', f'{{speed_slider_fraction: {fraction}}}']
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            ok = r.returncode == 0 and 'success=True' in r.stdout
        except Exception:
            ok = False
        self.get_logger().info(f'Speed slider set to {fraction:.0%}' if ok else
                               f'Could not set the speed slider to {fraction:.0%}: set it on the teach pendant')

    def push_color_profile(self, color):
        dirs = [os.path.expanduser('~/rocket_profiles')]
        try:
            from ament_index_python.packages import get_package_share_directory
            dirs.append(os.path.join(get_package_share_directory('rocket_catcher'), 'config', 'rockets'))
        except Exception:
            pass
        path = next((os.path.join(d, f'{color}.yaml') for d in dirs if os.path.isfile(os.path.join(d, f'{color}.yaml'))), None)
        if path is None:
            self.get_logger().error(f'No rocket profile {color}.yaml in {dirs}')
            return
        for line in pcore.param_set_commands(pcore.load_rocket_params(path), node='/process_pointcloud'):
            try:
                subprocess.run(line.split(), capture_output=True, text=True, timeout=10)
            except Exception as e:
                self.get_logger().warn(f'{line}: {e}')
        self.get_logger().info(f'Pushed rocket profile {path} to /process_pointcloud')

    def poll_keyboard(self):
        try:
            if sys.stdin is not None and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.0)[0]:
                line = sys.stdin.readline().strip()
                if line.lower() in ('d', 'dock'):
                    self.request_dock()
                elif line:
                    self.core.command(line)
        except Exception:
            pass

    # ------------------------------------------------------------------ docking (dock.py)
    def force_callback(self, msg):
        f = msg.wrench.force
        self._force, self._force_t = np.array([f.x, f.y, f.z]), self.now_s()

    def request_dock(self):
        """'d' + Enter: confirmed catch, put the rocket down at the saved 'dock' pose. Only while it HOLDS the
        rocket (after the back-off check said held, or 'h'), so a retry never docks."""
        state = self.core.fsm.state
        if self.dock is not None:
            self.get_logger().info('d: already docking')
            return
        if state not in ('HOLD', 'BRAKE') or not self.core.gripper.is_closed():
            self.get_logger().warn(f'd ignored: not holding the rocket (state {state}, jaws {self.core.gripper.state})'
                                   '; if it really holds it, press h first')
            return
        poses = saved_poses.load_poses(saved_poses.DEFAULT_FILE)
        if 'dock' not in poses:
            self.get_logger().error(f"d: no 'dock' pose in {saved_poses.DEFAULT_FILE} "
                                    '(ros2 run rocket_catcher pose save dock)')
            return
        q_touch = saved_poses.entry_joints(poses['dock_touch']) if 'dock_touch' in poses else None
        self.dock = Docker(saved_poses.entry_joints(poses['dock']), self._q_start0, q_touch)
        self.get_logger().info('DOCKING: to the dock pose, down until it touches, open, up, back to the start'
                               + (' (dock_touch pose found)' if q_touch is not None else ''))

    def dock_step(self, t, arm):
        """One tick of docking instead of the catcher. Returns False when docking is finished."""
        force = self._force if (self._force is not None and t - self._force_t < 0.2) else None
        mode, cmd, events = self.dock.tick(t, arm, force)
        for text in self.dock.logs:
            self.get_logger().info(text)
        self.dock.logs = []
        if 'open' in events:
            if self.core.gripper.request('open', t):
                self.get_logger().info('Gripper: open (toggle)')
                self.toggle_gripper('open')
        if 'done' in events:
            self.get_logger().info('DOCKED. Run main again to catch again.')
            return False
        if mode == 'stop':
            self.send_zero()
            return True
        if mode == 'joint':
            qdot = np.asarray(cmd, dtype=float)
            s_min = 1.0
        else:
            v, w = cmd
            J = jfs.spatial_jacobian(UR7E_TWISTS, arm['q'])
            qdot, s_min = dls_joint_velocities(np.asarray(J, dtype=float), spatial_twist(arm['p'], v, w))
        why = joint_guard(arm['q'], cap_joint_speeds(qdot, self.joint_speed_cap()), s_min)
        if why:
            self.send_zero()
            self.get_logger().error(f'DOCKING STOPPED: {why}')
            return False
        if self.args.dry_run:
            self.send_zero()
        else:
            self.send_velocity(qdot)
        return True

    # ------------------------------------------------------------------ publishing
    def _pose_msg(self, p, R):
        msg = PoseStamped()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in p)
        q = rot_to_quat(R)
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            float(v) for v in q)
        return msg

    # ------------------------------------------------------------------ main loop
    def go_to_saved_pose(self, name):
        """--pose: move to a pose saved with `pose save` (poses.py) before tracking starts. Same slow, smooth
        joint-space move as `pose go`; Enter to go, Ctrl-C to quit. Not done in --dry_run."""
        poses = saved_poses.load_poses(saved_poses.DEFAULT_FILE)
        if name not in poses:
            self.get_logger().warn(f"--pose: no saved pose {name!r} in {saved_poses.DEFAULT_FILE} (have: "
                                   f"{', '.join(poses) or 'none'}); starting from where the arm is")
            return
        q_now = list(self.get_joint_state()[0])
        q_goal = saved_poses.entry_joints(poses[name])
        if max(abs(a - b) for a, b in zip(q_goal, q_now)) < np.radians(0.5):
            self.get_logger().info(f'--pose: already at {name!r}')
            return
        T = saved_poses.move_time(q_now, q_goal, 0.35)
        print(f'Move to saved pose {name!r} in {T:.1f} s (straight line in joint space, NOT collision-checked):\n  '
              + saved_poses.describe(q_now, q_goal))
        if self.args.dry_run:
            self.get_logger().info('[dry_run] not moving to the saved pose')
            return
        if not sys.stdin.isatty():
            self.get_logger().warn('--pose: no terminal to confirm the move; not moving')
            return
        input('Press Enter to move there (Ctrl-C to quit) ')
        saved_poses.activate_trajectory_controller()
        saved_poses.go(self, q_goal, T)
        self.get_logger().info(f'--pose: at {name!r}')

    def run(self):
        if self.args.pose:
            self.open_gripper_for_pose()
            self.go_to_saved_pose(self.args.pose)
        if not self.args.dry_run:
            switch_controllers('pid')
        else:
            self.get_logger().info('[dry_run] not switching controllers; publishing zero velocity only')
        arm = None
        while arm is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            arm = self.arm_state(self.now_s())
        self.core.set_search_pose(arm['p'], arm['R'])
        self._q_start0 = np.asarray(arm['q'], dtype=float).copy()
        self.get_logger().info(f'Start (search) pose of grasp_tcp: {np.round(arm["p"], 3).tolist()}')
        _, s_min0 = dls_joint_velocities(np.asarray(jfs.spatial_jacobian(UR7E_TWISTS, arm['q']), dtype=float),
                                         np.zeros(6))
        self.get_logger().info('Start joints (deg): ' + ' '.join(f'{np.degrees(x):.0f}' for x in arm['q'])
                               + f' | {joint_text(arm["q"], s_min0)}')
        if s_min0 < 0.06:
            self.get_logger().warn(f'Start pose is close to a singularity (s_min {s_min0:.2f}, want > 0.06): '
                                   'small moves need big joint moves. Free-drive the wrist into a more bent pose')
        self.get_logger().info('/catcher/debug fields: ' + ' '.join(DEBUG_FIELDS))
        t_prev = self.now_s()
        last_log = last_pub = 0.0
        self._joint_note = ''
        state_prev = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.005)
            self.spin_pending()
            t = self.now_s()
            dt = t - t_prev
            if dt < 0.01:
                continue
            t_prev = t
            self.poll_keyboard()
            arm = self.arm_state(t)
            if self.dock is not None:
                if arm is None:
                    self.send_zero()
                    continue
                if not self.dock_step(t, arm):
                    break
                if t - last_log > 1.0:
                    last_log = t
                    self.get_logger().info(f'DOCK {self.dock.phase} | z {arm["p"][2]:.3f} | '
                                           + ('force ok' if self._force is not None else 'no force data'))
                continue
            out = self.core.tick(t, dt, arm)
            for level, text in out.logs:
                # two call sites: rclpy refuses a different severity from the same line ("Logger severity
                # cannot be changed between calls", lab Dec 8 after the first INSPECT)
                if level == 'warn':
                    self.get_logger().warn(text)
                else:
                    self.get_logger().info(text)
            for kind in out.gripper:
                self.get_logger().info(f'Gripper: {kind} (toggle)')
                self.toggle_gripper(kind)
            if self.core.fsm.state != state_prev:
                state_prev = self.core.fsm.state
                self.state_pub.publish(String(data=state_prev))
            if self.core.fsm.state == STOP:
                self.get_logger().info('STOP requested')
                break
            if arm is None:
                self.send_zero()
                self.get_logger().warn('Stale joint states / wrist TF: zero velocity', throttle_duration_sec=1.0)
                continue
            self._gains = (out.speed_gain, out.accel_gain) if out.active else (1.0, 1.0)
            if not out.active:
                self.send_zero()
            else:
                V = spatial_twist(arm['p'], out.v, out.w)
                J = jfs.spatial_jacobian(UR7E_TWISTS, arm['q'])
                qdot, s_min = dls_joint_velocities(np.asarray(J, dtype=float), V)
                self._joint_note = joint_text(arm['q'], s_min)
                why = joint_guard(arm['q'], cap_joint_speeds(qdot, self.joint_speed_cap()), s_min)
                if why:
                    self.send_zero()
                    self.get_logger().error(f'STOPPING: {why}. Free-drive the arm back to a normal pose (gripper '
                                            'level, pointing at the rocket, camera on top) and start main again')
                    break
                qdot = qdot * singular_scale(s_min)
                if self.args.dry_run:
                    self.send_zero()
                else:
                    self.send_velocity(qdot)
                self.note_command(t, self._q_sent, out.v, out.w, arm)
            self.debug_pub.publish(Float64MultiArray(data=[float(x) for x in out.debug]))
            if t - last_pub > 0.05:
                last_pub = t
                self.tcp_pub.publish(self._pose_msg(arm['p'], arm['R']))
                if out.p_ref is not None:
                    self.goal_pub.publish(self._pose_msg(out.p_ref, out.R_ref))
            if t - last_log > 1.0:
                last_log = t
                self.get_logger().info(('[dry_run] ' if self.args.dry_run else '') + self.core.status(t, arm)
                                       + f' | {self._joint_note}')
        self.ramp_to_zero()
        self.get_logger().info(self.core.fsm.stats_text())


def switch_controllers(controller_type):
    """lab 7: 'pid' activates forward_velocity_controller, 'default' the scaled trajectory controller."""
    if controller_type == 'default':
        cmd = ['ros2', 'control', 'switch_controllers', '--deactivate', 'forward_velocity_controller',
               '--activate', 'scaled_joint_trajectory_controller']
    else:
        cmd = ['ros2', 'control', 'switch_controllers', '--deactivate', 'scaled_joint_trajectory_controller',
               '--activate', 'forward_velocity_controller']
    logger.info(f"Switching controllers for '{controller_type}' mode...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            logger.info('Switching controllers successful')
        else:
            logger.warning(f'Controller switch warning: {result.stderr}')
    except Exception as e:
        logger.error(f'Controller switch failed: {e}')


def make_parser():
    p = argparse.ArgumentParser(description='Rocket catcher v5. Defaults come from config/catcher.yaml; '
                                'options typed here override it.')
    p.add_argument('--config', type=str, default=None, help="yaml of option defaults ('none' = code defaults)")
    p.add_argument('--dry_run', action='store_true', help='compute and log everything, send zero velocity, no gripper')
    p.add_argument('--print_velocities', action='store_true')
    p.add_argument('--color', type=str, default=None, help='push ~/rocket_profiles/<color>.yaml at startup')
    p.add_argument('--pose', type=str, nargs='?', const='start', default=None,
                   help='first open the jaws (never a blind toggle: see open_gripper_for_pose), then move to '
                        'this pose saved with `ros2 run rocket_catcher pose save <name>` '
                        '(--pose alone = start); the move is skipped with a warning if it is not saved')
    # where to grab
    p.add_argument('--grasp_percentile', type=float, default=25.0, help='% of the rocket length from the bottom')
    p.add_argument('--rocket_length', type=float, default=0.165)
    p.add_argument('--approach_axis', type=str, default='z')
    p.add_argument('--closing_axis', type=str, default='-x')
    # approach
    p.add_argument('--standoff', type=float, default=0.20, help='m, hover distance')
    p.add_argument('--blind_distance', type=float, default=0.07, help='m, standoff where wrist depth drops out')
    p.add_argument('--lead', type=float, default=0.15, help='s, reference uses the estimate this far ahead')
    p.add_argument('--t_min', type=float, default=1.2, help='s, shortest move-in')
    p.add_argument('--t_max', type=float, default=2.0, help='s, longest move-in worth trying')
    p.add_argument('--back_time', type=float, default=0.6)
    p.add_argument('--swing_amplitude', type=float, default=0.10, help='m, MEASURE')
    p.add_argument('--line_length', type=float, default=0.84, help='m')
    # controller
    p.add_argument('--Kp', type=float, default=3.3)
    p.add_argument('--Ki', type=float, default=0.0)
    p.add_argument('--v_max', type=float, default=0.4)
    p.add_argument('--a_max', type=float, default=1.2)
    p.add_argument('--max_joint_speed', type=float, default=1.0)
    p.add_argument('--speed_slider', type=float, default=None)
    p.add_argument('--min_speed_scaling', type=float, default=0.9)
    p.add_argument('--search_speed', type=float, default=0.15)
    p.add_argument('--brake_decel', type=float, default=0.5)
    # gripper and close check
    p.add_argument('--gripper_start', type=str, default='open', choices=['open', 'closed', 'unknown'])
    p.add_argument('--close_time', type=float, default=0.5)
    p.add_argument('--open_time', type=float, default=0.5)
    p.add_argument('--contact_time', type=float, default=0.30)
    p.add_argument('--follow_time', type=float, default=0.25)
    p.add_argument('--jaw_open_width', type=float, default=0.085)
    p.add_argument('--finger_width', type=float, default=0.022)
    p.add_argument('--min_overlap', type=float, default=0.010)
    p.add_argument('--depth_in', type=float, default=1.0)
    p.add_argument('--depth_out', type=float, default=0.019)
    p.add_argument('--calib_error', type=float, default=0.010)
    p.add_argument('--tilt_max', type=float, default=20.0)
    p.add_argument('--close_wait', type=float, default=0.25)
    p.add_argument('--p_min', type=float, default=0.3, help='close when the predicted capture probability >= this')
    # tracker / timing
    p.add_argument('--tau', type=float, default=0.35)
    p.add_argument('--motion_model', type=str, default='pendulum', choices=['pendulum', 'cv'])
    p.add_argument('--accel_noise', type=float, default=0.1)
    p.add_argument('--pivot_speed', type=float, default=0.03)
    p.add_argument('--sigma_wrist', type=float, default=0.015)
    p.add_argument('--sigma_tripod', type=float, default=0.020)
    p.add_argument('--stale_age', type=float, default=0.25)
    p.add_argument('--blind_max', type=float, default=1.0)
    p.add_argument('--lost_timeout', type=float, default=0.3)
    p.add_argument('--lost_hold', type=float, default=3.0)
    p.add_argument('--max_stamp_skew', type=float, default=0.2)
    p.add_argument('--workspace_min', type=float, nargs=3, default=[-0.60, 0.15, 0.00])
    p.add_argument('--workspace_max', type=float, nargs=3, default=[0.60, 0.85, 0.80])
    # tripod
    p.add_argument('--tripod_mode', type=str, default='steer', choices=['off', 'passive', 'steer'])
    p.add_argument('--tripod_offset_max', type=float, default=0.04)
    return p


def main(args=None):
    parser = make_parser()
    argv = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    config_path = apply_config(parser, argv)
    a = parser.parse_args(argv)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = RocketCatcherV5(a)
    node.get_logger().info(f'Option defaults from {config_path or "main.py only"}; in use: ' +
                           ' '.join(f'{k}={v}' for k, v in sorted(vars(a).items())))
    try:
        if a.color:
            node.push_color_profile(a.color)
        node.get_logger().info('Waiting for /joint_states and the wrist TF...')
        node.wait_for_state()
        if a.speed_slider is not None and not a.dry_run:
            node.set_speed_slider(a.speed_slider)
        node.check_gripper_service()
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info('Interrupted by user')
    finally:
        try:
            node.ramp_to_zero()
        except Exception as e:
            logger.error(f'Failed to send zero velocity: {e}')
        if not a.dry_run:
            switch_controllers('default')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
