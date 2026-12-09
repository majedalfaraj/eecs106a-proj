#!/usr/bin/env python3
"""
Main script to run the rocket catcher.

Adapted from lab7/src/visual_servoing/visual_servoing/main.py (VisualServo, Author: Daniel Municio,
Spring 2026). Kept from lab 7, unchanged unless noted: switch_controllers() (the `ros2 control
switch_controllers` CLI), find_g() (TF lookup in base_link), find_error(), the workspace PID +
feedforward controller and its gains (Kp = 7, Kd = 2 dt, Ki = 1 / dt, alpha = 0.8, nominal_dt = 0.1),
pinv of the lab spatial Jacobian of wrist_3_link (UR7E_TWISTS), send_velocity() with the 1 rad/s cap on
/forward_velocity_controller/commands, send_zero() on stale data, the ~100 Hz control loop of
run_trajectory(), and the finally block (zeros, switch back to the trajectory controller).
Added from lab5/src/planning/planning/main.py: the /toggle_gripper std_srvs/Trigger client,
GRIPPER_LENGTH = 0.14 m, and recording the start pose from the first /joint_states.

What is new: the goal pose comes from the pure-Python modules (estimator.py, grasp_reference.py,
readiness.py, fsm.py) instead of an AR tag, plus a state machine
SEARCH -> TRACK -> APPROACH -> CLAMP -> VERIFY -> BRAKE -> HOLD (-> RETREAT on a miss / yank / release).

Controlled frame: lab 7 controls wrist_3_link. The references are made for grasp_tcp
(= wrist_3_link moved GRIPPER_LENGTH along its z axis) and turned into a wrist_3_link goal with
g_w3_goal = g_tcp_goal G_TCP^-1. This is exact: the spatial error twist log(g_d g^-1) and the spatial
feedforward twist are the same for any frame rigidly attached to the wrist, so the lab controller runs
unchanged on wrist_3_link.

Run:  ros2 run rocket_catcher main [--dry_run] [--color orange] [...]   (see --help)
Keys (type + Enter in this terminal): x = stop, r = release (in HOLD), g = go (after too many misses).
Topics: std_msgs/Empty on /catcher/stop, std_msgs/String on /catcher/command ('stop', 'release', 'go').
"""

import math
import json
import rclpy
from rclpy.node import Node
import numpy as np
from tf2_ros import TransformListener, Buffer, TransformException
from controller_manager_msgs.srv import ListControllers
from std_msgs.msg import Float64MultiArray, String, Empty
from geometry_msgs.msg import PoseStamped, PointStamped, Vector3Stamped
from sensor_msgs.msg import JointState, PointCloud2
from std_srvs.srv import Trigger
import rocket_catcher.jacobian_func_skeleton as jfs
import rocket_catcher.kin_func_skeleton as kfs
from rclpy.signals import SignalHandlerOptions
import argparse
import copy
import os
import sys
import select
import time
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from .kinematics import UR7E_TWISTS, rot_to_quat, point_velocity, rotation_error_angle
from .estimator import RocketEstimator, EstimatorParams, slowest_ahead, swing_timing_ok
from .grasp_reference import GraspReference, FOLLOW_MODES, SEARCH_MODES, in_workspace
from .catcher_config import apply_config
from .readiness import ReadinessMonitor, tcp_point_velocity, jaw_alignment
from .fsm import (CatcherFSM, FsmInputs, FsmParams, GripperModel, GraspCheck, SlipWatch, make_jaw_region,
                  parse_command, STOP, TRACK, APPROACH, CLAMP, VERIFY, BRAKE, HOLD, CMD_STOP)
from . import perception_core as pcore
from .tripod import TripodFallback, FallbackParams

# How far below wrist_3_link the fingertips are (lab5/src/planning/planning/main.py). Measure this on your gripper!
GRIPPER_LENGTH = 0.14
G_TCP = np.eye(4)
G_TCP[2, 3] = GRIPPER_LENGTH          # wrist_3_link -> grasp_tcp (same as static_tf_transform.py)
G_TCP_INV = np.linalg.inv(G_TCP)
CAMERA_XY = (-0.025, 0.13)            # camera position in wrist_3_link x, y (static_tf_transform.py, lab 7 G1)

# Freshness limits for the arm's own data (ASSUMPTION: starting values; UR joint states come at ~500 Hz)
JOINT_STATE_TIMEOUT = 0.1    # s
TF_TIMEOUT = 0.2             # s
# RETREAT is done when the tcp is this close to the start pose (ASSUMPTION: starting values)
HOME_POSITION_TOL = 0.02     # m
HOME_ANGLE_TOL = 0.1         # rad
BRAKE_DONE_SPEED = 0.005     # m/s, v3 brake_done_speed


class RocketCatcher(Node):
    def __init__(self, args):
        super().__init__('rocket_catcher')

        self.args = args
        self.switch_attempted = False
        self.grasp_configured = all(math.isfinite(x) and x > 0 for x in (
            args.jaw_half_clearance, args.jaw_depth_limit, args.jaw_axial_limit,
            args.jaw_target_speed_bound, args.jaw_calibration_error))
        if not self.grasp_configured:
            self.get_logger().warn('Tracking only: configure the measured jaw envelope to enable approach')

        self.tf_buffer = Buffer()
        # /tf (~500 Hz) gets its own node and thread. On this node it shared the one-callback-per-step
        # spin_once of the control loop with every other topic and pushed the rocket detections 0.5-1 s behind.
        # node=None matters: with node=self, spin_thread adds THIS node to a second executor, both executors
        # take from the same subscriptions at once and rclpy crashes in take_message
        # ("Unable to convert call argument to Python object", lab 2026-12-04).
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)

        self.twists = UR7E_TWISTS
        self.current_joint_state = None
        self.joint_state_time = None
        self.start_joints = None  # where you free drove the robot to, recorded on startup (lab 5)

        self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 1)
        self._velocity_pub = self.create_publisher(Float64MultiArray, '/forward_velocity_controller/commands', 10)

        # lab 5: the gripper is driven by one service that toggles it
        self.gripper_cli = self.create_client(Trigger, '/toggle_gripper')

        rocket_topic = '/rocket_pose' if args.track_point == 'centroid' else '/rocket_top'
        self.create_subscription(PointStamped, rocket_topic, self.rocket_callback, 10)
        self.create_subscription(Vector3Stamped, '/rocket_axis', self.axis_callback, 10)
        # every processed frame, empty on a miss: the denominator of the detection rate
        self.create_subscription(PointCloud2, '/rocket_points', self.frame_callback, 10)
        # tripod camera (bringup tripod:=true): its rocket point in base_link from calibrate_tripod, used only
        # in APPROACH / CLAMP: fills in when the wrist camera lost the rocket, and with tripod_mode handover it
        # steers the last tripod_handover m of the approach and the close (tripod.TripodFallback)
        self.tripod = TripodFallback(FallbackParams(after=args.tripod_after, offset_max=args.tripod_offset_max,
                                                    mode=args.tripod_mode if args.tripod else 'off',
                                                    handover=args.tripod_handover, fresh=args.tripod_fresh,
                                                    max_step=args.tripod_max_step))
        if args.tripod:
            self.create_subscription(PointStamped, '/tripod/rocket_pose_base', self.tripod_callback, 10)
        self._tripod_seen = False
        self.create_subscription(Empty, '/catcher/stop', lambda _: self.commands.append(CMD_STOP), 10)
        self.create_subscription(String, '/catcher/command', lambda m: self.commands.append(m.data), 10)
        self.measurement_pub = self.create_publisher(String, '/catcher/measurement', 10)
        self.state_pub = self.create_publisher(String, '/catcher/state', 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/catcher/goal', 10)
        self.tcp_pub = self.create_publisher(PoseStamped, '/catcher/tcp', 10)    # actual grasp_tcp (analyze_run)

        self.nominal_dt = 0.1 #we spin the node every 0.1 sec

        # lab 7 gains (TODO tune these as needed); CLI can override
        self.Kp = args.Kp
        self.Kd = args.Kd if args.Kd is not None else 2 * self.nominal_dt
        self.Ki = args.Ki if args.Ki is not None else 1 / self.nominal_dt

        self.alpha = 0.8

        # ---- calculation modules (pure Python, tested in test/)
        grasp_offset = args.grasp_offset
        if grasp_offset is None:
            # ASSUMPTION: grasp 3 cm below the centroid, or 5 cm below the top end (away from the line at the nose)
            grasp_offset = -0.03 if args.track_point == 'centroid' else -0.05
        self.grasp_offset = grasp_offset
        self.estimator = RocketEstimator(EstimatorParams(latency_tau=args.latency, lost_timeout=args.lost_timeout,
                                                         gate_min=args.gate_min,
                                                         max_extrapolation=args.max_extrapolation,
                                                         swing_model=bool(args.swing_model),
                                                         swing_length=args.swing_length))
        self.grasp_ref = GraspReference(
            grasp_offset=grasp_offset, approach_axis=args.approach_axis, closing_axis=args.closing_axis,
            workspace_min=args.workspace_min, workspace_max=args.workspace_max,
            standoff_d0=args.standoff, approach_time=args.approach_time,
            target_tau=args.target_tau, coast_time=args.lost_timeout,
            center_camera=args.center_camera, camera_xy=CAMERA_XY, blind_extrapolation=args.max_extrapolation)
        self.readiness = ReadinessMonitor(blind_standoff=args.blind_standoff, rocket_speed_max=args.rocket_speed_max,
                                          measurement_age_max=args.age_max, detection_rate_min=args.detection_rate_min,
                                          position_error_max=args.position_error_max,
                                          orientation_error_max=math.radians(args.orientation_error_max),
                                          relative_speed_max=args.relative_speed_max,
                                          fit_residual_max=args.fit_residual_max, hold_time=args.hold_time,
                                          approach_position_error_abort=args.approach_abort_error)
        self.fsm = CatcherFSM(FsmParams(blind_standoff=args.blind_standoff, max_retries=args.max_retries,
                                        search_min_detection=args.search_detection_min,
                                        approach_timeout=2.0 * args.approach_time + 2.0,
                                        close_standoff=args.close_standoff, retrack=bool(args.retrack),
                                        swing_timing=bool(args.swing_timing),
                                        max_timing_wait=args.max_timing_wait))
        self.gripper = GripperModel(args.gripper_start, args.close_time, args.open_time)
        self.grasp_check = GraspCheck(unseen_result=args.unseen_result)
        self.slip_watch = SlipWatch()
        self.jaw_region = None
        self.ref = None
        self.measurements = []          # (camera stamp, p) since the last tick, for the grasp / slip checks
        self.commands = []              # operator commands since the last tick
        self.last_axis = None           # (stamp, axis) of the latest /rocket_axis
        self.last_joint_speeds = np.zeros(6)
        self._warned_frame = False
        self._use_arrival = (args.stamp == 'arrival')
        if self._use_arrival and not args.dry_run:
            raise ValueError('Live control requires acquisition timestamps (--stamp camera)')
        self._callbacks_run = 0      # spin_pending: did spin_once handle anything

    # ------------------------------------------------------------------ callbacks
    def joint_state_callback(self, msg):
        """Store current joint state (lab 7) and record the start pose once (lab 5)"""
        self._callbacks_run += 1
        self.current_joint_state = msg
        self.joint_state_time = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self.start_joints is None:
            self.start_joints = copy.deepcopy(msg)
            self.get_logger().info('Recorded the start pose, we will come back here to search and after a miss')

    def frame_callback(self, msg):
        self._callbacks_run += 1
        t = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self._use_arrival:                   # same time base as rocket_callback
            t = self.get_clock().now().nanoseconds * 1e-9
        self.estimator.add_frame(t)

    def axis_callback(self, msg):
        self._callbacks_run += 1
        t = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        self.last_axis = (t, np.array([msg.vector.x, msg.vector.y, msg.vector.z]))

    def rocket_callback(self, msg):
        self._callbacks_run += 1
        if msg.header.frame_id not in ('base_link', ''):
            if not self._warned_frame:
                self.get_logger().error(f'/rocket_pose is in {msg.header.frame_id}, expected base_link: ignored')
                self._warned_frame = True
            return
        t_stamp = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        t_arrival = self.get_clock().now().nanoseconds * 1e-9
        if abs(t_arrival - t_stamp) > self.args.max_stamp_skew:
            # Stale detections must stay stale: re-stamping them with the arrival time would make the arm
            # chase where the rocket was 0.5-1 s ago (lab, 2026-12-03). Only warn.
            self.get_logger().warn(f'/rocket_pose is {t_arrival - t_stamp:+.2f} s old when it reaches main: perception '
                                   'or main is falling behind (close RViz point-cloud displays, check `ros2 topic delay '
                                   '/rocket_pose`)', throttle_duration_sec=2.0)
        if t_stamp <= 0 or t_stamp > t_arrival or t_arrival - t_stamp > self.args.lost_timeout:
            return
        t = t_arrival if self._use_arrival else t_stamp
        p = np.array([msg.point.x, msg.point.y, msg.point.z])
        axis = self.last_axis[1] if (self.last_axis is not None and abs(self.last_axis[0] - t_stamp) < 1e-6) else None
        self.tripod.add_wrist(t, p)

        if not self.tripod.wrist_allowed(t, self.fsm.state):
            return                  # the tripod steers the close end of the approach (tripod_mode handover)
        if self.estimator.add_measurement(t, p, axis):
            self.measurements.append((msg.header.stamp, p))

    def tripod_callback(self, msg):
        """Tripod point (base_link): only fed to the estimator in APPROACH / CLAMP when the wrist lost it."""
        self._callbacks_run += 1
        if not self._tripod_seen:
            self._tripod_seen = True
            self.get_logger().info('Tripod camera calibrated and seen: it backs up the wrist camera on the approach')
        t = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self._use_arrival:
            t = self.get_clock().now().nanoseconds * 1e-9
        pred = self.estimator.predict_ahead(t, -self.estimator.p.latency_tau)   # estimate at the point's stamp
        p = self.tripod.add_tripod(t, [msg.point.x, msg.point.y, msg.point.z], self.fsm.state,
                                   None if pred is None else pred[0])
        if p is not None:
            self.estimator.add_measurement(t, p, None)

    # ------------------------------------------------------------------ lab 7 helpers (unchanged)
    def quaternion_to_rotation_matrix(self, x, y, z, w):
        """Convert quaternion (x, y, z, w) to a 3x3 rotation matrix."""
        norm = np.sqrt(x * x + y * y + z * z + w * w)
        if norm > 0:
            x, y, z, w = x / norm, y / norm, z / norm, w / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    def find_g(self, source_frame, stamp=None):
        """Finds the desired frame in the spatial frame"""
        target_frame = 'base_link'

        transform = self.tf_buffer.lookup_transform(target_frame, source_frame, stamp if stamp is not None else rclpy.time.Time())

        pos = transform.transform.translation
        rot = transform.transform.rotation

        # Convert quaternion to rotation matrix
        rotation_matrix = self.quaternion_to_rotation_matrix(
            rot.x, rot.y, rot.z, rot.w
        )

        G = np.eye(4)
        G[:3,:3]= rotation_matrix
        G[:3,3]= np.array([pos.x,pos.y,pos.z])
        return G

    def find_error(self, gd, g):
        """Converts the configuration error from SE(3) to a 6x1 twist and returns it"""
        error_transform = gd @ kfs.inverse_SE3(g)
        return np.asarray(kfs.se3_to_twist(kfs.SE3_to_se3(error_transform)), dtype=float)

    def send_velocity(self, joint_velocities):
        """Caps the joint speeds at --max_joint_speed (lab 7: 1 rad/s) and publishes the joint speeds to
        /forward_velocity_controller/commands """
        max_speed = min(float(self.args.max_joint_speed), 3.0)    # never above the UR7e joint limits (~3.1 rad/s)
        joint_velocities = np.asarray(joint_velocities, dtype=float)
        if not np.all(np.isfinite(joint_velocities)):
            # NaN / inf would pass the cap below (abs(nan) > 1 is False) and reach the arm: send zeros.
            self.get_logger().error('Non-finite joint velocity command, sending zero instead',
                                    throttle_duration_sec=1.0)
            self.send_zero()
            return
        if any(abs(i) > max_speed for i in joint_velocities):
            joint_velocities = joint_velocities * (max_speed/max(abs(joint_velocities)))

        if self.args.print_velocities:   # lab 7 printed every tick; off by default so the FSM log stays readable
            print(joint_velocities)

        vel_msg = Float64MultiArray()
        vel_msg.data = joint_velocities.tolist()
        self._velocity_pub.publish(vel_msg)

    def send_zero(self):
        """Sets all joint velocities to 0"""
        if self.args.dry_run or not self.switch_attempted:
            return
        vel_msg = Float64MultiArray()
        vel_msg.data = [0.0]*6
        self._velocity_pub.publish(vel_msg)

    def get_joint_state(self):
        """Sorts by name and extracts joint positions and velocities from /joint_states"""
        current_joint_dict = {}
        for i, name in enumerate(self.current_joint_state.name):
            if i < 6:
                current_joint_dict[name] = (self.current_joint_state.position[i],
                                            self.current_joint_state.velocity[i])

        current_position = np.array([
            current_joint_dict['shoulder_pan_joint'][0],
            current_joint_dict['shoulder_lift_joint'][0],
            current_joint_dict['elbow_joint'][0],
            current_joint_dict['wrist_1_joint'][0],
            current_joint_dict['wrist_2_joint'][0],
            current_joint_dict['wrist_3_joint'][0]
        ])
        current_velocity = np.array([
            current_joint_dict['shoulder_pan_joint'][1],
            current_joint_dict['shoulder_lift_joint'][1],
            current_joint_dict['elbow_joint'][1],
            current_joint_dict['wrist_1_joint'][1],
            current_joint_dict['wrist_2_joint'][1],
            current_joint_dict['wrist_3_joint'][1]
        ])

        return current_position, current_velocity

    def get_spatial_jacobian(self):
        """Calculates the spatial jacobian based on the current joint state"""
        current_position, _ = self.get_joint_state()
        return jfs.spatial_jacobian(self.twists, current_position)

    def spin_pending(self, max_callbacks=50):
        """Handle every message that is already waiting. rclpy.spin_once runs ONE callback per call, so lab 7's
        loop (one spin_once per control step) fell behind once /joint_states (500 Hz) and three ~20 Hz rocket
        topics shared it, and handled detections 0.5-1 s late (lab, 2026-12-03)."""
        for _ in range(max_callbacks):
            before = self._callbacks_run
            rclpy.spin_once(self, timeout_sec=0.0)
            if self._callbacks_run == before:
                break

    def wait_for_state(self):
        """Block until joint states and the wrist TF are both available."""
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.current_joint_state is None:
                continue
            try:
                self.find_g('wrist_3_link')
                return
            except Exception:
                pass

    def control_step(self, goal_pose, Vff, eta, nu, dt):
        """Runs the workspace controller and sends the velocities (zeros in --dry_run)"""

        Vs, eta, nu = self.workspace_controller(goal_pose, Vff, eta, nu, dt)
        joint_speeds = np.linalg.pinv(self.get_spatial_jacobian()) @ Vs
        self.last_joint_speeds = joint_speeds
        if self.args.dry_run:
            self.send_zero()
        else:
            self.send_velocity(joint_speeds)
        return eta, nu

    def workspace_controller(self, goal_pose, Vff, eta_prev, nu, dt):
        """Calculates the spatial velocity based on the configuration error and returns the spatial velocity, configuration error, and integral config. error"""

        current_pose = self.find_g('wrist_3_link')

        eta = self.find_error(goal_pose, current_pose)
        derivative = (eta - eta_prev) / dt if dt > 0 else np.zeros(6)
        Vs = Vff + self.Kp * eta + self.Kd * derivative + self.Ki * nu
        # Discount old error to limit integral windup during a persistent offset.
        nu = self.alpha * nu + eta * max(dt, 0.0)

        return Vs, eta, nu

    # ------------------------------------------------------------------ new helpers
    def record_start_pose(self):
        """The search / retreat pose = the grasp_tcp pose where the arm was free-driven to (lab 5 start pose)."""
        g_tcp = self.find_g('wrist_3_link') @ G_TCP
        self.grasp_ref.set_search_pose(g_tcp)
        if self.start_joints is not None:
            self.get_logger().info(f'Start joints: {np.round(self.start_joints.position, 3).tolist()}')
        self.get_logger().info(f'Start (search) pose of grasp_tcp: {np.round(g_tcp[:3, 3], 3).tolist()}')
        if not in_workspace(g_tcp[:3, 3], self.grasp_ref.wmin, self.grasp_ref.wmax, self.grasp_ref.rmin):
            raise RuntimeError('Start/retreat pose outside configured workspace')

    def check_gripper_service(self):
        """lab 5 _toggle_gripper waits 5 s for the service; here only once at startup."""
        if self.args.dry_run:
            return
        if self.grasp_configured and not self.gripper_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('Gripper service unavailable for configured catch')

    def toggle_gripper(self):
        """lab 5 _toggle_gripper, made non-blocking so the control loop keeps running while the jaws move."""
        if self.args.dry_run:
            self.get_logger().info('[dry_run] would call /toggle_gripper')
            self.gripper.on_result(True, self.get_clock().now().nanoseconds * 1e-9)
            return
        if not self.gripper_cli.service_is_ready():
            self.get_logger().error('Gripper service not available')
            self.gripper.on_result(False)
            return
        future = self.gripper_cli.call_async(Trigger.Request())
        future.add_done_callback(self._on_toggle_done)

    def _on_toggle_done(self, future):
        try:
            res = future.result()
            ok = res is not None and res.success
        except Exception as e:
            self.get_logger().error(f'/toggle_gripper failed: {e}')
            ok = False
        self.gripper.on_result(ok, self.get_clock().now().nanoseconds * 1e-9)
        self.get_logger().info('Gripper toggled.' if ok else f'Gripper toggle FAILED, model now {self.gripper.state}')

    def push_color_profile(self, color):
        """--color: push config/rockets/<color>.yaml into the running process_pointcloud with the same
        `ros2 param set` lines the lab 5 hsv_tuner prints (subprocess, like lab 7 switch_controllers)."""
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
        nodes = ['/process_pointcloud'] + (['/tripod_perception'] if self.args.tripod else [])
        for node in nodes:
            for line in pcore.param_set_commands(pcore.load_rocket_params(path), node=node):
                try:
                    result = subprocess.run(line.split(), capture_output=True, text=True, timeout=10)
                    if result.returncode != 0:
                        self.get_logger().warn(f'{line}: {(result.stderr or result.stdout).strip()}')
                        if node == '/tripod_perception':
                            break           # tripod not running (bringup without tripod:=true)
                except Exception as e:
                    self.get_logger().warn(f'{line}: {e}')
        self.get_logger().info(f'Pushed rocket profile {path} to {" and ".join(nodes)}')

    def set_speed_slider(self, fraction):
        """--speed_slider: set the pendant speed slider through the UR driver (same subprocess style as
        push_color_profile). The UR controller scales every motion by the slider, this node's velocity
        commands too, and the controller here cannot see it: at 20% the arm reached about a fifth of the
        commanded speed and trailed the rocket (lab, 2026-12-04). The slider stays where it is set after exit."""
        if not 0.0 < fraction <= 1.0:
            self.get_logger().error(f'--speed_slider {fraction}: must be in (0, 1], slider left as it is')
            return
        cmd = ['ros2', 'service', 'call', '/io_and_status_controller/set_speed_slider',
               'ur_msgs/srv/SetSpeedSliderFraction', f'{{speed_slider_fraction: {fraction}}}']
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            ok = result.returncode == 0 and 'success=True' in result.stdout
            detail = (result.stderr or result.stdout).strip()[-200:]
        except Exception as e:
            ok, detail = False, str(e)
        if ok:
            self.get_logger().info(f'Speed slider set to {fraction:.0%}')
        else:
            self.get_logger().warn(f'Could not set the speed slider to {fraction:.0%} ({detail}). '
                                   'Set it on the teach pendant.')

    def poll_keyboard(self):
        """Non-blocking read of a typed command line (x / r / g + Enter)."""
        try:
            if sys.stdin is None or not sys.stdin.isatty():
                return
            if select.select([sys.stdin], [], [], 0.0)[0]:
                line = sys.stdin.readline()
                if line.strip():
                    self.commands.append(line.strip())
        except Exception:
            pass

    def arm_state(self, t):
        """(g_wrist, q, qdot) if the joint states and the wrist TF are fresh, else None (-> send_zero)."""
        if self.current_joint_state is None or not 0 <= t - self.joint_state_time <= JOINT_STATE_TIMEOUT:
            return None
        try:
            tf = self.tf_buffer.lookup_transform('base_link', 'wrist_3_link', rclpy.time.Time())
            age = t - rclpy.time.Time.from_msg(tf.header.stamp).nanoseconds * 1e-9
            if not 0 <= age <= TF_TIMEOUT:
                return None
            g_w3 = self.find_g('wrist_3_link')
            q, qdot = self.get_joint_state()
            if not all(np.isfinite(a).all() for a in (q, qdot, g_w3)):
                return None
        except Exception:
            return None
        return g_w3, q, qdot

    def publish_state(self):
        self.state_pub.publish(String(data=self.fsm.state))

    def _model_text(self):
        sw = self.estimator.swing_fit()
        if sw is None:
            return 'poly'
        return f'swing L={self.estimator.p.gravity / sw.omega ** 2:.2f}m res={sw.residual * 100:.1f}cm'

    def publish_tcp(self, g_tcp):
        """/catcher/tcp: where grasp_tcp actually is (for `analyze_run`, next to /catcher/goal)."""
        msg = PoseStamped()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in g_tcp[:3, 3])
        q = rot_to_quat(g_tcp[:3, :3])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            float(v) for v in q)
        self.tcp_pub.publish(msg)

    def publish_goal(self, g_tcp_goal):
        msg = PoseStamped()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in g_tcp_goal[:3, 3])
        q = rot_to_quat(g_tcp_goal[:3, :3])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            float(v) for v in q)
        self.goal_pub.publish(msg)

    # ------------------------------------------------------------------ main loop
    def run_catcher(self):
        """Lab 7 run_trajectory loop (~100 Hz cap) with the FSM choosing the goal every tick."""
        if not self.args.dry_run:
            self.switch_attempted = True
            switch_controllers('pid')
            client = self.create_client(ListControllers, '/controller_manager/list_controllers')
            if not client.wait_for_service(timeout_sec=2):
                raise RuntimeError('Cannot confirm active controller')
            future = client.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(self, future, timeout_sec=2)
            if not future.done() or not any(c.name == 'forward_velocity_controller' and c.state == 'active'
                                            for c in future.result().controller):
                raise RuntimeError('Velocity controller was not confirmed active')
        else:
            self.get_logger().info('[dry_run] passive diagnostics enabled')
        min_dt = 0.01  # cap the controller at ~100 Hz
        eta = None                      # None = re-initialise the PID (avoids derivative kick, lab 7)
        nu = np.zeros(6)
        t_prev = self.get_clock().now()
        last_log = last_pub = 0.0
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=self.nominal_dt)
            self.spin_pending()
            now = self.get_clock().now()
            dt = (now - t_prev).nanoseconds * 1e-9
            if dt < min_dt:
                continue
            t_prev = now
            t = now.nanoseconds * 1e-9
            self.poll_keyboard()

            arm = self.arm_state(t)
            if arm is None:
                self.send_zero()
                self.get_logger().error('Stopped: stale arm feedback; inspect before restarting')
                self.state_pub.publish(String(data=STOP))
                break
            g_w3, q, qdot = arm
            g_tcp = g_w3 @ G_TCP
            pdot_tcp = tcp_point_velocity(q, qdot, g_tcp[:3, 3], self.twists)

            if not in_workspace(g_tcp[:3, 3], self.grasp_ref.wmin, self.grasp_ref.wmax, self.grasp_ref.rmin):
                self.send_zero()
                self.state_pub.publish(String(data=STOP))
                self.get_logger().error('Stopped: measured TCP outside configured workspace')
                break

            # ---- rocket, gripper, grasp / slip checks
            self.estimator.set_mode(self.fsm.state)
            rocket = self.estimator.state(t)
            if self.fsm.state in (APPROACH, CLAMP) and rocket.measurement_age >= self.args.max_extrapolation:
                self.send_zero()
                self.state_pub.publish(String(data=STOP))
                self.get_logger().warn('Stopped: last accepted observation exceeded prediction budget')
                break
            self.gripper.tick(t)
            if self.gripper.state == 'unknown':
                self.send_zero()
                self.state_pub.publish(String(data=STOP))
                self.get_logger().error('Stopped: gripper state unknown; inspect before restarting')
                break
            if self.fsm.state in (VERIFY, BRAKE, HOLD):
                for stamp, p in self.measurements:
                    sample_time = rclpy.time.Time.from_msg(stamp)
                    tm = sample_time.nanoseconds * 1e-9
                    try:
                        g_inv = np.linalg.inv(self.find_g('wrist_3_link', sample_time) @ G_TCP)
                    except TransformException:
                        continue
                    p_tcp = g_inv[:3, :3] @ p + g_inv[:3, 3]
                    self.grasp_check.add(tm, p_tcp)
                    self.slip_watch.add(tm, p_tcp)
            self.measurements = []
            grasp = self.grasp_check.update(t) if self.fsm.state == VERIFY else None
            if grasp is not None:
                self.get_logger().info(f'Grasp check: {grasp.result} {grasp.reason}')
            slipped = self.fsm.state in (BRAKE, HOLD) and self.slip_watch.check(t)
            if slipped:
                self.get_logger().warn(f'Slip: {self.slip_watch.reason}')

            # ---- readiness (against last tick's reference) and the state machine
            r = self.readiness.update(t, self.fsm.state, self.ref, rocket.as_dict(), g_tcp, pdot_tcp)
            ref = self.ref
            brake_done = (ref is not None and ref['active']
                          and np.linalg.norm(point_velocity(ref['twist'], ref['pose'][:3, 3])) < BRAKE_DONE_SPEED)
            at_home = (ref is not None and g_tcp is not None and not ref.get('blending', False)
                       and self.grasp_ref.mode in SEARCH_MODES
                       and np.linalg.norm(ref['pose'][:3, 3] - g_tcp[:3, 3]) < HOME_POSITION_TOL
                       and rotation_error_angle(ref['pose'][:3, :3], g_tcp[:3, :3]) < HOME_ANGLE_TOL)
            timing_ok, timing_note = True, ''
            if self.fsm.state in (APPROACH, CLAMP) and ref and not ref['reachable']:
                self.send_zero()
                self.state_pub.publish(String(data=STOP))
                self.get_logger().warn('Stopped: grasp reference outside configured workspace')
                break
            if self.grasp_configured and self.fsm.state == TRACK and r['ready'] and self.args.swing_timing:
                lead = self.args.catch_lead if self.args.catch_lead > 0 else self.args.approach_time + 0.1
                pred = (lambda h, t=t: self.estimator.predict_ahead(t, h))
                if pred(0.0) is not None:
                    v_lead, t_min = slowest_ahead(pred, lead, horizon=lead + 0.5)
                    timing_ok = swing_timing_ok(v_lead, t_min, lead, self.args.slow_speed)
                    timing_note = (f'{v_lead:.2f} m/s predicted at the grab ({lead:.2f} s), slowest in '
                                   f'{"-" if t_min is None else f"{t_min:.2f} s"}')
            aligned, detail = jaw_alignment(
                g_tcp, rocket.measured_position, rocket.axis, self.grasp_offset, rocket.velocity, pdot_tcp,
                rocket.measurement_age, rocket.fit_residual, self.args.approach_axis, self.args.closing_axis,
                self.args.jaw_half_clearance, self.args.jaw_depth_limit, self.args.jaw_axial_limit,
                self.args.jaw_target_speed_bound, self.args.jaw_calibration_error, self.args.close_time)
            aligned = aligned and rocket.valid and rocket.measurement_age < min(self.args.age_max,
                                                                                self.args.max_extrapolation)
            if t - last_pub > 0.05:
                detail.update(state=self.fsm.state, aligned=aligned, stamp=t,
                              readiness_failures=r['failed'], abort_reasons=r['aborted_by'],
                              gripper=self.gripper.state, toggle_pending=self.gripper.toggles_in_flight,
                              last_observation=rocket.measurement_stamp if rocket.measured_position is not None else None,
                              estimated_position=rocket.position.tolist() if rocket.valid else None,
                              measured_position=rocket.measured_position.tolist() if rocket.measured_position is not None else None)
                self.measurement_pub.publish(String(data=json.dumps(detail)))
            inputs = FsmInputs(aligned=aligned,
                timing_ok=timing_ok, timing_note=timing_note,
                rocket_valid=rocket.valid, rocket_age=rocket.measurement_age, detection_rate=rocket.detection_rate,
                ready=r['ready'] and self.grasp_configured, abort=r['abort'], standoff=(ref['standoff'] if ref is not None else float('nan')),
                gripper=self.gripper.state, grasp_result=None if grasp is None else grasp.result,
                slipped=bool(slipped), brake_done=bool(brake_done), at_search_pose=bool(at_home),
                commands=self.commands)
            self.commands = []
            for action in self.fsm.step(t, inputs):
                if action[0] == 'transition':
                    _, src, dst, reason = action
                    self.get_logger().info(f'[{src or "-"} -> {dst}] {reason}')
                    if 'abort' in reason:
                        vals = ' '.join(f'{k}={r[k]:.3f}' for k in ('position_error', 'orientation_error',
                                        'relative_speed', 'measurement_age', 'detection_rate', 'rocket_speed'))
                        self.get_logger().warn(f'abort caused by {r.get("aborted_by")} | {vals} | '
                                               f'standoff {self.ref["standoff"]:.3f} pace {self.grasp_ref.pace:.2f}')
                    self.publish_state()
                    self.tripod.set_mode(dst, src)
                    if dst == APPROACH and self.args.tripod and self._tripod_seen:
                        self.get_logger().info(f'Tripod: {self.tripod.note}')
                    if src in (APPROACH, CLAMP) and dst not in (APPROACH, CLAMP) and self.tripod.used:
                        hs = self.tripod.handover_standoff
                        self.get_logger().info(f'Tripod fed {self.tripod.used} points on that approach' +
                                               ('' if hs is None else f', steering from {100 * hs:.0f} cm out'))
                    if not (src in FOLLOW_MODES and dst in FOLLOW_MODES):
                        eta = None                  # drop the PID history (lab 7 phase 2), but keep it from
                                                    # TRACK into APPROACH / CLAMP / VERIFY: same moving target
                    if dst == VERIFY and g_tcp is not None:
                        self.jaw_region = make_jaw_region(self.args.approach_axis, self.args.closing_axis,
                                                          self.grasp_offset, g_tcp[:3, :3], self.args.rocket_length)
                        self.grasp_check.start(t, self.jaw_region)
                    if dst == BRAKE and self.jaw_region is not None:
                        self.slip_watch.start(self.jaw_region)
                elif action[0] == 'gripper':
                    if self.gripper.request(action[1], t):
                        self.get_logger().info(f'Gripper: {action[1]} (toggle)')
                        self.toggle_gripper()
                elif action[0] == 'info':
                    self.get_logger().info(action[1])
            if self.fsm.state == STOP:
                self.get_logger().info('STOP requested')
                break


            # ---- reference -> wrist goal -> lab 7 controller
            self.ref = self.grasp_ref.update(t, self.fsm.reference_mode(), rocket.as_dict(), tcp_pose=g_tcp)
            self.tripod.set_standoff(self.ref.get('standoff'))
            if not self.ref['active']:
                self.send_zero()
                eta = None
                continue
            # A briefly invalid rocket state (estimator re-locking) used to send zero and reset the PID here, so
            # the arm jerked to a stop and restarted on every blip (real rocket, 2026-12-04). The reference
            # already handles it: TRACK holds the last pose, APPROACH goes on toward the last valid rocket state.
            # The FSM's lost timeout and readiness's measurement_age end the follow when the rocket is gone.
            goal = self.ref['pose'] @ G_TCP_INV       # grasp_tcp goal -> wrist_3_link goal
            Vff = self.ref['twist']
            if eta is None:
                eta = self.find_error(goal, self.find_g('wrist_3_link'))  # avoids derivative kick
                nu = np.zeros(6)
            eta, nu = self.control_step(goal, Vff, eta, nu, dt)

            if t - last_pub > 0.05:
                self.publish_goal(self.ref['pose'])
                if g_tcp is not None:
                    self.publish_tcp(g_tcp)
                last_pub = t
            if t - last_log > 1.0:
                last_log = t
                self.publish_state()
                self.get_logger().info(
                    f'{self.fsm.state}{" [dry_run]" if self.args.dry_run else ""} | rocket '
                    f'{"ok" if rocket.valid else "--"} rate {rocket.detection_rate:.2f} age {min(rocket.measurement_age, 9.9):.2f}s '
                    f'| standoff {self.ref["standoff"]:.3f} | ready {r["ready"]} score {r["score"]:.2f} '
                    f'fail {r["failed"]} | |eta| {np.linalg.norm(eta):.3f} | max|qdot| {np.max(np.abs(self.last_joint_speeds)):.2f} '
                    f'| gripper {self.gripper.state} | model {self._model_text()} | src {self.tripod.source(t)}')

        self.send_zero()
        self.get_logger().info(self.fsm.stats_text())


def switch_controllers(controller_type):
    """
    Switch ROS2 controllers based on the selected controller type.

    Parameters
    ----------
    controller_type : str
        Either 'default' or 'pid'
    """
    if controller_type == 'default':
        cmd = [
            'ros2', 'control', 'switch_controllers',
            '--deactivate', 'forward_velocity_controller',
            '--activate', 'scaled_joint_trajectory_controller'
        ]
    else:  # pid
        cmd = [
            'ros2', 'control', 'switch_controllers',
            '--deactivate', 'scaled_joint_trajectory_controller',
            '--activate', 'forward_velocity_controller'
        ]

    logger.info(f"Switching controllers for '{controller_type}' mode...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            logger.info("Switching controllers successful")
        else:
            raise RuntimeError(f'Controller switch failed: {result.stderr}')
    except subprocess.TimeoutExpired:
        raise RuntimeError("Controller switch timed out")
    except Exception as e:
        raise RuntimeError(f"Controller switch failed: {e}") from e


def make_parser():
    parser = argparse.ArgumentParser(description='Rocket catcher (lab 7 workspace controller + FSM). Defaults '
                                     'come from config/catcher.yaml; options typed here override it.')
    parser.add_argument('--config', type=str, default=None,
                        help="yaml of option defaults (default: the package's config/catcher.yaml; 'none' = "
                             'only the defaults written below)')
    parser.add_argument('--color', type=str, default=None,
                        help='Push config/rockets/<color>.yaml (or ~/rocket_profiles/<color>.yaml) into process_pointcloud first')
    parser.add_argument('--dry_run', action='store_true',
                        help='Passive diagnostics: no velocity publication, controller switch, or gripper calls')
    parser.add_argument('--track_point', type=str, default='centroid', choices=['centroid', 'top'],
                        help='Track /rocket_pose (centroid) or /rocket_top (top end, steadier when partly out of view)')
    parser.add_argument('--grasp_offset', type=float, default=None,
                        help='m along the rocket axis from the tracked point to the grasp point '
                             '(default -0.03 for centroid, -0.05 for top)')
    parser.add_argument('--standoff', type=float, default=0.15, help='TRACK standoff d0 (m)')
    parser.add_argument('--approach_time', type=float, default=1.0, help='APPROACH min-jerk duration (s)')
    parser.add_argument('--blind_standoff', type=float, default=0.08,
                        help='APPROACH standoff (m) below which the camera is too close and the attempt is committed')
    parser.add_argument('--approach_axis', type=str, default='z', help='grasp_tcp axis that points at the rocket')
    parser.add_argument('--closing_axis', type=str, default='-x',
                        help="grasp_tcp axis the jaws close along ('-x' puts the camera above the jaws). MEASURE")
    parser.add_argument('--rocket_speed_max', type=float, default=0.30, help='m/s, readiness: rocket must be slower')
    parser.add_argument('--position_error_max', type=float, default=0.02,
                        help='m, readiness: grasp_tcp within this of the TRACK reference to go in')
    parser.add_argument('--orientation_error_max', type=float, default=10.0,
                        help='deg, readiness: grasp_tcp orientation error to go in')
    parser.add_argument('--relative_speed_max', type=float, default=0.10,
                        help='m/s, readiness: |reference velocity - grasp_tcp velocity| to go in')
    parser.add_argument('--fit_residual_max', type=float, default=0.01,
                        help='m, readiness: RMS scatter of the recent rocket positions around the fit')
    parser.add_argument('--hold_time', type=float, default=0.5,
                        help='s, readiness: every check must pass this long before going in')
    parser.add_argument('--approach_abort_error', type=float, default=0.06,
                        help='m, APPROACH (above blind_standoff) aborts when grasp_tcp is this far off the reference')
    parser.add_argument('--close_standoff', type=float, default=0.0,
                        help='m, start closing the jaws during APPROACH below this standoff and commit to the try '
                             '(0 = close only at the end). The jaws take ~0.5 s')
    for option in ('jaw_half_clearance', 'jaw_depth_limit', 'jaw_axial_limit',
                   'jaw_target_speed_bound', 'jaw_calibration_error'):
        parser.add_argument('--' + option, type=float, default=0.0)
    parser.add_argument('--rocket_length', type=float, default=0.15, help='m (grasp / slip check region)')
    parser.add_argument('--unseen_result', type=str, default='unverified', choices=['unverified', 'missed'],
                        help='grasp check result when the rocket is not in view after the clamp')
    parser.add_argument('--max_retries', type=int, default=5,
                        help="misses in a row before waiting for 'go' (0 = never wait)")
    parser.add_argument('--retrack', type=int, default=0, choices=[0, 1],
                        help='1: after a miss, track again as soon as the jaws are open instead of going home first')
    parser.add_argument('--center_camera', type=float, default=0.0,
                        help='0-1: in TRACK, shift the arm so the camera looks straight at the rocket (1) instead '
                             'of the jaws (0). The shift fades out during the approach')
    parser.add_argument('--gripper_start', type=str, default='open', choices=['open', 'closed', 'unknown'],
                        help='state of the jaws at startup (/toggle_gripper has no feedback)')
    parser.add_argument('--close_time', type=float, default=0.6, help='s the jaws take to close. MEASURE')
    parser.add_argument('--open_time', type=float, default=0.6, help='s the jaws take to open. MEASURE')
    parser.add_argument('--latency', type=float, default=0.08, help='s, camera-to-command latency for prediction')
    parser.add_argument('--lost_timeout', type=float, default=0.45,
                        help='s without a detection before the rocket counts as lost. Lab: detections arrive '
                             '0.10-0.15 s after the camera stamp, so 0.3 was too tight. ASSUMPTION')
    parser.add_argument('--max_extrapolation', type=float, default=0.3,
                        help='s, how far ahead of the newest detection the rocket may be predicted (also how long the '
                             'jaws keep heading along the rocket velocity once it is out of view)')
    parser.add_argument('--swing_model', type=int, default=0, choices=[0, 1],
                        help='1: predict x, y with a pendulum whose pivot drifts (rod moved by hand); 0: polynomial')
    parser.add_argument('--swing_length', type=float, default=0.0,
                        help='m, line length from the rod tip to the rocket point; 0 = fit it from the motion')
    parser.add_argument('--swing_timing', type=int, default=0, choices=[0, 1],
                        help='1: start the approach so the jaws arrive when the rocket is slow (end of a swing)')
    parser.add_argument('--catch_lead', type=float, default=0.0,
                        help='s from the go to the grab, for swing timing; 0 = approach_time + 0.1')
    parser.add_argument('--slow_speed', type=float, default=0.12,
                        help='m/s, a predicted horizontal speed under this at the grab is a good moment')
    parser.add_argument('--max_timing_wait', type=float, default=1.5,
                        help='s ready without a good moment before going anyway')
    parser.add_argument('--gate_min', type=float, default=0.05,
                        help='m, a detection farther than this from the predicted rocket position is treated as an '
                             'outlier (3 in a row re-lock the track, and the state is invalid until 4 new points)')
    parser.add_argument('--age_max', type=float, default=0.35,
                        help='s, readiness: newest detection must be younger than this (was 0.25). ASSUMPTION')
    parser.add_argument('--detection_rate_min', type=float, default=0.8,
                        help='readiness: share of processed frames with a detection')
    parser.add_argument('--search_detection_min', type=float, default=0.7,
                        help='SEARCH -> TRACK: share of processed frames with a detection')
    parser.add_argument('--stamp', default='camera', choices=['camera', 'arrival'],
                        help="Time of each /rocket_pose: the camera stamp (default) or its arrival time. 'arrival' "
                             "hides lag, so use it only if the camera clock itself is off")
    parser.add_argument('--max_stamp_skew', type=float, default=0.2,
                        help='s, warn when a /rocket_pose is older than this when it arrives')
    parser.add_argument('--workspace_min', type=float, nargs=3, default=[-0.60, 0.15, 0.00],
                        help='grasp_tcp workspace box min (base_link, m). PLACEHOLDER')
    parser.add_argument('--workspace_max', type=float, nargs=3, default=[0.60, 0.85, 0.80],
                        help='grasp_tcp workspace box max (base_link, m). PLACEHOLDER')
    parser.add_argument('--max_joint_speed', type=float, default=1.0,
                        help='rad/s, every joint speed command is scaled down together to stay under this (lab 7: 1)')
    parser.add_argument('--target_tau', type=float, default=0.0,
                        help='s, low-pass on the rocket position / velocity the arm follows (0 = off). Real rocket '
                             'detections move in steps and the arm shook without it')
    parser.add_argument('--speed_slider', type=float, default=None,
                        help='set the pendant speed slider to this fraction (0-1] at startup; default: leave it')
    parser.add_argument('--tripod', type=int, default=1, choices=[0, 1],
                        help='1: use the tripod camera (bringup tripod:=true) when the wrist camera loses the rocket '
                             'during APPROACH / CLAMP; 0: wrist camera only. No effect without the tripod running')
    parser.add_argument('--tripod_mode', type=str, default='handover', choices=['off', 'fallback', 'handover'],
                        help="off | fallback (tripod only when the wrist camera lost the rocket) | handover (the "
                             "tripod also steers below --tripod_handover and during the close)")
    parser.add_argument('--tripod_handover', type=float, default=0.10,
                        help='m, approach standoff below which the tripod steers (tripod_mode handover)')
    parser.add_argument('--tripod_fresh', type=float, default=0.10,
                        help='s, the tripod keeps steering only while its newest point is younger than this')
    parser.add_argument('--tripod_max_step', type=float, default=0.03,
                        help="m, a tripod point farther than this from the estimate is pulled in to this distance")
    parser.add_argument('--tripod_after', type=float, default=0.15,
                        help='s, the tripod fills in only when the newest wrist point is older than this')
    parser.add_argument('--tripod_offset_max', type=float, default=0.05,
                        help='m, wrist-vs-tripod offset (learned while hovering) above which the tripod is not '
                             'used for that try (bad calibration)')
    parser.add_argument('--Kp', type=float, default=7.0, help='lab 7 Kp')
    parser.add_argument('--Kd', type=float, default=None, help='lab 7 Kd (default 2 * 0.1)')
    parser.add_argument('--Ki', type=float, default=None, help='lab 7 Ki (default 1 / 0.1)')
    parser.add_argument('--print_velocities', action='store_true', help='print every joint velocity command (lab 7 did)')
    return parser


def main(args=None):
    parser = make_parser()
    argv = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    config_path = apply_config(parser, argv)        # config/catcher.yaml -> defaults; the command line still wins
    parsed_args = parser.parse_args(argv)

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = RocketCatcher(parsed_args)
    node.get_logger().info(f'Option defaults from {config_path or "main.py only (no config file found)"}; '
                           f'command line overrides. In use: ' +
                           ' '.join(f'{k}={v}' for k, v in sorted(vars(parsed_args).items())))

    try:
        if parsed_args.color and not parsed_args.dry_run:
            node.push_color_profile(parsed_args.color)
        node.get_logger().info('Waiting for /joint_states and the wrist TF...')
        node.wait_for_state()
        node.record_start_pose()
        if parsed_args.speed_slider is not None and not parsed_args.dry_run:
            node.set_speed_slider(parsed_args.speed_slider)
        node.check_gripper_service()
        node.run_catcher()
    except KeyboardInterrupt:
        node.get_logger().info("Interrupted by user")
    finally:
        logger.info("Stopping robot and switching back to default controller...")
        try:
            for _ in range(5):          # repeat in case a message gets dropped
                node.send_zero()
                time.sleep(0.02)
        except Exception as e:
            logger.error(f"Failed to send zero velocity: {e}")
        try:
            if node.switch_attempted:
                switch_controllers('default')
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
