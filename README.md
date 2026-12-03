# Rocket Catcher (EECS C106A final project)

A UR7e with a wrist-mounted RealSense tracks a foam rocket hanging from a fishing line while someone
moves it around by hand. The arm follows it at a standoff, and when a readiness check holds it moves in,
clamps the rocket with the parallel gripper, checks the grasp, and brakes gently. A miss or a slip makes it
back off and try again.

Design doc (math, state machine, module plan): https://claude.ai/artifact/Nb8sUg7MEoPviBUozvyrjx
Implementation rules and conventions: [docs/CONTRACTS.md](docs/CONTRACTS.md)

## Status (v1, 2026-12-03)

- Done and unit-tested: all nodes and the kinematics library (202 + 23 tests, no ROS needed). The node wrappers have not been run under real ROS yet.

## Packages

| Package | What it is |
| --- | --- |
| `src/catcher_interfaces` | Messages: `RocketMeasurement`, `RocketState`, `GripperReference`, `Readiness`, `CatcherMode` |
| `src/catcher_kinematics` | Plain-Python SE(3) / PoE / spatial Jacobian / DLS / min-jerk (no ROS) |
| `src/rocket_catcher` | All nodes, configs and launch files |

## Nodes

| # | Node | Job | Main output |
| --- | --- | --- | --- |
| 1 | `hsv_tuner` | Tune the color range for each rocket, save a profile | `~/rocket_profiles/<name>.yaml` |
| 2 | `rocket_detector` | HSV blob + depth + PCA -> rocket position and axis in `base_link` | `/catcher/rocket/measurement` |
| 3 | `rocket_estimator` | Local least-squares fit, velocity/accel, latency-compensated prediction | `/catcher/rocket/state` |
| 4 | `grasp_reference` | Gripper target pose + feedforward twist, standoff by mode, braking | `/catcher/reference` |
| 5 | `readiness_monitor` | Lock-on checks, `ready` / `abort` | `/catcher/readiness` |
| 6 | `tracking_controller` | Lab 7 PID + feedforward workspace controller, DLS Jacobian inverse | `/catcher/joint_vel_cmd` |
| 7 | `safety_filter` | Speed/accel caps, workspace box, watchdog, stop latch (only node that moves the arm) | `/forward_velocity_controller/commands` |
| 8 | `gripper_manager` | Open/close via `/toggle_gripper`, grasp check, slip watch | `/catcher/gripper/state` |
| 9 | `catch_supervisor` | The state machine, operator keys, retries, CSV log | `/catcher/mode` |
| - | `static_frames` | `wrist_3_link -> grasp_tcp` and `-> camera_color_optical_frame` | TF |
| - | `fake_rocket` | Synthetic rocket for testing without a camera | `/catcher/rocket/state` or `/measurement` |

## Build

```bash
cd ~/eecs106a-proj          # this folder, used as the colcon workspace root
colcon build --symlink-install
source install/setup.bash
```

## Run

1. Bring up the UR7e driver as in the labs. Free-drive the arm to a good viewing pose (the camera should see the rocket area). That pose becomes the search pose.
2. Tune the rocket color (once per rocket color, under demo lighting):
   ```bash
   ros2 launch rocket_catcher perception_only.launch.py rocket_profile:=orange
   ros2 run rocket_catcher hsv_tuner --ros-args -p profile_name:=orange   # click the rocket, adjust, press s
   ```
3. Everything else:
   ```bash
   ros2 launch rocket_catcher catcher.launch.py rocket_profile:=orange
   # in a second terminal (it reads keys: g start, r release, x stop, c reset)
   ros2 run rocket_catcher catch_supervisor --ros-args \
     --params-file install/rocket_catcher/share/rocket_catcher/config/robot.yaml \
     --params-file install/rocket_catcher/share/rocket_catcher/config/catch_supervisor.yaml
   ```
   Without a terminal you can send commands with `ros2 topic pub --once /catcher/operator std_msgs/String "data: g"`.
4. Arm test without a camera: `ros2 launch rocket_catcher catcher.launch.py use_realsense:=false use_fake_rocket:=true`
   and set the fake pattern, e.g. `-p pattern:=circle` in `config/fake_rocket.yaml`.

Transition logs (for success-rate numbers) go to `~/.ros/catcher_logs/`.

## Tests (no ROS needed)

```bash
pip install numpy opencv-python-headless pyyaml pytest
python3 -m pytest -q src/catcher_kinematics/test src/rocket_catcher/test
```

## Before the first arm session: measure and replace the placeholders

Everything marked `PLACEHOLDER` in `src/rocket_catcher/config/robot.yaml`, in particular:
- `tcp_xyz` (fingertip center from `wrist_3_link`) and `camera_xyz` / `camera_rpy` (wrist camera mount)
- `approach_axis` / `closing_axis` (which way the jaws close in the gripper frame)
- rocket length, radius, mass, and `grasp_offset` (radius and length also set the detector's close-range size-depth fallback)
- `workspace_min` / `workspace_max` for the real table layout (the +x wall must stay clear of where the rocket hangs)
- camera resolution / `camera_min_depth`, and `latency_tau` (measure on the arm)
- `close_time` / `open_time` in `gripper_manager.yaml`

Every gain and threshold in the other config files is a starting value to tune.
