# Rocket catcher, v4

A UR7e with the wrist RealSense tracks a foam rocket (about 15 cm long and 3 cm across, one solid color). The rocket hangs nose-up on fishing line and someone moves it by hand. The arm:

1. follows the rocket at a standoff;
2. moves in once tracking is steady;
3. clamps the rocket with the parallel gripper (`/toggle_gripper`);
4. brakes gently and holds.

On a miss or a yank it opens the jaws, goes back to its start pose, and tries again.

v4 is one ROS 2 Humble `ament_python` package, `src/rocket_catcher`, with no custom message package.

- **Hardware-facing parts come from the course labs.** That covers the RealSense launch, TF, point-cloud node, HSV tuner, MoveIt planning scene, gripper service and the lab 7 velocity controller, copied as-is or changed as little as possible.
- **Our own code only does calculation.** Kinematics, estimation, the grasp reference, readiness checks and the state machine live in pure-Python modules that import without ROS and have their own tests.

Every file starts with a header naming the lab file it came from. Anything not taken from course material is marked `ASSUMPTION` or `PLACEHOLDER` in a comment.

## Files

Each file is tagged with its tier: **as-is** (lab file plus a header), **minimal** (a few lines changed), **significant** (lab structure kept, logic rewritten) or **new** (no lab file covers it).

| File | Lab source | Tier |
|---|---|---|
| `launch/bringup.launch.py` | lab5 `planning/launch/lab5_bringup.launch.py` + lab7 `visual_servoing/launch/lab7.launch.py` | significant (merge, plus the color-profile, rocket-color and fake-rocket arguments) |
| `rocket_catcher/static_tf_transform.py` | lab7 `static_tf_transform.py` (same G1); lab5 frame name | minimal (AR frames removed; `camera_depth_optical_frame` and `grasp_tcp` added) |
| `rocket_catcher/planning_scene_obstacles.py` | lab5 `planning/planning_scene_obstacles.py` | minimal (package name only) |
| `config/obstacles.yaml` | lab5 `planning/config/obstacles.yaml` | as-is (plus a commented rod-stand TODO) |
| `rocket_catcher/process_pointcloud.py` | lab5 `perception/process_pointcloud.py` | significant (cube/tape detection becomes the rocket detector) |
| `rocket_catcher/hsv_tuner.py` | lab5 `perception/hsv_tuner.py` | minimal (rocket parameter names, hue wrap, save profile) |
| `rocket_catcher/main.py` | lab7 `visual_servoing/main.py` + lab5 `planning/main.py` (gripper, start pose) | significant (the AR-tag goal becomes the FSM-driven grasp goal) |
| `rocket_catcher/kin_func_skeleton.py` | lab7 `kin_func_skeleton.py` | as-is |
| `rocket_catcher/jacobian_func_skeleton.py` | lab7 `jacobian_func_skeleton.py` | as-is |
| `rocket_catcher/kinematics.py` | lab7 function names + `UR7E_TWISTS`; v3 `catcher_kinematics` | new (thin layer over the lab files) |
| `rocket_catcher/perception_core.py` | lab5 `point_colors_hsv` color unpacking; v3 `hsv_core` hue wrap | new (math behind `process_pointcloud`) |
| `rocket_catcher/estimator.py` | v3 `estimator_core.py` | new |
| `rocket_catcher/grasp_reference.py` | v3 `grasp_reference_core.py` | new |
| `rocket_catcher/readiness.py` | v3 `readiness_core.py` | new |
| `rocket_catcher/fsm.py` | v3 `supervisor_core.py` + `gripper_core.py` | new |
| `rocket_catcher/fake_rocket.py` | none | new |
| `config/rockets/{orange,red}.yaml` | lab5 HSV parameter style | new (PLACEHOLDER values) |
| `config/catcher.yaml`, `rocket_catcher/catcher_config.py` | none | new (defaults for `main`'s options, measured values) |
| `config/catcher.rviz` | none | new (RViz layout loaded by bringup) |
| `package.xml`, `setup.py`, `setup.cfg`, `resource/` | lab5 / lab7 package files | minimal |
| `test/*.py` | lab7 `kin_func_skeleton` self-test values; v3 tests | new |

## Build and test

```bash
cd ~/eecs106a-proj          # repo root = colcon workspace
rm -rf build install log      # once, to clear an older build
colcon build --symlink-install
source install/setup.bash

# calculation-module tests, no ROS needed (numpy, scipy, opencv-python, pyyaml, pytest)
cd src/rocket_catcher && python3 -m pytest -q test
```

## Run

Use three terminals, like lab 7. **First bring up the UR7e itself exactly as in the lab 5/7 handouts** (driver launched, External Control program playing on the pendant). `bringup.launch.py`, like `lab5_bringup.launch.py`, does not start the driver. Check with `ros2 control list_controllers` (should list `forward_velocity_controller` and `scaled_joint_trajectory_controller`) and `ros2 service list | grep toggle_gripper`.

**1. Bringup.** This starts the camera, perception, TF, MoveIt and RViz, and the planning-scene obstacles:

```bash
ros2 launch rocket_catcher bringup.launch.py rocket_color:=orange
#   color_profile:=1920x1080x30   RealSense rgb_camera.color_profile (lab 5 value, the default).
#                                 640x480x30 may make the colored cloud faster (untested)
#   rocket_color:=red             loads config/rockets/red.yaml into process_pointcloud
#   launch_rviz:=false            no RViz at all
#   catcher_rviz:=true            RViz with config/catcher.rviz instead of MoveIt's (untested on the lab PC)
#   use_fake_rocket:=true fake_pattern:=sway   no camera, no perception: fake_rocket publishes the rocket
```

RViz opens as in the labs (MoveIt's). With `catcher_rviz:=true` it opens `config/catcher.rviz` instead: the robot, the `base_link` and `grasp_tcp` frames, the rocket markers, `/rocket_pose` and the `/catcher/goal` axes (blue axis points at the rocket). To change the layout, edit it in RViz and use File > Save Config As over `src/rocket_catcher/config/catcher.rviz`, then rebuild.

As in the labs, if any launched process exits, everything shuts down.

**2. Color tuning.** Do this once per rocket color, with bringup running:

```bash
ros2 run rocket_catcher hsv_tuner --ros-args -p color:=orange
```

Move the sliders until only the rocket is white. The hue range can wrap, so H min > H max covers red. Then:

- `p` prints `ros2 param set /process_pointcloud rocket_* ...` lines; paste them to apply live.
- `s` saves `~/rocket_profiles/orange.yaml`. Copy it to `config/rockets/` to make it the launch default.

**3. Catcher:**

```bash
ros2 run rocket_catcher main --dry_run            # passive diagnostics; sends no actuator commands
ros2 run rocket_catcher main --color orange       # for real (lab 7 controller switch happens here)
```

Before starting `main`, free-drive the arm to a pose that faces the rocket from about 15 cm away. The jaws should be open, with the gripper's +y axis (the camera side) pointing up. `main` records this pose from the first `/joint_states` (as in lab 5). It searches from there and returns there after every try.

**Defaults live in `config/catcher.yaml`.** `main` reads it at startup, and anything typed on the command line overrides it (`main --Kp 3`). Edit the file to change a default, then `colcon build`. A misspelled name or a wrong type stops `main` with the list of valid names. `--config <file>` uses another file, `--config none` ignores it. `main` logs the file it used and every value in effect.

Useful options (`--help` lists all; the defaults below are the ones in `config/catcher.yaml`):

| Option | Default | Effect |
|---|---|---|
| `--dry_run` | off | Computes references and publishes diagnostics; no actuator commands or controller switch |
| `--color` | none | Pushes a rocket profile into `/process_pointcloud` first |
| `--track_point centroid\|top` | `centroid` | Follow the centroid (`/rocket_pose`) or the top end (`/rocket_top`) |
| `--standoff` | `0.15` | TRACK standoff (m) |
| `--approach_time` | `1.0` | Duration of the move-in (s) |
| `--blind_standoff` | `0.08` | Standoff (m) below which the approach is committed (camera too close) |
| `--closing_axis` / `--approach_axis` | `-x` / `z` | Gripper roll (see the camera geometry note) |
| `--close_time` / `--open_time` | `0.5` (measured) | Jaw motion times (s) |
| `--gripper_start` | `open` | Jaw state at startup (the service gives no feedback) |
| `--unseen_result` | `unverified` | Grasp-check result when the rocket is out of view after the clamp |
| `--max_retries` | `5` | Misses in a row before waiting for `go` |
| `--workspace_min` / `--workspace_max` | | Box the grasp point is clamped to while following |
| `--Kp` / `--Kd` / `--Ki` | lab 7 gains | Controller gains |
| `--print_velocities` | off | Print every velocity command (lab 7 did this every tick) |

Operator commands work two ways:

- **Keyboard:** type in `main`'s terminal and press Enter. `x` (or `q`) stops, `r` releases (in HOLD), `g` means go (after too many misses).
- **Topics:**
  - `ros2 topic pub --once /catcher/stop std_msgs/msg/Empty`
  - `ros2 topic pub --once /catcher/command std_msgs/msg/String "{data: release}"`

Ctrl-C also stops. Never stop `main` with Ctrl-Z or `kill -9`: `forward_velocity_controller` keeps the last velocity, so the arm would keep moving (same as lab 7). Keep the e-stop in hand. Every stop runs the lab 7 `finally` block: it sends zero velocity and switches back to `scaled_joint_trajectory_controller`.

### Topics

| Topic | Type | Notes |
|---|---|---|
| `/rocket_pose` | `geometry_msgs/PointStamped` | Rocket centroid in `base_link`, stamped with the cloud stamp |
| `/rocket_top` | `geometry_msgs/PointStamped` | Rocket top end, in `base_link` |
| `/rocket_axis` | `geometry_msgs/Vector3Stamped` | Rocket axis; sent only when the cloud is elongated, published before the pose with the same stamp |
| `/rocket_points` | `PointCloud2` | Inlier points |
| `/rocket_markers` | markers | Centroid, top and axis |
| `/filter_planes` | markers | The box filter, as in lab 5 |
| `/catcher/state` | `std_msgs/String` | Current FSM state |
| `/catcher/goal` | `geometry_msgs/PoseStamped` | `grasp_tcp` goal |
| `/forward_velocity_controller/commands` | | Joint velocity commands, as in lab 7 |
| `/toggle_gripper` | `std_srvs/Trigger` | Gripper service, as in lab 5 |

## Calibrate the second RealSense

See the [table camera calibration guide](TABLE_CAMERA_CALIBRATION.md) for the lab setup,
terminal-by-terminal commands, and the optional single-tag test.

## Wrist-only measurements and close settings

From the sourced ROS 2 lab shell, start the recorder before starting main:

```bash
python3 tools/record_catch.py --note "Wrist only; fixed target"
```

Ctrl+C in the recorder finalizes a bag and a compressed CSV in one archive. Compare the
base-frame centroid and top, measured TCP and goal, timestamps, velocity commands, and
`/catcher/measurement` by phase. Use an independently measured fixture point to distinguish
repeatability from absolute accuracy. The recorder includes filtered points, camera information
and TF; it does not record full images. Give the archive an observed outcome for each attempt.

The default configuration allows tracking only. In `config/catcher.yaml`, enter the measured
half-clearance between the open jaws and the rocket, allowable error along approach and rocket
axes, an upper bound on target speed for this trial, and the localization/TCP calibration error.
Use meters and seconds. All five values must be positive to enable approach. Each must describe
your fixture, gripper and camera. Validate the workspace and physical clearances in the lab.
With multiple cameras connected, pass the wrist serial even when `tripod:=false`.
The close gate compares the last accepted point to the measured jaw frame, adding allowances for
sample age, observed fit scatter and current relative velocity over the closing interval. Rapid
changes of motion during closure can exceed this estimate. A camera dropout past the configured
prediction budget during approach or clamp stops the run. Inspect the jaw state before restarting.

## How it works

- **States:** SEARCH → TRACK → APPROACH → CLAMP → VERIFY → BRAKE → HOLD. A miss, timeout, slip or yank goes to RETREAT, which opens the jaws, drives back to the start pose and returns to SEARCH. STOP ends the program.
- **Controller (lab 7, unchanged):**
  - `Vs = Vff + Kp*eta + Kd*deta + Ki*nu`, with `eta = log(g_d g^-1)` (spatial) and joint speeds from `pinv(J_s)`;
  - capped at 1 rad/s, running at about 100 Hz.
  - The goal is built for `grasp_tcp` and converted to `wrist_3_link` with `g_tcp G_TCP^-1`. The spatial error twist is the same for both frames (see `test_spatial_twist_is_frame_independent`).
- **Estimator:** a sliding-window least-squares fit (quadratic when the acceleration is significant) with an outlier gate and latency prediction.
  - The detection rate comes from the arrival times, because `/rocket_pose` only arrives when the rocket is found.
- **Readiness:** eight checks must hold for 0.5 s before APPROACH. Hysteresis turns a large failure into an abort.
  - Below `blind_standoff` the attempt is committed: only position, orientation or workspace problems abort, and missing arm data always aborts.
- **Grasp check and slip:** the rocket point is expressed in the `grasp_tcp` frame and tested against the jaw region, a double cone along the held axis.
- **Safety:**
  - zero velocity when joint states (0.1 s) or the wrist TF (0.2 s) go stale;
  - zero velocity on a stale rocket state while following, unless committed;
  - grasp-point workspace box, 1 rad/s cap, stop key and stop topic.

## Values from the labs vs values to measure

**From course material (used as-is):**
- Camera mount G1: identity rotation, `[-0.025, 0.13, 0]` from `wrist_3_link` (lab 7 `static_tf_transform.py`, same matrix in lab 5).
- `GRIPPER_LENGTH = 0.14` m (lab 5 `main.py`), so `grasp_tcp` is 0.14 m along `wrist_3_link` z.
- `UR7E_TWISTS` (lab 7). Tests check it against the lab 3 URDF and the hw4/hw7 DH twists.
- Controller: lab 7 gains (`Kp = 7`, `Kd = 0.2`, `Ki = 10`, `alpha = 0.8`), the 1 rad/s cap, the controller-switch commands and the `/forward_velocity_controller/commands` topic.
- Gripper: `/toggle_gripper` (`std_srvs/Trigger`).
- Camera and scene: the RealSense launch with `pointcloud.enable`, color profile `1920x1080x30`, the cloud topic `/camera/camera/depth/color/points`, and the lab 5 obstacles.

**Measured on the lab UR7e (2026-12-04, in `config/catcher.yaml`):** jaw closing axis `-x`, close and open time 0.5 s each (about 0.35 s of motion plus margin), rocket length 0.165 m.

**PLACEHOLDERS to measure or tune on the arm:**
- **Rocket colors:** the HSV ranges in `config/rockets/*.yaml` (use `hsv_tuner`).
- **Rocket geometry:** radius 0.015 m (`pushback`) and `--grasp_offset` (default -0.03 m from the centroid).
- **Workspace boxes:** the perception box (`min_x` ... `max_z` in `process_pointcloud`) and the arm box (`--workspace_min/max`).
- **Approach geometry:** `--standoff 0.15`, `--blind_standoff 0.08`, the RealSense model and its minimum depth.
- **Latency:** `--latency 0.08` s, from camera to command.
- **Estimator:** window 0.4 s and gate (tuned for a cloud at about 15 Hz; v3 used 0.25 s at 30 Hz).
- **Readiness thresholds:** the `readiness.py` defaults.
- **FSM timeouts:** the `fsm.py` defaults.
- **Fake rocket:** its center `[0.0, 0.55, 0.40]`.
- **Rod stand:** add it to `obstacles.yaml` once it is placed.

## Camera geometry (check first)

The lab camera sits 0.13 m along `wrist_3_link` +y, looking along +z, while the fingertips are 0.14 m along +z. The fingertip point is therefore about 43 degrees off the optical axis.

The default roll (`--approach_axis z --closing_axis -x`) puts gripper +y along the rocket axis. The camera then sits above the jaws, and the upper part of the rocket stays in view almost to the end.

If the jaws actually close along gripper y, use `--closing_axis y`. In that case the camera ends up beside the rocket and the last ~20 cm of the approach is blind, so raise `--standoff` and `--blind_standoff`. Near the grasp the visible centroid also shifts as the gripper hides the lower body; `--track_point top` may be steadier.

An occluded grasp is unverified by default. The catcher stops for inspection and leaves the jaws in their current state.

## What changed from v3

- **Packaging:** one package, no custom messages (standard `PointStamped`, `Vector3Stamped` and `String`), and four nodes (`process_pointcloud`, `tf_node`, `planning_scene_obstacles`, `main`, plus the `fake_rocket` and `hsv_tuner` tools) instead of v3's nine. v3's estimator, grasp-reference, readiness, tracking-controller, safety-filter, gripper-manager and supervisor nodes are now modules called from `main.py`'s loop.
- **Perception:** point cloud (lab 5) instead of 2D image blobs plus depth lookup. The size-based and stale-depth fallbacks, the pixel-based grasp and slip checks, and the image detector are gone.
- **Controller:** the lab 7 workspace PID with `pinv`, controlling `wrist_3_link` (v3 had its own controller with DLS and a separate safety filter).
- **TF:** the exact lab camera transform (v3's camera tilt is dropped), with lab frame names plus `grasp_tcp`.
- **States:** no INIT or SAFE_STOP. The arm starts in SEARCH at the free-driven pose, RETREAT returns to that pose, and STOP ends `main` through the lab 7 `finally` block.
- **Gripper:** the lab 5 `/toggle_gripper` service with a timed open/closed model.
- **Estimator:**
  - the detection rate comes from arrival times, and the window is longer for the slower point cloud;
  - CLAMP fits constant velocity only.
- **Approach:** the blind part now finishes toward the last seen rocket state, and an approach timeout was added.
- **Slip check:** "rocket not seen" no longer counts as a slip.
- **Fake rocket:** still / sway / circle patterns only. The per-axis tolerance, CSV log and helper modules (`topics.py`, `ros_utils.py`) are gone.
