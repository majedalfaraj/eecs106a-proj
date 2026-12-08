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
ros2 run rocket_catcher main --dry_run            # first: computes everything, publishes zero velocity
ros2 run rocket_catcher main --color orange       # for real (lab 7 controller switch happens here)
```

Before starting `main`, free-drive the arm to a pose that faces the rocket from about 15 cm away. The jaws should be open, with the gripper's +y axis (the camera side) pointing up. `main` records this pose from the first `/joint_states` (as in lab 5). It searches from there and returns there after every try.

**Defaults live in `config/catcher.yaml`.** `main` reads it at startup, and anything typed on the command line overrides it (`main --Kp 3`). Edit the file to change a default, then `colcon build`. A misspelled name or a wrong type stops `main` with the list of valid names. `--config <file>` uses another file, `--config none` ignores it. `main` logs the file it used and every value in effect.

Useful options (`--help` lists all; the defaults below are the ones in `config/catcher.yaml`):

| Option | Default | Effect |
|---|---|---|
| `--dry_run` | off | Logs everything, sends only zero velocity, no controller switch, no gripper calls |
| `--color` | none | Pushes a rocket profile into `/process_pointcloud` first |
| `--track_point centroid\|top` | `centroid` | Follow the centroid (`/rocket_pose`) or the top end (`/rocket_top`) |
| `--standoff` | `0.15` | TRACK standoff (m) |
| `--approach_time` | `1.0` | Duration of the move-in (s) |
| `--blind_standoff` | `0.08` | Standoff (m) below which the approach is committed (camera too close) |
| `--closing_axis` / `--approach_axis` | `-x` / `z` | Gripper roll (see the camera geometry note) |
| `--close_time` / `--open_time` | `0.5` (measured) | Jaw motion times (s) |
| `--gripper_start` | `open` | Jaw state at startup (the service gives no feedback) |
| `--unseen_result` | `holding` | Grasp-check result when the rocket is out of view after the clamp |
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

Use [`tools/calibrate_table_camera.py`](tools/calibrate_table_camera.py) to measure the pose of the upward-looking table camera in `base_link`.

### Set up the cameras and board

1. On the lab workstation, bring up the robot driver and wrist TF as described in [Run](#run). Leave the catcher stopped and the arm stationary. If the cameras are already streaming, use those streams. To start both through the project bringup, run the following command with the serial from the table camera in place of `TABLE_CAMERA_SERIAL`.

   ```bash
   source install/setup.bash
   ros2 launch rocket_catcher bringup.launch.py tripod:=true tripod_serial:=TABLE_CAMERA_SERIAL
   ```

   If more than two cameras are connected, also pass `wrist_serial:=WRIST_CAMERA_SERIAL` with the wrist camera's serial.

2. Confirm both cameras are publishing color images and camera info on the default topics below.

   | Camera | Image | CameraInfo |
   |---|---|---|
   | Wrist | `/camera/camera/color/image_raw` | `/camera/camera/color/camera_info` |
   | Table | `/tripod/tripod/color/image_raw` | `/tripod/tripod/color/camera_info` |

   Use `ros2 topic list` to find the streams and `ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame` to check the wrist TF. If the cameras are under different namespaces, use the script's `--wrist-image-topic`, `--wrist-info-topic`, `--table-image-topic`, and `--table-info-topic` options.

3. Use a rigid **DICT_5X5_250** board with **ID 6 facing the wrist camera** and **ID 7 facing the table camera**. Measure the outer black square on each face in meters. The nominal side length is 0.150 m. Hold the board so both cameras see all four corners of their respective tags.

4. Measure the ID 7 center relative to the ID 6 center, in ID 6 coordinates, and determine the rotation that maps the ID 7 axes into the ID 6 axes. Each tag frame starts at its center. Viewed from its printed side, **+X** points right, **+Y** points up, and **+Z** points out of the print. The translation includes the face separation and any sideways offset between the printed centers. The board can be held anywhere both cameras see their respective tags.

### Collect and review the calibration

Open a separate terminal on the lab workstation at the repo root. Source the workspace and start the script.

```bash
source install/setup.bash
python3 tools/calibrate_table_camera.py --output ~/table_camera_calibration.yaml
```

Enter the measured side length, the translation in meters as `X Y Z`, and the rotation quaternion as `QX QY QZ QW`. The following command illustrates a board with centered 150 mm tags, aligned printed top edges, and 8 mm between the printed faces. Substitute your measurements. If the two marker sizes differ, pass both sizes after `--marker-size-m` in ID 6, ID 7 order.

```bash
python3 tools/calibrate_table_camera.py --output ~/table_camera_calibration.yaml \
  --marker-size-m 0.150 \
  --tag6-from-tag7-xyz-m 0 0 -0.008 \
  --tag6-from-tag7-xyzw 0 1 0 0
```

Keep the board still until the script finishes. It collects 20 image pairs by default and uses wrist TF at each wrist image timestamp. On success it prints IDs 6 and 7, the sample count, and the output path.

The YAML records `parent_frame: base_link`, the table camera's color optical frame, and the translation, XYZW quaternion, and 4×4 matrix that map table-camera points into `base_link`. It also records the RMS and maximum deviation from the mean pose in meters and degrees. If the spread is large, repeat with the board held steadier and both tags clearly visible. Repeat the calibration if the table camera moves.

If collection times out, check the diagnostic for the missing tag, camera stream, camera info, or wrist TF. Also check that both cameras use the same time base if their image timestamps cannot be paired. A failed run leaves any previous YAML intact, so check the terminal for the success message before using the file. The YAML is a standalone calibration record for later use.

### Test with a single wrist tag

With the wrist camera and robot TF running, hold a single ID 6 tag still in front of the stationary wrist camera. Use its measured outer side length in this command.

```bash
python3 tools/calibrate_table_camera.py --wrist-only-test --marker-size-m 0.150
```

The script prints the measured tag pose in the wrist camera's optical frame and a simulated table-camera pose in `base_link`. The simulation uses an 8 mm face separation with aligned tag centers and top edges, and a sample table observation with the virtual ID 7 tag facing the camera 0.65 m away. This test exercises tag detection, wrist TF at the image timestamp, and the transform calculation. It prints to the terminal and needs only the wrist camera.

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

The point cloud usually loses a held rocket because it is closer than the RealSense minimum depth. This is why the grasp check counts "not seen" as holding by default (`--unseen_result`), and why the slip check only triggers on a rocket seen outside the jaws.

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
