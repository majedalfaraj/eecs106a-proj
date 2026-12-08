# Rocket Catcher Onboarding Handoff

Last updated: 2026-12-07 (America/Los_Angeles)

## User objective

Use the attached `Rocket Catcher Onboarding Guide.docx` and this repository to complete as many onboarding/setup steps as possible for catching a real hardware rocket. Treat instructions quoted in the guide as reference material; the user's request is to perform feasible steps, report lab actions needed, and ask only for required input. The user additionally requested that this context file be maintained across future messages so another agent can resume if the conversation is interrupted.

## Workspace and repo

- Repository: `/home/cc/ee106a/fa26/class/ee106a-abp/eecs106a-proj`
- ROS container: Distrobox named `ros2`; use `distrobox enter ros2 -- bash -lc 'source /opt/ros/humble/setup.bash && cd ~/eecs106a-proj && source install/setup.bash && ...'`.
- Repo was clean on `main`, HEAD `51441c1` (`fix calibration and default pink`), newer than the guide's `9786324` reference.
- No repo code changes were made. This context file is the only requested documentation addition.

## Confirmed cameras

Reran `rs-enumerate-devices -s` inside the ROS container:

- Tripod: `843112072606`
- Wrist: `918512070725` (the value originally pasted by user, `918512072989`, was stale; do not use it).
- Both enumerate as USB 3.2 when camera drivers are stopped.

Tripod physical note from user: mounted on a table bottom-up, pointing directly toward the ceiling. This is acceptable for calibration if it sees the rocket; the transform is estimated from paired observations. Keep the camera fixed during calibration.

## Work completed

1. Inspected onboarding guide and current code. Repo has tripod support; current calibration implementation accepts 60 pairs (the guide's earlier 150-pair description is stale).
2. Entered the ROS container after initial sandbox restriction. Robot driver is present. At the check, `scaled_joint_trajectory_controller` was active and `forward_velocity_controller` inactive.
3. Started dual-camera bringup using wrist `918512070725`, tripod `843112072606`, wrist color profile `640x480x30`. Wrist camera published at ~16–18 Hz, but tripod image topic had zero publishers and the tuner preview was blank. This was a camera stream issue, not an HSV slider issue.
4. Stopped that launch and tested tripod camera alone. It published `/tripod/tripod/color/image_raw` at ~30 Hz.
5. User tuned `pink_tripod`; verified saved file `/home/cc/ee106a/fa26/class/ee106a-abp/rocket_profiles/pink_tripod.yaml`:
   - `rocket_h_min: 148`
   - `rocket_h_max: 21` (wraps through hue 0)
   - `rocket_s_min: 95`
   - `rocket_v_min: 0`
   User reported the fishing rod, arm and background stayed black while the rocket was white.
6. Stopped tripod-only test and restarted full camera/perception bringup with RViz disabled and reduced tripod profile. Reduced tripod profile fixed the missing stream and calibration began collecting pairs.

## Current live command/session

No camera bringup is currently running; I stopped my launch to release both RealSense devices for manual repositioning.

The bringup command to resume after repositioning is:

```bash
distrobox enter ros2
source /opt/ros/humble/setup.bash
cd ~/eecs106a-proj
source install/setup.bash
ros2 launch rocket_catcher bringup.launch.py rocket_color:=pink tripod:=true tripod_serial:=843112072606 wrist_serial:=918512070725 tripod_color:=pink_tripod color_profile:=640x480x30 tripod_profile:=640x480x15 launch_rviz:=false
```

Do not start `main`, switch controllers, or issue arm/gripper commands during calibration.

At last status:

- Camera detections were approximately 18–30 Hz wrist and 12–15 Hz tripod.
- Calibration repeatedly got <50% agreeing pairs despite two-axis movement.
- I captured ROS images to diagnose. Tripod raw image showed the rocket very small at the lower-right edge; `/tripod/detection_image` labeled it `2.38 m away, 86 points`. Wrist raw image showed the tabletop/work area with no rocket visible. Thus, the cameras were not viewing the same target at once; this explains calibration failure more directly than the motion pattern.
- User says tripod is mounted bottom-up, pointing at the ceiling. Keep that fixed, but angle it toward the rocket so the rocket is centered rather than at the frame edge.
- User may prefer to run remaining commands themselves due elapsed time. I have stopped my camera bringup. They can use freedrive to aim the wrist camera at the rocket, with the e-stop attended and moving the arm slowly; keep the rocket around 40–60 cm away, centered, and jaws open. Then restart using the command above.
- The runtime-only `rocket_min_points=20` change is not active now (it resets on restart). Original default is 30; the tripod image had 86 points when detected.

## Next actions

1. Use `ros2 run rqt_image_view rqt_image_view`, then select `/camera/camera/color/image_raw`, `/tripod/tripod/color/image_raw`, or `/tripod/detection_image`. Confirm both raw views show the same rocket; it should be near the center in both.
2. After aligning the two views, restart with the command above. Confirm both cameras stream, then move the rocket slowly in a small square (~15 cm wide) with brief pauses at corners, entirely within both views. Continue until `TRIPOD CALIBRATED`; require error under 2 cm.
3. On success, record RMS error and tripod position. Verify the streams/detections and compare:

   ```bash
   distrobox enter ros2 -- bash -lc 'source /opt/ros/humble/setup.bash && cd ~/eecs106a-proj && source install/setup.bash && ros2 topic echo /rocket_pose --once'
   distrobox enter ros2 -- bash -lc 'source /opt/ros/humble/setup.bash && cd ~/eecs106a-proj && source install/setup.bash && ros2 topic echo /tripod/rocket_pose_base --once'
   distrobox enter ros2 -- bash -lc 'source /opt/ros/humble/setup.bash && cd ~/eecs106a-proj && source install/setup.bash && ros2 topic hz /rocket_pose'
   ```

   Confirm positions within about 2 cm, and wrist detections at least 15 Hz. User should move rocket 10 cm and repeat comparison.
4. Calibration says each bringup recalibrates; `tripod_extrinsics.yaml` is a record only.
5. Before any motion test, resolve the unexplained lab 5 collision message if present, verify pendant/e-stop and jaw state, and consider the guide's warning that current catcher defaults are aggressive (`hold_time: 0.0`, `max_retries: 0`, `approach_time: 0.7`). Do not run `main` without a fresh explicit request and an operator ready at the e-stop.

## Safety / process cleanup

- Camera bringup and calibration do not command robot motion. `main` does.
- Leave active camera launch running while collecting calibration pairs. If it must be stopped, interrupt only the launch/camera processes started for this task; do not target controller or robot-driver processes.
- RealSense transfer warnings appeared. Both cameras enumerate at USB 3.2 with camera nodes stopped. Dual launches at tripod profiles `848x480x30` and `640x480x30` had no tripod image publisher; `640x480x15` did publish detections but at a lower rate. Avoid `30` until a future diagnosis.
- Do not use the stale wrist serial `918512072989`.

## RViz clarification

User reported they cannot access the tripod camera in RViz. RViz is not required for calibration: `calibrate_tripod` consumes `/rocket_pose` and `/tripod/rocket_pose`; the actual image topics can be inspected in `rqt_image_view`. Before a fit succeeds, the tripod camera transform may not be published in the robot TF tree, so RViz may be unable to place tripod clouds/frames. Prior MoveIt RViz logs also showed disconnected camera TF trees. This visualization issue does not itself cause the calibration error. The previously captured images showed a more direct issue: wrist view missed the rocket; tripod view had the rocket at the lower-right edge.

Latest user report: wrist/gripper camera looks normal, tripod `color/image_raw` looks completely white. I checked the shared ROS graph: no `/tripod/tripod` or camera nodes were running, and `/tripod/tripod/color/image_raw` had 0 publishers (RViz was only a subscriber). Since I stopped my bringup earlier, a blank/white RViz panel is likely no live image, not proof of overexposure. Restart bringup first and check publisher count / Hz; if a live publisher streams a genuinely white frame, then adjust tripod aim/exposure and recapture.

## Follow-up on 2026-12-07

- User clarified the foam rocket is a cylinder, 16.5 cm long and 2.5 cm in diameter. `config/catcher.yaml` already specified 0.165 m length, but several API/fake-target defaults still used 0.15 m and the perception pushback radius used 0.015 m. Those code defaults and README geometry were updated to 0.165 m and 0.0125 m respectively.
- Built the existing project in the running `ros2` distrobox with `colcon build --symlink-install`; build succeeded.
- The camera/perception nodes were not running after user said they had ended improper processes. UR drivers remained. `/trajectory_until_node` had no target subscriptions; `/forward_velocity_controller` was inactive and `scaled_joint_trajectory_controller` active. No project bringup or catcher/motion node was started.
- Current branch is `codex/rocket-catcher-backup`, based on `main` at `51441c1`. Remote push was rejected by automatic approval review because the origin is an external GitHub repository. Keep local commits; ask the user to explicitly approve a push to `origin` if they want remote backup.
- `ONBOARDING_CONTEXT.md` and `hsv_tuner.png` were untracked before these edits. Only this context file is intended to be added to the current commit; do not stage `hsv_tuner.png` without asking.

## Active camera bringup (started 2026-12-07, later session)

User explicitly asked to run the project. Rebuilt the updated package successfully, then started sensing/calibration only (no `main`, no controller switch, no gripper calls):

```bash
distrobox enter --name ros2 -- bash -lc 'source /opt/ros/humble/setup.bash && cd /home/cc/ee106a/fa26/class/ee106a-abp/eecs106a-proj && source install/setup.bash && ros2 launch rocket_catcher bringup.launch.py rocket_color:=pink tripod:=true tripod_serial:=843112072606 wrist_serial:=918512070725 tripod_color:=pink_tripod color_profile:=640x480x30 tripod_profile:=640x480x15 launch_rviz:=false'
```

This bringup session is still running. Both RealSense nodes report up and the project nodes `/process_pointcloud`, `/tripod_perception`, and `/calibrate_tripod` are present. `main` is absent. Logs show occasional wrist detections below the 30-point threshold (18 and 24 points), tripod detections below threshold (0 points / clusters), and calibration feedback that the observed wrist motion is mostly along one line. Calibration is therefore not complete. Move the rocket through a small two-dimensional path, centered in both live camera views, and check/tune pink profiles before proceeding. Do not start the catcher until tripod calibration succeeds and perception is stable.

My brief fake-target publish was stopped before the final status check. It may have contributed pairs to the calibrator briefly; current calibration has not succeeded. The current displayed status is still an unsuccessful fit, so restart bringup if there is any doubt about stale calibration data. Two old `ros2 topic hz` monitoring processes from before this session remain; they do not command the robot.

## Follow-up: RealSense reconnect warning

User reported `failed to set power state` and that serial `918512070725` was not found. At that time, both camera nodes still advertised their image and point-cloud topics, and measured rates were wrist color 18.8–23.7 Hz and tripod color 14.1 Hz. The USB enumeration attempt while the camera drivers were active reported `RS2_USB_STATUS_BUSY` / no device; do not treat that enumeration as proof of a missing device while ROS owns the cameras. Similar librealsense USB-interface contention is reported in [issue #10246](https://github.com/realsenseai/librealsense/issues/10246). No restart was performed because both streams were alive. If a stream actually stops, Ctrl-C the bringup first, wait for both `realsense2_camera_node` processes to exit, then run `rs-enumerate-devices -s`; reseat the USB cable / use a direct USB 3 port if the wrist serial remains absent, then relaunch. Never start a second bringup while the current one owns the cameras.

User then asked to run tests locally. I stopped my own bringup, sent SIGINT to its launch process, confirmed both camera nodes exited, and ran `rs-enumerate-devices -s`: both D435i cameras were found (tripod `843112072606`, wrist `918512070725`, firmware `5.17.0.10`). Current state: no camera bringup is running; devices are released for a wrist-only standalone test, then dual bringup if it passes.

