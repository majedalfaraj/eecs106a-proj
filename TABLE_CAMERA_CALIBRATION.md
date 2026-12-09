# Calibrate the table RealSense

Run this on the lab workstation with the robot arm stationary and the catcher stopped. The calibration script reads the two color streams and wrist TF, then saves the table camera pose in `base_link`.

**Use three terminals for calibration, or four with RViz.** Terminal 1 runs the UR driver. Terminal 2 runs both cameras and wrist TF. Terminal 3 runs calibration, then stays open as the TF publisher. Terminal 4 runs RViz. Reuse any of these already running. If you already have a calibration YAML and the table camera has stayed in place, go straight to [Step 6](#6-publish-the-calibration-and-view-camera-2-in-rviz).

Use the actual path to your `eecs106a-proj` clone in the commands below.

## 1. Prepare the board

- Mount two **DICT_5X5_250** tags back-to-back on a rigid board. **ID 6 faces the wrist camera** and **ID 7 faces the upward-looking table camera**. Keep a white margin around both tags.
- Measure each outer black square from edge to edge. Record the sizes in meters in ID 6, ID 7 order. The nominal size is 150 mm (`0.150` m). An 8-inch square is `0.2032` m.
- Measure the center of ID 7 relative to the center of ID 6, expressed in the ID 6 frame, and determine the rotation that maps ID 7 axes into ID 6 axes. On either printed face, viewed straight on, **+X** points right, **+Y** points up, and **+Z** points out of the paper. With aligned centers and top edges, a board with 8 mm between the printed faces has translation `0 0 -0.008` m and quaternion `0 1 0 0` in XYZW order.

If you need to print the tags, generate both images from a terminal with the Lab 7 workspace sourced. These commands create `marker_0006.png` and `marker_0007.png` in the current folder. Set the print scale for the size you want, then measure the printouts.

```bash
PYTHONNOUSERSITE=1 ros2 run ros2_aruco aruco_generate_marker --dictionary DICT_5X5_250 --id 6 --size 600
PYTHONNOUSERSITE=1 ros2 run ros2_aruco aruco_generate_marker --dictionary DICT_5X5_250 --id 7 --size 600
```

## 2. Terminal 1 · Start the UR driver

Use your station's Lab 7 startup procedure for the UR driver and the External Control program on the pendant. Leave the driver running. If the station requires the following communications step, run it in Terminal 3 with the Lab 7 workspace sourced. If it stays running, leave it there and open one more terminal for the calibration.

```bash
ros2 run ur7e_utils enable_comms
```

## 3. Terminal 2 · Build the project and start both cameras

From the lab workstation, list the cameras before starting bringup. Match the serial numbers in the output to the stickers on the wrist and table cameras.

```bash
rs-enumerate-devices -s
```

Pull the project updates. On a fresh clone, build once to create `install/`. If your station uses a separate lab workspace for ROS packages, source it after ROS Humble and before building.

```bash
cd ~/eecs106a-proj
git switch main
git pull --ff-only origin main
source /opt/ros/humble/setup.bash
if [ ! -f install/setup.bash ]; then
  colcon build --symlink-install
fi
```

Enter the serial number for each camera when prompted. The `tripod:=true` option starts the table camera. If wrist-only bringup is already running, stop that launch with **Ctrl-C** first. Keep the new launch running.

```bash
source install/setup.bash
export PYTHONNOUSERSITE=1
read -r -p "Wrist RealSense serial: " WRIST_CAMERA_SERIAL
read -r -p "Table RealSense serial: " TABLE_CAMERA_SERIAL
ros2 launch rocket_catcher bringup.launch.py launch_rviz:=false tripod:=true \
  wrist_serial:="$WRIST_CAMERA_SERIAL" tripod_serial:="$TABLE_CAMERA_SERIAL"
```

## 4. Terminal 3 · Check the streams and calibrate

```bash
cd ~/eecs106a-proj
source install/setup.bash
export PYTHONNOUSERSITE=1
ros2 topic list
ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame
```

Confirm these four topics are listed. Wait for `tf2_echo` to print the wrist camera pose in `base_link`, then press **Ctrl-C** to stop the display. The calibration command below prints the table camera pose after collecting both tags.

| Camera | Color image | CameraInfo |
| --- | --- | --- |
| Wrist | `/camera/camera/color/image_raw` | `/camera/camera/color/camera_info` |
| Table | `/tripod/tripod/color/image_raw` | `/tripod/tripod/color/camera_info` |

Hold the board still with all four corners of each tag visible to its camera. The board can be anywhere in the shared viewing area. Run the script and enter your measurements at the prompts.

```bash
/usr/bin/python3 tools/calibrate_table_camera.py --output ~/table_camera_calibration.yaml
```

At the prompts, give the outer black square size in meters (one shared size or ID 6 then ID 7), then the ID 7 center in ID 6 coordinates as `X Y Z`, then the rotation as `QX QY QZ QW`. With centers aligned back-to-back, enter `0 0 -t` for the center, replacing `-t` with the negative measured thickness in meters. For example, 2 mm between the printed faces is `0 0 -0.002`. If both printed top edges point toward the same physical edge of the board, enter `0 1 0 0` for the rotation.

For a command with all measurements specified, use the following form. The example uses an 8-inch ID 6 and 150 mm ID 7 with centered tags, aligned top edges, and an 8 mm face separation. Replace these values with your measurements.

```bash
/usr/bin/python3 tools/calibrate_table_camera.py \
  --output ~/table_camera_calibration.yaml \
  --marker-size-m 0.2032 0.150 \
  --tag6-from-tag7-xyz-m 0 0 -0.008 \
  --tag6-from-tag7-xyzw 0 1 0 0
```

The script uses each camera's own intrinsics and wrist TF at the wrist image timestamp. It collects 20 image pairs by default. The transform chain maps table camera points into `base_link`:

```text
T_base_from_table = T_base_from_wrist
                  @ T_wrist_from_ID6
                  @ T_ID6_from_ID7
                  @ inverse(T_table_from_ID7)
```

## 5. Review the result

After the script prints IDs 6 and 7, the sample count, and the output path, look for **Measured table-camera pose** in Terminal 3. It shows the table optical frame, XYZ position in meters, XYZW quaternion, and the 4×4 transform that maps table camera points into `base_link`. The last column of that matrix contains the position in meters.

To revisit the same pose and its sample spread, open the saved YAML.

```bash
cat ~/table_camera_calibration.yaml
```

Check that `parent_frame` is `base_link` and `child_frame` is the table color optical frame reported by its image header. The file includes translation in meters, quaternion in XYZW order, and the 4×4 transform. The spread fields report RMS and maximum variation about the mean pose in meters and degrees. Repeat with the board steady if the spread is large, and calibrate again if the table camera moves.

If the script times out, use its diagnostic to check tag visibility, each camera's image and `CameraInfo`, and wrist TF. If both tags are visible but no image pairs match, check whether the camera timestamps share a time base. If bringup reports no RealSense devices, check the cameras with `rs-enumerate-devices -s` before retrying. If a launch reports a NumPy/SciPy incompatibility, use the lab's system Python with `PYTHONNOUSERSITE=1` set in both the bringup and calibration terminals. A failed calibration leaves any previous YAML in place, so wait for the success message before using it.

## 6. Publish the calibration and view camera 2 in RViz

### Terminal 3 · Publish the TF frame

After a successful two-camera run, copy the entire line under **RViz command for the calibrated table camera** and run it in Terminal 3. It starts a static TF publisher and shows `Spinning until stopped`. Leave this terminal running while viewing the frame.

If you already have `~/table_camera_calibration.yaml`, use the saved pose directly. From the project root in Terminal 3, run:

```bash
source install/setup.bash
PYTHONNOUSERSITE=1 /usr/bin/python3 - <<'PY'
import os
from pathlib import Path
import yaml

pose = yaml.safe_load((Path.home() / "table_camera_calibration.yaml").read_text())
command = ["ros2", "run", "tf2_ros", "static_transform_publisher",
           "--frame-id", pose["parent_frame"],
           "--child-frame-id", "table_camera_calibrated_preview"]
values = pose["translation_xyz_m"] + pose["rotation_xyzw"]
for flag, value in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), values):
    command.extend([f"--{flag}", str(value)])
os.execvp(command[0], command)
PY
```

Both commands publish the pose as `table_camera_calibrated_preview` under `base_link`. The separate preview name lets it coexist with the RealSense frames. If the table camera moves, stop the publisher with **Ctrl-C**, run calibration again, and publish the new result.

### Terminal 4 · Open RViz and enable the frame

Use your existing RViz window or run the following from the project root.

```bash
source install/setup.bash
rviz2 -d src/rocket_catcher/config/catcher.rviz
```

1. In the **Displays** panel, set **Global Options → Fixed Frame** to `base_link`.
2. Expand **TF (base_link, grasp_tcp)**. If the TF display is missing, click **Add → TF**.
3. Expand **Frames** and check **`table_camera_calibrated_preview`**. Enable **Show Axes** and, if you want the label, **Show Names**.

The XYZ axes mark the calibrated position and orientation of camera 2. To see its live color feed too, click **Add → Image** and select `/tripod/tripod/color/image_raw`.

If the preview frame is missing, run this in another sourced terminal:

```bash
ros2 run tf2_ros tf2_echo base_link table_camera_calibrated_preview
```

If it prints a transform, check the RViz fixed frame and TF display settings. If the frame is unavailable, check that the publisher in Terminal 3 is still running.

## Optional test · One-sided ID 6 tag

This test exercises the wrist camera, timestamped wrist TF, and the transform math. Use the same terminal roles. If wrist color and TF are already running, reuse them. To start only the wrist camera, use this instead of the two-camera command in Terminal 2:

```bash
cd ~/eecs106a-proj
source install/setup.bash
export PYTHONNOUSERSITE=1
read -r -p "Wrist RealSense serial: " WRIST_CAMERA_SERIAL
ros2 launch rocket_catcher bringup.launch.py launch_rviz:=false wrist_serial:="$WRIST_CAMERA_SERIAL"
```

Hold ID 6 still in front of the wrist camera with all four corners visible. In Terminal 3, run the following. This example uses an 8-inch outer black square.

```bash
cd ~/eecs106a-proj
source install/setup.bash
export PYTHONNOUSERSITE=1
/usr/bin/python3 tools/calibrate_table_camera.py --wrist-only-test --marker-size-m 0.2032
```

The test prints the measured wrist-camera-from-ID-6 matrix and a simulated table pose in `base_link`. The simulated geometry uses an 8 mm face separation and a virtual ID 7 tag 0.65 m in front of the table camera.

### Show the optional test poses in RViz

At the end of the test, look for the two lines starting with `ros2 run tf2_ros static_transform_publisher`. Copy the command for the frame you want into a sourced terminal. Use a separate terminal for each publisher if you want both frames. Leave the publishers running while you use RViz.

| RViz frame | Pose shown |
| --- | --- |
| `wrist_tag_6_preview` | Measured ID 6 pose relative to the wrist camera from the first sample |
| `synthetic_table_color_optical_frame` | Simulated table camera pose in `base_link` |

Set **Fixed Frame** to `base_link` and enable the desired frame under **TF → Frames**. Use **Add → TF** if the display is missing. These commands show a static snapshot, so rerun the test and replace the publisher commands if you move the board or the camera.

### Show the live ID 6 frame in RViz

With wrist camera bringup running, open a separate terminal with the Lab 7 workspace sourced. Start its ArUco tracker. The Lab 7 tracker uses a 150 mm side length for ID 6.

```bash
PYTHONNOUSERSITE=1 ros2 launch ros2_aruco aruco_recognition.launch.py
```

Hold the 150 mm ID 6 tag in the wrist camera's view. The tracker publishes `ar_marker_6` under `camera_color_optical_frame`. To verify the frame from another sourced terminal, run:

```bash
ros2 run tf2_ros tf2_echo camera_color_optical_frame ar_marker_6
```

In RViz, set **Fixed Frame** to `base_link` and expand **TF → Frames → ar_marker_6** to enable its axes. If there is no TF display, add one with **Add → TF**. Leave the tracker running while you view the tag.
