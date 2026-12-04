# HSV calibration from labelled photos

`hsv_calibrate.py` is a standalone helper that finds the rocket's HSV range from photos instead of sliders.

- It does not import or change anything in `src/rocket_catcher`; the `hsv_tuner` there is untouched.
- It needs only `numpy`, `opencv-python` and `pyyaml`. ROS is used only by `capture --topic`.
- Its output uses the same four numbers and yaml format as `process_pointcloud`, so you can still fine-tune the result with `hsv_tuner` afterwards.

## Why

Sliders tune one image at a time, under one lighting. This tool takes labelled photos from several lightings plus background-only shots. It then picks the range that keeps the most rocket pixels while letting the fewest background pixels through, across all of them at once. It also shows which photo and which background object is causing the artefacts.

## Steps

```bash
cd ~/eecs106a-proj/tools/hsv_calibrate

# 1. capture: space saves a frame, q quits
python3 hsv_calibrate.py capture --out ~/rocket_shots/orange --topic /camera/camera/color/image_raw   # ROS sourced, camera running
python3 hsv_calibrate.py capture --out ~/rocket_shots/orange --camera 0                               # or any OpenCV camera

# 2. label: drag a box around the rocket, Enter/Space confirms each box, Esc moves to the next image
python3 hsv_calibrate.py label --images ~/rocket_shots/orange

# 3. fit: prints the range, per-photo scores, a profile yaml and `ros2 param set` lines
python3 hsv_calibrate.py fit --images ~/rocket_shots/orange --color orange

# 4. check: score the values you found by hand, or any profile, on the same photos
python3 hsv_calibrate.py check --images ~/rocket_shots/orange --h_min 5 --h_max 22 --s_min 120 --v_min 80
```

### Capture

Take 10-20 shots from the wrist RealSense, the camera the robot will actually use. Vary:

- the lighting: room lights on and off, the window side, shadow on the rocket;
- the distance and angle, and the rocket's side;
- the background: put the things that cause artefacts in the frame on purpose.

Also take 3-5 shots with **no rocket at all**. Label them with no box, and every pixel counts as background.

### Label

Boxes can be loose. Inside each box the tool keeps only the pixels near the box's dominant color.

### Fit options

- `--beta`: below 1 (the default is 0.5) prefers fewer background pixels; above 1 prefers keeping more of the rocket.
- `--min_sat` (default 40): the lowest saturation threshold the search considers.

### Output

Overlays go to `<images>/hsv_calibrate_out/` (`fit`) or `<images>/hsv_check_out/` (`check`):

- green: rocket pixels kept
- blue: rocket pixels missed
- red: background let through

The "largest bg blob" column matters most. `process_pointcloud` needs `rocket_min_points` and clusters its points, so scattered single pixels are mostly harmless. A big red blob is a real false rocket.

### Use the result

- Copy `hsv_calibrate_out/<color>.yaml` to `src/rocket_catcher/config/rockets/<color>.yaml` and rebuild, or
- paste the printed `ros2 param set` lines while bringup runs.

## If artefacts remain

If no HSV range can separate the rocket from something in the background, the something has the same color. Then:

- remove or cover that object;
- or tighten `process_pointcloud`'s box filter (`min_x` ... `max_z`) so that area is outside it. The color filter and the box filter work together.

## Tests

```bash
python3 -m pytest -q tools/hsv_calibrate
```

The tests use synthetic scenes covering dim lighting, near-color clutter and the red hue wrap.
