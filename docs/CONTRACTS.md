# Rocket Catcher: implementation contracts

Read this before writing a module. The full design (math, state machine, rationale) is the
"Rocket Catcher: code architecture plan" doc: https://claude.ai/artifact/Nb8sUg7MEoPviBUozvyrjx

## Layout
```
src/catcher_interfaces/   messages (RocketMeasurement, RocketState, GripperReference, Readiness, CatcherMode)
src/catcher_kinematics/   plain-Python kinematics, no ROS (se3.py, robot.py, profiles.py) - tested
src/rocket_catcher/
  rocket_catcher/topics.py      every topic / service / frame name (import, never retype strings)
  rocket_catcher/ros_utils.py   ROS<->numpy helpers (stamp_to_sec, pose_to_g, g_to_pose, lookup_g, MODE_QOS, ...)
  rocket_catcher/<node>.py      thin ROS node (rclpy): params, pubs/subs, timers -> calls the core
  rocket_catcher/<node>_core.py pure Python + numpy (+ cv2 for perception). NO rclpy / ROS msg imports.
  test/test_<node>.py           pytest tests that import only *_core.py (run without ROS)
  config/robot.yaml             shared params for every node (/** wildcard) - frames, rocket size, workspace, camera
  config/<node>.yaml            that node's own params, top key = node name, e.g. `rocket_estimator: ros__parameters: ...`
  launch/                       written last by the integrator
```

## Conventions
- ROS 2 Humble, Python 3, numpy. Node class names CamelCase, node names = executable names in setup.py.
- Twists / spatial velocities are 6-vectors `[v; w]` (linear first), spatial convention `v_s = pdot - w x p` (Lab 7).
- All rocket / reference quantities are in `base_link`. Rocket axis = unit vector tail -> nose, pointing up (z >= 0).
- The controlled frame is `grasp_tcp` (static child of `wrist_3_link`, published by `static_frames`).
- Joint order everywhere: `catcher_kinematics.UR7E_JOINT_NAMES`. Reorder `/joint_states` with `order_joint_state`.
- Mode: subscribe to `topics.MODE` with `ros_utils.MODE_QOS`; the string in `msg.state` is one of `topics.STATES`.
- Time: use message stamps (`stamp_to_sec`) for data, `self.get_clock().now()` for "now". Cores take time as a float argument
  (never call time.time() inside a core) so tests can drive time.
- Parameters: declare every tunable with a default equal to the value in your config yaml. Mark guesses `# starting value`.
- Shared params (robot.yaml) a node uses must be declared by that node with the same default as robot.yaml.
- Logging: `self.get_logger().info/warn` on state changes only, never every tick.
- Every node: `main()` with try/except KeyboardInterrupt, destroy_node, rclpy.try_shutdown().

## Rules for agents
- Only create/edit the files you were assigned. If you need a change in a shared file
  (msgs, topics.py, ros_utils.py, catcher_kinematics, setup.py, robot.yaml) do NOT edit it: describe it in your final report.
- Never run git (no add/commit/push/branch/stash).
- Tests: `cd /tmp/claude-0/ws/src/rocket_catcher && python3 -m pytest -q test/test_<yours>.py`. They must pass.
  Also `python3 -m py_compile rocket_catcher/<yours>.py`. ROS is not installed here, so node files can't be run.
