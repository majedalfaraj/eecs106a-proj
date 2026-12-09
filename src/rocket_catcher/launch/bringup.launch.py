# Merge of lab5/src/planning/launch/lab5_bringup.launch.py and
# lab7/src/visual_servoing/launch/lab7.launch.py: the same RealSense include (with lab 5's
# pointcloud.enable), the same MoveIt include (ur_moveit.launch.py, ur_type ur7e, launch_rviz),
# the static TF node, planning_scene_obstacles with our obstacles.yaml, the perception node, and the
# same global shutdown-on-any-exit handler. Changes:
#   * rgb_camera.color_profile is a launch argument (default = the lab 5 value 1920x1080x30; a lower
#     profile such as 640x480x30 may make the colored point cloud cheaper and faster, untested here);
#   * rocket_color (default pink, the real rocket) picks the HSV range: ~/rocket_profiles/<color>.yaml
#     (what hsv_tuner saves on this PC) if it exists, else config/rockets/<color>.yaml;
#   * use_fake_rocket:=true replaces the camera AND the perception node with fake_rocket.py
#     (for arm tests without a camera; without the camera rs_launch would exit and, through the
#     shutdown handler, take everything down);
#   * the lab 5 ik_planner node and lab 7 aruco include are not used here;
#   * catcher_rviz:=true opens RViz with config/catcher.rviz (robot, base_link + grasp_tcp, rocket points
#     and markers, /rocket_pose, /catcher/goal) instead of MoveIt's RViz. Default false = the lab RViz;
#   * tripod:=true adds the tripod camera: a second RealSense (namespace and name 'tripod'), a second
#     process_pointcloud (tripod_perception, outputs /tripod/..., in the tripod camera's own frame) and
#     calibrate_tripod, which finds the tripod's pose from the rocket itself (see calibrate_tripod.py).
#     With two cameras plugged in, each RealSense node must get its camera's serial number or both may
#     open the same one. No serial is written in this file (the lab PCs change): pass
#     tripod_serial:=<number on the tripod camera's sticker> or `export TRIPOD_SERIAL=<number>` once in
#     the shell; the wrist camera is then the other connected camera (found with rs-enumerate-devices or
#     pyrealsense2), or pass wrist_serial:=<number> as well.
# main.py is NOT launched here: run it in its own terminal (`ros2 run rocket_catcher main ...`), like lab 7.
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, EmitEvent,
                            OpaqueFunction, LogInfo, GroupAction)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression, EnvironmentVariable
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import re
import subprocess


def connected_serials():
    """Serial numbers of the connected RealSense cameras ([] if they cannot be listed)."""
    try:
        out = subprocess.run(['rs-enumerate-devices', '-s'], capture_output=True, text=True, timeout=10).stdout
        found = re.findall(r'\b(\d{9,14})\b', out)
        if found:
            return list(dict.fromkeys(found))
    except Exception:
        pass
    try:
        import pyrealsense2 as rs
        return [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    except Exception:
        return []


def profile_file(color, pkg_share):
    """~/rocket_profiles/<color>.yaml (saved by hsv_tuner on this PC) if it exists, else the package's."""
    paths = [os.path.expanduser(f'~/rocket_profiles/{color}.yaml'),
             os.path.join(pkg_share, 'config', 'rockets', f'{color}.yaml')]
    found = next((p for p in paths if os.path.isfile(p)), None)
    if found is None:
        raise RuntimeError(f'No rocket profile {color}.yaml in {paths}')
    return found


def camera_actions(context):
    """The RealSense include(s), the tripod perception and calibrate_tripod, with serial numbers when
    two cameras are used (OpaqueFunction: the serials are only known when the launch runs)."""
    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    if arg('use_fake_rocket') == 'true':
        return []
    pkg_share = get_package_share_directory('rocket_catcher')
    rs_launch = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
    tripod = arg('tripod') == 'true'
    wrist_serial, tripod_serial = arg('wrist_serial').lstrip('_'), arg('tripod_serial').lstrip('_')
    actions = []
    if not tripod and not wrist_serial:
        serials = connected_serials()
        if len(serials) != 1:
            raise RuntimeError('Pass wrist_serial:=<wrist serial> when one wrist device cannot be identified.')
        wrist_serial = serials[0]
    if not tripod:
        actions.append(LogInfo(msg=f'Wrist-only camera serial: {wrist_serial}'))
    if tripod:
        if not tripod_serial:
            raise RuntimeError(
                f'tripod:=true needs the tripod camera serial. Connected cameras: {connected_serials() or "unknown"}. '
                'Pass tripod_serial:=<the one on the tripod camera sticker> (or export TRIPOD_SERIAL=<it>).')
        if not wrist_serial:
            others = [s for s in connected_serials() if s != tripod_serial]
            if len(others) != 1:
                raise RuntimeError(f'Could not tell which camera is the wrist one (connected besides the tripod: '
                                   f'{others or "none found"}). Pass wrist_serial:=<number> as well.')
            wrist_serial = others[0]
        actions.append(LogInfo(msg=f'Cameras: wrist {wrist_serial}, tripod {tripod_serial}'))

    # Each rs_launch include sits in its own scoped GroupAction. rs_launch reads its arguments in an
    # OpaqueFunction that runs later, and without the scope the tripod include's arguments (namespace,
    # name, serial) leaked into the wrist one: both nodes opened the tripod camera and the wrist topics
    # never appeared (lab, 2026-12-07). realsense-ros's rs_multi_camera_launch.py scopes them the same way.
    # Wrist camera: same include as lab 5 (default namespace /camera/camera), plus the serial when given.
    wrist_args = {'camera_namespace': 'camera', 'camera_name': 'camera',
                  'pointcloud.enable': 'true', 'rgb_camera.color_profile': arg('color_profile')}
    if wrist_serial:
        wrist_args['serial_no'] = '_' + wrist_serial      # leading _ keeps it a string (realsense-ros docs)
    actions.append(GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(rs_launch),
                                                         launch_arguments=wrist_args.items())], scoped=True))
    # Wrist perception node (rocket instead of cube / tape), HSV range from the rocket profile
    wrist_profile = profile_file(arg('rocket_color'), pkg_share)
    actions.append(LogInfo(msg=f'Rocket colour profile: {wrist_profile}'))
    actions.append(Node(package='rocket_catcher', executable='process_pointcloud', name='process_pointcloud',
                        output='screen', parameters=[wrist_profile]))
    if not tripod:
        return actions

    profile = arg('tripod_profile')
    actions.append(GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(rs_launch), launch_arguments={
        'camera_namespace': 'tripod', 'camera_name': 'tripod', 'serial_no': '_' + tripod_serial,
        'pointcloud.enable': 'true', 'rgb_camera.color_profile': profile,
        'depth_module.depth_profile': profile}.items())], scoped=True))
    tripod_profile_file = profile_file(arg('tripod_color') or arg('rocket_color'), pkg_share)
    # In the tripod camera's optical frame: x right, y down, z forward (depth). ASSUMPTION: a box wide
    # enough for the tripod 1-2.5 m from the rocket; narrow it if other pink things are detected.
    actions.append(Node(
        package='rocket_catcher', executable='process_pointcloud', name='tripod_perception', output='screen',
        parameters=[tripod_profile_file,
                    {'cloud_topic': '/tripod/tripod/depth/color/points', 'topic_prefix': '/tripod',
                     'target_frame': '', 'min_x': -1.5, 'max_x': 1.5, 'min_y': -1.5, 'max_y': 1.5,
                     'min_z': 0.3, 'max_z': 3.0,
                     # /tripod/detection_image: what the tripod thinks is the rocket, drawn on its picture
                     'debug_image': True, 'image_topic': '/tripod/tripod/color/image_raw',
                     'camera_info_topic': '/tripod/tripod/color/camera_info'}]))
    # calibrate_tripod: the board calibration file (tools/calibrate_table_camera.py) if there is one, picked up
    # again whenever it changes; else self-calibration from the rocket
    actions.append(Node(package='rocket_catcher', executable='calibrate_tripod', name='calibrate_tripod',
                        output='screen',
                        parameters=[{'calibration_file': os.path.expanduser(arg('calibration_file'))}]))
    return actions


def generate_launch_description():
    # -------------------------
    # Declare args
    # -------------------------

    ur_type = LaunchConfiguration("ur_type", default="ur7e")
    launch_rviz = LaunchConfiguration("launch_rviz", default="true") # make false if you don't want rviz to launch when launching moveit
    color_profile = LaunchConfiguration("color_profile")
    rocket_color = LaunchConfiguration("rocket_color")
    use_fake_rocket = LaunchConfiguration("use_fake_rocket")
    fake_pattern = LaunchConfiguration("fake_pattern")
    catcher_rviz = LaunchConfiguration("catcher_rviz")

    declared_args = [
        DeclareLaunchArgument("ur_type", default_value="ur7e"),
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("color_profile", default_value="1920x1080x30",
                              description="RealSense rgb_camera.color_profile (lab 5 value; lower may be faster)"),
        DeclareLaunchArgument("rocket_color", default_value="pink",
                              description="rocket profile: ~/rocket_profiles/<rocket_color>.yaml, else config/rockets/"),
        DeclareLaunchArgument("use_fake_rocket", default_value="false",
                              description="true: no camera / perception, fake_rocket publishes /rocket_pose"),
        DeclareLaunchArgument("fake_pattern", default_value="still", description="still | sway | circle"),
        DeclareLaunchArgument("catcher_rviz", default_value="false",
                              description="true: RViz with config/catcher.rviz; false: MoveIt's RViz (as in the labs)"),
        DeclareLaunchArgument("tripod", default_value="false",
                              description="true: also start the tripod camera, its perception and calibrate_tripod"),
        DeclareLaunchArgument("tripod_serial", default_value=EnvironmentVariable("TRIPOD_SERIAL", default_value=""),
                              description="serial number of the tripod camera (default: $TRIPOD_SERIAL)"),
        DeclareLaunchArgument("wrist_serial", default_value=EnvironmentVariable("WRIST_SERIAL", default_value=""),
                              description="serial of the wrist camera (default: $WRIST_SERIAL, else the other camera)"),
        DeclareLaunchArgument("tripod_profile", default_value="848x480x30",
                              description="tripod color and depth profile (D435i native depth resolution)"),
        DeclareLaunchArgument("calibration_file", default_value="~/table_camera_calibration.yaml",
                              description="table camera pose from tools/calibrate_table_camera.py (reloaded when it changes)"),
        DeclareLaunchArgument("tripod_color", default_value="",
                              description="rocket profile for the tripod camera (default: rocket_color)"),
    ]

    pkg_share = get_package_share_directory('rocket_catcher')

    # -------------------------
    # Includes & Nodes
    # -------------------------
    # RealSense camera(s) + tripod nodes: camera_actions() above (same include as lab 5 for the wrist)
    cameras = OpaqueFunction(function=camera_actions)

    # Perception node(s): in camera_actions() (the profile path is only known when the launch runs)

    # Fake rocket instead of camera + perception
    fake_rocket_node = Node(
        package='rocket_catcher',
        executable='fake_rocket',
        name='fake_rocket',
        output='screen',
        parameters=[{'pattern': fake_pattern}],
        condition=IfCondition(use_fake_rocket),
    )

    # TF Broadcaster (wrist -> camera, wrist -> grasp_tcp)
    static_tf_node = Node(
        package='rocket_catcher',
        executable='tf',
        name='tf_node',
        output='screen'
    )

    # MoveIt include
    moveit_launch_file = os.path.join(
        get_package_share_directory("ur_moveit_config"),
        "launch",
        "ur_moveit.launch.py"
    )
    moveit_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(moveit_launch_file),
        launch_arguments={
            "ur_type": ur_type,
            # MoveIt's own RViz only when ours is off
            "launch_rviz": PythonExpression(["'false' if '", catcher_rviz, "' == 'true' else '", launch_rviz, "'"]),
        }.items(),
    )

    # RViz with the project's displays already added (config/catcher.rviz)
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='catcher_rviz',
        output='screen',     # RViz errors show in the bringup terminal
        arguments=['-d', os.path.join(pkg_share, 'config', 'catcher.rviz')],
        condition=IfCondition(PythonExpression(["'", catcher_rviz, "' == 'true' and '", launch_rviz, "' == 'true'"])),
    )

    # Add workstation and tool collision geometry to the MoveIt planning scene.
    planning_scene_obstacles_node = Node(
        package='rocket_catcher',
        executable='planning_scene_obstacles',
        name='planning_scene_obstacles',
        output='screen',
        parameters=[{'obstacles_config': os.path.join(pkg_share, 'config', 'obstacles.yaml')}],
    )

    # -------------------------
    # Global shutdown on any process exit
    # -------------------------
    shutdown_on_any_exit = RegisterEventHandler(
        OnProcessExit(
            on_exit=[EmitEvent(event=Shutdown(reason='A launched process exited'))]
        )
    )

    # -------------------------
    # LaunchDescription
    # -------------------------
    return LaunchDescription(declared_args + [

        # Actions
        cameras,
        fake_rocket_node,
        static_tf_node,
        moveit_launch,
        rviz_node,
        planning_scene_obstacles_node,

        # Global handler (keep at end)
        shutdown_on_any_exit,
    ])
