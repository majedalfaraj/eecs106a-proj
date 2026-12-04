# Merge of lab5/src/planning/launch/lab5_bringup.launch.py and
# lab7/src/visual_servoing/launch/lab7.launch.py: the same RealSense include (with lab 5's
# pointcloud.enable), the same MoveIt include (ur_moveit.launch.py, ur_type ur7e, launch_rviz),
# the static TF node, planning_scene_obstacles with our obstacles.yaml, the perception node, and the
# same global shutdown-on-any-exit handler. Changes:
#   * rgb_camera.color_profile is a launch argument (default = the lab 5 value 1920x1080x30; a lower
#     profile such as 640x480x30 may make the colored point cloud cheaper and faster, untested here);
#   * rocket_color picks config/rockets/<color>.yaml for the perception node's HSV range;
#   * use_fake_rocket:=true replaces the camera AND the perception node with fake_rocket.py
#     (for arm tests without a camera; without the camera rs_launch would exit and, through the
#     shutdown handler, take everything down);
#   * the lab 5 ik_planner node and lab 7 aruco include are not used here;
#   * catcher_rviz:=true opens RViz with config/catcher.rviz (robot, base_link + grasp_tcp, rocket points
#     and markers, /rocket_pose, /catcher/goal) instead of MoveIt's RViz. Default false = the lab RViz.
# main.py is NOT launched here: run it in its own terminal (`ros2 run rocket_catcher main ...`), like lab 7.
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, EmitEvent
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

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
        DeclareLaunchArgument("rocket_color", default_value="orange",
                              description="loads config/rockets/<rocket_color>.yaml into process_pointcloud"),
        DeclareLaunchArgument("use_fake_rocket", default_value="false",
                              description="true: no camera / perception, fake_rocket publishes /rocket_pose"),
        DeclareLaunchArgument("fake_pattern", default_value="still", description="still | sway | circle"),
        DeclareLaunchArgument("catcher_rviz", default_value="false",
                              description="true: RViz with config/catcher.rviz; false: MoveIt's RViz (as in the labs)"),
    ]

    pkg_share = get_package_share_directory('rocket_catcher')

    # -------------------------
    # Includes & Nodes
    # -------------------------
    # RealSense (include rs_launch.py)
    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('realsense2_camera'),
                'launch',
                'rs_launch.py'
            )
        ),
        launch_arguments={
            'pointcloud.enable': 'true',
            'rgb_camera.color_profile': color_profile,
        }.items(),
        condition=UnlessCondition(use_fake_rocket),
    )

    # Perception node (rocket instead of cube / tape)
    perception_node = Node(
        package='rocket_catcher',
        executable='process_pointcloud',
        name='process_pointcloud',
        output='screen',
        # <pkg_share>/config/rockets/<rocket_color>.yaml. A list of text + substitutions is concatenated
        # into one parameter-file path by launch_ros on every Humble release. (A nested list inside
        # PathJoinSubstitution only works from launch 1.0.9, June 2025; older Humble installs raise TypeError.)
        parameters=[[os.path.join(pkg_share, 'config', 'rockets', ''), rocket_color, '.yaml']],
        condition=UnlessCondition(use_fake_rocket),
    )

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
        realsense_launch,
        perception_node,
        fake_rocket_node,
        static_tf_node,
        moveit_launch,
        rviz_node,
        planning_scene_obstacles_node,

        # Global handler (keep at end)
        shutdown_on_any_exit,
    ])
