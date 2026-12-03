"""Full Rocket Catcher bringup (everything except the supervisor, which needs its own terminal for keys).

    ros2 launch rocket_catcher catcher.launch.py                         # real camera + real rocket
    ros2 launch rocket_catcher catcher.launch.py use_fake_rocket:=true   # no camera: fake RocketState (arm test)
    ros2 run rocket_catcher catch_supervisor --ros-args \
        --params-file $(ros2 pkg prefix rocket_catcher)/share/rocket_catcher/config/robot.yaml \
        --params-file $(ros2 pkg prefix rocket_catcher)/share/rocket_catcher/config/catch_supervisor.yaml

The UR driver (ur_robot_driver) must already be running, as in the labs.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = 'rocket_catcher'


def cfg(name):
    return os.path.join(get_package_share_directory(PKG), 'config', name)


def node(executable, condition=None, extra_params=None):
    params = [cfg('robot.yaml')]
    own = cfg(f'{executable}.yaml')
    if os.path.exists(own):
        params.append(own)
    params += extra_params or []
    return Node(package=PKG, executable=executable, name=executable, output='screen',
                parameters=params, condition=condition)


def generate_launch_description():
    use_fake = LaunchConfiguration('use_fake_rocket')
    use_camera = LaunchConfiguration('use_realsense')
    run_supervisor = LaunchConfiguration('run_supervisor')
    profile = LaunchConfiguration('rocket_profile')
    color_profile = LaunchConfiguration('color_profile')
    depth_profile = LaunchConfiguration('depth_profile')

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        launch_arguments={
            'align_depth.enable': 'true',
            # static_frames (or you, with use_static_frames:=false) publishes the parent of
            # camera_color_optical_frame; the driver's own camera_link tree would give it a
            # second parent and TF would flip between the two.
            'publish_tf': 'false',
            # PLACEHOLDER resolution: must match camera_width/height/fps in robot.yaml.
            'rgb_camera.color_profile': color_profile,
            'depth_module.depth_profile': depth_profile,
        }.items(),
        condition=IfCondition(use_camera),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_fake_rocket', default_value='false',
                              description='true: fake_rocket publishes RocketState; no detector/estimator'),
        DeclareLaunchArgument('use_realsense', default_value='true'),
        DeclareLaunchArgument('run_supervisor', default_value='false',
                              description='true: run the supervisor here (no keyboard; use /catcher/operator)'),
        DeclareLaunchArgument('rocket_profile', default_value='orange'),
        DeclareLaunchArgument('color_profile', default_value='640x480x30'),
        DeclareLaunchArgument('depth_profile', default_value='640x480x30'),

        realsense,
        node('static_frames'),

        # Sense: real perception, or the fake rocket for arm-only tests
        Node(package=PKG, executable='rocket_detector', name='rocket_detector', output='screen',
             parameters=[cfg('robot.yaml'), cfg('rocket_detector.yaml'), {'rocket_profile': profile}],
             condition=UnlessCondition(use_fake)),
        node('rocket_estimator', condition=UnlessCondition(use_fake)),
        node('fake_rocket', condition=IfCondition(use_fake)),

        # Plan + act
        node('grasp_reference'),
        node('readiness_monitor'),
        node('tracking_controller'),
        node('safety_filter'),
        node('gripper_manager'),
        node('catch_supervisor', condition=IfCondition(run_supervisor)),
    ])
