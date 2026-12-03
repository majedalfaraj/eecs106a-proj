"""Camera + detector + estimator only (no arm motion). Use it to tune HSV and record bags:

    ros2 launch rocket_catcher perception_only.launch.py
    ros2 run rocket_catcher hsv_tuner --ros-args -p profile_name:=orange
    ros2 bag record /catcher/rocket/measurement /catcher/rocket/state /tf /tf_static

With the camera held by hand (not on the arm), set use_static_frames:=false and publish a
static base_link -> camera_color_optical_frame yourself so the detector has a TF.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = 'rocket_catcher'


def cfg(name):
    return os.path.join(get_package_share_directory(PKG), 'config', name)


def generate_launch_description():
    profile = LaunchConfiguration('rocket_profile')
    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        launch_arguments={
            'align_depth.enable': 'true',
            # static_frames (or you, with use_static_frames:=false) publishes the parent of
            # camera_color_optical_frame; the driver's own camera_link tree would give it a
            # second parent and TF would flip between the two.
            'publish_tf': 'false',
            'rgb_camera.color_profile': LaunchConfiguration('color_profile'),
            'depth_module.depth_profile': LaunchConfiguration('depth_profile'),
        }.items(),
    )
    return LaunchDescription([
        DeclareLaunchArgument('rocket_profile', default_value='orange'),
        DeclareLaunchArgument('use_static_frames', default_value='true'),
        DeclareLaunchArgument('color_profile', default_value='640x480x30'),
        DeclareLaunchArgument('depth_profile', default_value='640x480x30'),
        realsense,
        Node(package=PKG, executable='static_frames', name='static_frames', output='screen',
             parameters=[cfg('robot.yaml')], condition=IfCondition(LaunchConfiguration('use_static_frames'))),
        Node(package=PKG, executable='rocket_detector', name='rocket_detector', output='screen',
             parameters=[cfg('robot.yaml'), cfg('rocket_detector.yaml'), {'rocket_profile': profile}]),
        Node(package=PKG, executable='rocket_estimator', name='rocket_estimator', output='screen',
             parameters=[cfg('robot.yaml'), cfg('rocket_estimator.yaml')]),
    ])
