"""
ar_localizer.launch.py — Launch file for the ar_localizer node.

Usage:
    ros2 launch ar_slam ar_localizer.launch.py
    ros2 launch ar_slam ar_localizer.launch.py \
        landmark_csv:=/path/to/markers_optimized.csv \
        image_topic:=/arducam/image \
        odom_topic:=/odom
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("ar_slam")
    pkg_src_config = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        "config")
    default_config = os.path.join(pkg_src_config, "ar_localizer.yaml")

    # ── CLI arguments ─────────────────────────────────────────────────────
    config_arg = DeclareLaunchArgument(
        "config",
        default_value=default_config,
        description="Path to the ar_localizer parameter YAML file")

    csv_arg = DeclareLaunchArgument(
        "landmark_csv",
        default_value="/d2slam_ws/src/ar_slam/config/markers_optimized.csv",
        description="Path to the landmark map CSV produced by ar_mapper")

    image_arg = DeclareLaunchArgument(
        "image_topic",
        default_value="/arducam/image",
        description="Combined quadcam CompressedImage topic")

    odom_arg = DeclareLaunchArgument(
        "odom_topic",
        default_value="/odom",
        description="Odometry topic (nav_msgs/Odometry)")

    map_frame_arg = DeclareLaunchArgument(
        "map_frame",
        default_value="map",
        description="Global fixed frame name")

    odom_frame_arg = DeclareLaunchArgument(
        "odom_frame",
        default_value="odom",
        description="Odometry frame name")

    optimizer_arg = DeclareLaunchArgument(
        "optimizer",
        default_value="isam2",
        description="Pose-graph optimizer: 'isam2' or 'sliding_window'")

    # ── Nodes ─────────────────────────────────────────────────────────────
    ar_localizer_node = Node(
        package    = "ar_slam",
        executable = "ar_localizer",
        name       = "ar_localizer",
        output     = "screen",
        parameters = [
            LaunchConfiguration("config"),
            {
                "landmark_csv":  LaunchConfiguration("landmark_csv"),
                "optimizer":     LaunchConfiguration("optimizer"),
                "frames.map":    LaunchConfiguration("map_frame"),
                "frames.odom":   LaunchConfiguration("odom_frame"),
            },
        ],
        remappings = [
            # Remap if your topics differ from the defaults
            # ("/arducam/image", "/my_cam/image"),
        ],
    )

    rviz_config = os.path.join(pkg_share, "rviz", "ar_localizer.rviz")
    rviz_node = Node(
        package    = "rviz2",
        executable = "rviz2",
        name       = "rviz2_localizer",
        arguments  = ["-d", rviz_config] if os.path.exists(rviz_config) else [],
    )

    return LaunchDescription([
        config_arg,
        csv_arg,
        image_arg,
        odom_arg,
        map_frame_arg,
        odom_frame_arg,
        optimizer_arg,
        ar_localizer_node,
        rviz_node,
    ])
