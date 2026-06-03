"""
ar_mapper.launch.py — Launch file for the ar_mapper node.

Usage:
    ros2 launch ar_slam ar_mapper.launch.py
    ros2 launch ar_slam ar_mapper.launch.py recording:=/path/to/file.r3d freq_hz:=2.0
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = get_package_share_directory("ar_slam")
    default_config = os.path.join(pkg_share, "config", "ar_mapper.yaml")

    # Overridable CLI arguments
    config_arg = DeclareLaunchArgument(
        "config",
        default_value=default_config,
        description="Path to the ar_mapper parameter YAML file")

    recording_arg = DeclareLaunchArgument(
        "recording",
        default_value="",
        description="Path to the .r3d file (or pre-extracted directory) "
                    "(overrides the value in the YAML if non-empty)")

    freq_arg = DeclareLaunchArgument(
        "freq_hz",
        default_value="1.0",
        description="Detection sampling rate (Hz)")

    csv_arg = DeclareLaunchArgument(
        "markers_csv_out",
        default_value="markers_optimized.csv",
        description="Output path for the landmark map CSV")

    rviz_arg = DeclareLaunchArgument(
        "rviz",
        default_value="true",
        description="Launch RViz2 for visualisation")

    ar_mapper_node = Node(
        package    = "ar_slam",
        executable = "ar_mapper",
        name       = "ar_mapper",
        output     = "screen",
        parameters = [
            LaunchConfiguration("config"),
            # Note: "recording" is NOT overridden here — it must be set in the
            # YAML (config/ar_mapper.yaml).  Passing it as a launch arg would
            # override the YAML value with an empty string when not supplied.
            {
                "freq_hz":         LaunchConfiguration("freq_hz"),
                "markers_csv_out": LaunchConfiguration("markers_csv_out"),
            },
        ],
    )

    rviz_config = os.path.join(pkg_share, "rviz", "ar_mapper.rviz")
    rviz_node = Node(
        package    = "rviz2",
        executable = "rviz2",
        name       = "rviz2_mapper",
        arguments  = ["-d", rviz_config],
        condition  = IfCondition(LaunchConfiguration("rviz")),
    )

    return LaunchDescription([
        config_arg,
        recording_arg,
        freq_arg,
        csv_arg,
        rviz_arg,
        ar_mapper_node,
        rviz_node,
    ])
