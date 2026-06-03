from setuptools import find_packages, setup
import os
from glob import glob

package_name = "ar_slam"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"),
         glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"),
         glob("launch/*.py")),
        (os.path.join("share", package_name, "rviz"),
         glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="ArUco/AprilTag SLAM – offline mapper + online localizer",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "ar_mapper    = ar_slam.nodes.ar_mapper_node:main",
            "ar_localizer = ar_slam.nodes.ar_localizer_node:main",
        ],
    },
)
