import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node


def generate_launch_description():

    navigen_sim_dir = get_package_share_directory('navigen_sim')

    model_path = os.path.join(
        navigen_sim_dir,
        'models',
        'navigen_rover',
        'model.sdf'
    )

    gazebo_launch = os.path.join(
        get_package_share_directory('gazebo_ros'),
        'launch',
        'gazebo.launch.py'
    )

    return LaunchDescription([

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gazebo_launch)
        ),

        Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            arguments=[
                '-entity',
                'navigen_rover',
                '-file',
                model_path,
                '-x',
                '0.0',
                '-y',
                '0.0',
                '-z',
                '0.0'
            ],
            output='screen'
        ),
    ])
