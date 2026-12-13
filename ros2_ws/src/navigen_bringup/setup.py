from setuptools import find_packages, setup


package_name = 'navigen_bringup'


setup(
    name=package_name,
    version='0.0.0',

    packages=find_packages(exclude=['test']),

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        (
            'share/' + package_name,
            ['package.xml']
        ),
    ],

    install_requires=[
        'setuptools',
    ],

    zip_safe=True,

    maintainer='vaibhav',
    maintainer_email='saivaibhavvulli03@gmail.com',

    description='NAVIGEN autonomous navigation system',

    license='Apache-2.0',

    entry_points={
        'console_scripts': [
            'navigen_node = navigen_bringup.navigen_node:main',
            'camera_node = navigen_bringup.camera_node:main',
            'camera_subscriber = navigen_bringup.camera_subscriber:main',
            'yolo_node = navigen_bringup.yolo_node:main',
            'obstacle_decision_node = navigen_bringup.obstacle_decision_node:main',
            'camera_viewer = navigen_bringup.camera_viewer:main',
            'command_controller = navigen_bringup.command_controller:main',
        ],
    },
)
