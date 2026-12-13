from setuptools import find_packages, setup

package_name = 'phone_imu_bridge'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vaibhav',
    maintainer_email='saivaibhavvulli03@gmail.com',
    description='Phyphox smartphone IMU bridge for ROS 2',
    license='MIT',
    entry_points={
        'console_scripts': [
            'phone_imu_node = phone_imu_bridge.phone_imu_node:main',
        ],
    },
)
