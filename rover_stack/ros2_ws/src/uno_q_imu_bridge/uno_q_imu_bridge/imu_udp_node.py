
import socket
import csv
import os
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu


class UnoQImuBridge(Node):

    def __init__(self):
        super().__init__('uno_q_imu_bridge')

        self.publisher = self.create_publisher(
            Imu,
            '/imu',
            10
        )

        self.udp_ip = '0.0.0.0'
        self.udp_port = 5005

        self.sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        self.sock.bind((self.udp_ip, self.udp_port))
        self.sock.setblocking(False)

        self.timer = self.create_timer(0.001, self.receive_imu)

        self.received = 0
        self.last_sample_id = None

        # Create a CSV file for raw IMU diagnostics.
        self.csv_path = os.path.expanduser(
            '~/ros2_mobile_ws/imu_raw_diagnostic.csv'
        )

        self.csv_file = open(
            self.csv_path,
            'w',
            newline=''
        )

        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            'host_receive_ns',
            'sample_id',
            'mcu_timestamp_us',
            'ax_g', 'ay_g', 'az_g',
            'gx_dps', 'gy_dps', 'gz_dps'
        ])

        self.get_logger().info(
            f'CSV diagnostic logging: {self.csv_path}'
        )

        self.get_logger().info(
            'UNO Q IMU bridge started. Listening on UDP port 5005'
        )

    def receive_imu(self):

        try:
            data, address = self.sock.recvfrom(1024)
        except BlockingIOError:
            return

        try:
            values = data.decode('utf-8').strip().split(',')

            if len(values) != 8:
                self.get_logger().warning(
                    f'Invalid packet: expected 8 values, got {len(values)}'
                )
                return

            sample_id = int(values[0])
            mcu_timestamp_us = int(values[1])

            ax, ay, az, gx, gy, gz = map(float, values[2:])

        except (ValueError, UnicodeDecodeError):
            self.get_logger().warning('Could not decode IMU packet')
            return

        # Record the original packet and laptop reception time.
        host_receive_ns = time.time_ns()

        self.csv_writer.writerow([
            host_receive_ns,
            sample_id,
            mcu_timestamp_us,
            ax, ay, az,
            gx, gy, gz
        ])

        self.received += 1

        if self.received % 100 == 0:
            self.csv_file.flush()

        # Convert acceleration from g to m/s^2.
        gravity = 9.80665

        # Convert angular velocity from degrees/s to radians/s.
        deg_to_rad = 0.017453292519943295

        msg = Imu()

        # ROS timestamp: laptop reception time.
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'imu_link'

        msg.linear_acceleration.x = ax * gravity
        msg.linear_acceleration.y = ay * gravity
        msg.linear_acceleration.z = az * gravity

        msg.angular_velocity.x = gx * deg_to_rad
        msg.angular_velocity.y = gy * deg_to_rad
        msg.angular_velocity.z = gz * deg_to_rad

        msg.orientation_covariance[0] = -1.0
        msg.angular_velocity_covariance[0] = -1.0
        msg.linear_acceleration_covariance[0] = -1.0

        self.publisher.publish(msg)

        self.last_sample_id = sample_id

    def destroy_node(self):
        self.csv_file.flush()
        self.csv_file.close()
        self.sock.close()
        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = UnoQImuBridge()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
