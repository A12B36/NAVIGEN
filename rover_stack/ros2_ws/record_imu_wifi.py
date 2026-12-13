
#!/usr/bin/env python3

import csv
import os
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from rclpy.qos import QoSProfile


class IMURecorder(Node):

    def __init__(self):
        super().__init__('imu_wifi_recorder')

        # Subscribe to the existing UNO Q IMU topic
        self.subscription = self.create_subscription(
            Imu,
            '/imu',
            self.imu_callback,
            QoSProfile(depth=1000)
        )

        # Create a timestamped CSV file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.filename = os.path.expanduser(
            f'~/ros2_mobile_ws/imu_wifi_recording_{timestamp}.csv'
        )

        self.file = open(self.filename, 'w', newline='')
        self.writer = csv.writer(self.file)

        # CSV columns
        self.writer.writerow([
            'host_receive_time_ns',
            'ros_stamp_sec',
            'ros_stamp_nanosec',
            'frame_id',

            'ax_mps2',
            'ay_mps2',
            'az_mps2',

            'gx_rps',
            'gy_rps',
            'gz_rps',

            'orientation_x',
            'orientation_y',
            'orientation_z',
            'orientation_w'
        ])

        self.sample_count = 0
        self.last_flush = time.monotonic()

        self.get_logger().info('Wi-Fi IMU recorder started')
        self.get_logger().info('Subscribing to /imu')
        self.get_logger().info(f'Saving CSV: {self.filename}')

    def imu_callback(self, msg):

        host_receive_time_ns = time.time_ns()

        stamp_sec = msg.header.stamp.sec
        stamp_nanosec = msg.header.stamp.nanosec

        row = [
            host_receive_time_ns,
            stamp_sec,
            stamp_nanosec,
            msg.header.frame_id,

            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,

            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,

            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w
        ]

        self.writer.writerow(row)
        self.sample_count += 1

        # Flush every second so recent data is saved
        if time.monotonic() - self.last_flush >= 1.0:
            self.file.flush()
            self.last_flush = time.monotonic()

        if self.sample_count % 100 == 0:
            self.get_logger().info(
                f'Recorded {self.sample_count} IMU samples'
            )

    def close_file(self):
        self.file.flush()
        self.file.close()
        self.get_logger().info(
            f'Recording stopped. Total samples: {self.sample_count}'
        )
        self.get_logger().info(f'CSV saved at: {self.filename}')


def main(args=None):

    rclpy.init(args=args)
    recorder = IMURecorder()

    try:
        rclpy.spin(recorder)

    except KeyboardInterrupt:
        pass

    finally:
        recorder.close_file()
        recorder.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
