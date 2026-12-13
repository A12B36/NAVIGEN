#!/usr/bin/env python3

import socket
import struct
import csv
import os
import time
import math
from datetime import datetime

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

UDP_IP = "0.0.0.0"
UDP_PORT = 5005

# New packet includes UNO Q Python monotonic callback timestamp.
PACKET_FORMAT = "<IIQffffff"
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)

G_TO_MPS2 = 9.80665
DPS_TO_RPS = math.pi / 180.0


class UnoQImuReceiver(Node):

    def __init__(self):
        super().__init__("uno_q_imu_receiver")

        self.publisher = self.create_publisher(Imu, "/imu", 100)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((UDP_IP, UDP_PORT))
        self.sock.settimeout(0.5)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.expanduser(
            f"~/ros2_mobile_ws/imu_wifi_{timestamp}.csv"
        )

        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.writer(self.csv_file)

        self.writer.writerow([
            "host_receive_time_ns",
            "host_receive_monotonic_ns",
            "sample_id",
            "mcu_timestamp_us",
            "callback_monotonic_ns",
            "ax_g", "ay_g", "az_g",
            "gx_dps", "gy_dps", "gz_dps",
            "ax_mps2", "ay_mps2", "az_mps2",
            "gx_rps", "gy_rps", "gz_rps"
        ])

        self.packet_count = 0
        self.last_flush = time.monotonic()

        self.get_logger().info(f"Listening on UDP port {UDP_PORT}")
        self.get_logger().info("Publishing ROS topic /imu")
        self.get_logger().info(f"Expected packet size: {PACKET_SIZE} bytes")
        self.get_logger().info(f"CSV file: {self.csv_path}")

    def receive_one(self):
        try:
            data, address = self.sock.recvfrom(2048)
        except socket.timeout:
            return

        if len(data) != PACKET_SIZE:
            self.get_logger().warning(
                f"Unexpected packet size: {len(data)} from {address}"
            )
            return

        (
            sample_id,
            mcu_timestamp_us,
            callback_monotonic_ns,
            ax, ay, az,
            gx, gy, gz
        ) = struct.unpack(PACKET_FORMAT, data)

        host_receive_time_ns = time.time_ns()
        host_receive_monotonic_ns = time.monotonic_ns()

        ax_si = ax * G_TO_MPS2
        ay_si = ay * G_TO_MPS2
        az_si = az * G_TO_MPS2

        gx_si = gx * DPS_TO_RPS
        gy_si = gy * DPS_TO_RPS
        gz_si = gz * DPS_TO_RPS

        msg = Imu()
        # Still laptop ROS reception time, NOT sensor acquisition time.
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "imu_link"

        msg.orientation_covariance[0] = -1.0

        msg.linear_acceleration.x = ax_si
        msg.linear_acceleration.y = ay_si
        msg.linear_acceleration.z = az_si

        msg.angular_velocity.x = gx_si
        msg.angular_velocity.y = gy_si
        msg.angular_velocity.z = gz_si

        self.publisher.publish(msg)

        self.writer.writerow([
            host_receive_time_ns,
            host_receive_monotonic_ns,
            sample_id,
            mcu_timestamp_us,
            callback_monotonic_ns,
            ax, ay, az,
            gx, gy, gz,
            ax_si, ay_si, az_si,
            gx_si, gy_si, gz_si
        ])

        self.packet_count += 1

        if time.monotonic() - self.last_flush >= 1.0:
            self.csv_file.flush()
            self.last_flush = time.monotonic()

        if self.packet_count % 100 == 0:
            self.get_logger().info(
                f"Received {self.packet_count} packets "
                f"| Latest sample ID: {sample_id}"
            )

    def close(self):
        self.csv_file.flush()
        self.csv_file.close()
        self.sock.close()

        self.get_logger().info(
            f"Total packets received: {self.packet_count}"
        )
        self.get_logger().info(f"CSV saved: {self.csv_path}")


def main():
    rclpy.init()
    node = UnoQImuReceiver()

    try:
        while rclpy.ok():
            node.receive_one()
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
