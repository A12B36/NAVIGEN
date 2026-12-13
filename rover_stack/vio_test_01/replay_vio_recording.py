import csv
import os
import time

import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge


class VIOReplay(Node):
    def __init__(self):
        super().__init__('vio_recording_replay')

        self.camera_pub = self.create_publisher(
            Image, '/camera/image_raw', QoSProfile(depth=100)
        )
        self.imu_pub = self.create_publisher(
            Imu, '/imu', QoSProfile(depth=100)
        )

        self.bridge = CvBridge()
        self.base_dir = os.path.dirname(os.path.abspath(__file__))

        self.events = []

        # Load camera timestamps.
        camera_csv = os.path.join(
            self.base_dir, 'camera_timestamps_640x360.csv'
        )

        with open(camera_csv, newline='') as f:
            for row in csv.DictReader(f):
                timestamp_ns = int(row['camera_timestamp_nanoseconds'])
                filename = row['image_filename']

                self.events.append((
                    timestamp_ns, 'camera', filename
                ))

        # Load IMU measurements.
        imu_csv = os.path.join(
            self.base_dir, 'imu_provisional.csv'
        )

        with open(imu_csv, newline='') as f:
            for row in csv.DictReader(f):
                timestamp_ns = int(row['timestamp_ns'])

                values = [
                    float(row['ax_mps2']),
                    float(row['ay_mps2']),
                    float(row['az_mps2']),
                    float(row['gx_rps']),
                    float(row['gy_rps']),
                    float(row['gz_rps'])
                ]

                self.events.append((
                    timestamp_ns, 'imu', values
                ))

        self.events.sort(key=lambda event: event[0])

        self.first_timestamp = self.events[0][0]
        self.index = 0
        self.camera_count = 0
        self.imu_count = 0
        self.camera_publish_times = []
        self.camera_publish_durations = []
        self.camera_due_lags = []

        self.start_host_ns = time.monotonic_ns()

        self.timer = self.create_timer(0.001, self.publish_due)

        self.get_logger().info(
            f'Loaded {len(self.events)} timestamped sensor events'
        )
        self.get_logger().info(
            'Publishing /camera/image_raw and /imu'
        )

    def make_stamp(self, timestamp_ns):
        sec, nanosec = divmod(timestamp_ns, 1_000_000_000)
        return sec, nanosec

    def publish_due(self):
        elapsed_ns = time.monotonic_ns() - self.start_host_ns

        while self.index < len(self.events):
            timestamp_ns, kind, data = self.events[self.index]

            due_ns = timestamp_ns - self.first_timestamp

            if due_ns > elapsed_ns:
                break

            sec, nanosec = self.make_stamp(timestamp_ns)

            if kind == 'camera':
                path = os.path.join(
                    self.base_dir, 'images_640x360', data
                )

                image = cv2.imread(path)

                if image is None:
                    self.get_logger().error(
                        f'Could not read image: {path}'
                    )
                    self.index += 1
                    continue

                msg = self.bridge.cv2_to_imgmsg(
                    image, encoding='bgr8'
                )
                msg.header.stamp.sec = sec
                msg.header.stamp.nanosec = nanosec
                msg.header.frame_id = 'camera_link'

                publish_start = time.monotonic_ns()
                self.camera_pub.publish(msg)
                publish_end = time.monotonic_ns()
                self.camera_publish_times.append(publish_end)
                self.camera_publish_durations.append(publish_end - publish_start)
                self.camera_due_lags.append(elapsed_ns - due_ns)
                self.camera_count += 1

            else:
                ax, ay, az, gx, gy, gz = data

                msg = Imu()
                msg.header.stamp.sec = sec
                msg.header.stamp.nanosec = nanosec
                msg.header.frame_id = 'imu_link'

                msg.orientation_covariance[0] = -1.0

                msg.linear_acceleration.x = ax
                msg.linear_acceleration.y = ay
                msg.linear_acceleration.z = az

                msg.angular_velocity.x = gx
                msg.angular_velocity.y = gy
                msg.angular_velocity.z = gz

                self.imu_pub.publish(msg)
                self.imu_count += 1

            self.index += 1

        if self.index >= len(self.events):
            self.get_logger().info(
                'REPLAY COMPLETE: '
                f'{self.camera_count} images, '
                f'{self.imu_count} IMU messages'
            )
            self.timer.cancel()

            if len(self.camera_publish_times) > 1:
                intervals = [
                    (b - a) / 1e6
                    for a, b in zip(
                        self.camera_publish_times,
                        self.camera_publish_times[1:]
                    )
                ]
                durations = [
                    x / 1e6 for x in self.camera_publish_durations
                ]
                lags = [x / 1e6 for x in self.camera_due_lags]

                print("\\n========== CAMERA PUBLISH DIAGNOSTICS ==========")
                print(f"Images published: {len(self.camera_publish_times)}")
                print(f"Publish interval mean: {sum(intervals)/len(intervals):.3f} ms")
                print(f"Publish interval min:  {min(intervals):.3f} ms")
                print(f"Publish interval max:  {max(intervals):.3f} ms")
                print(f"Publish rate: {1000/(sum(intervals)/len(intervals)):.2f} FPS")
                print(f"Publish call mean: {sum(durations)/len(durations):.3f} ms")
                print(f"Publish call max:  {max(durations):.3f} ms")
                print(f"Scheduling lag mean: {sum(lags)/len(lags):.3f} ms")
                print(f"Scheduling lag max:  {max(lags):.3f} ms")
                print("================================================")


def main():
    rclpy.init()
    node = VIOReplay()

    try:
        while rclpy.ok() and node.index < len(node.events):
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
