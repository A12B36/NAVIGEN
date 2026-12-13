import json
import urllib.parse
import urllib.request
from collections import deque

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu


class PhoneImuNode(Node):

    def __init__(self):
        super().__init__('phone_imu_node')

        self.declare_parameter(
            'phyphox_url', 'http://192.168.0.200:8080'
        )
        self.declare_parameter('frame_id', 'phone_imu_link')
        self.declare_parameter('poll_interval', 0.02)
        self.declare_parameter('match_tolerance', 0.015)

        self.base_url = self.get_parameter('phyphox_url').value.rstrip('/')
        self.frame_id = self.get_parameter('frame_id').value
        self.match_tolerance = float(
            self.get_parameter('match_tolerance').value
        )

        self.publisher = self.create_publisher(Imu, '/phone/imu', 50)

        self.last_acc_t = 0.0
        self.last_gyr_t = 0.0

        self.acc_queue = deque()
        self.gyr_queue = deque()

        self.latest_sensor_t = None
        self.sensor_time_anchor = None
        self.ros_time_anchor_ns = None
        self.last_published_sensor_t = None
        self.last_published_stamp_ns = None
        self.received_count = 0

        # Start from the latest phone samples, not the old recording.
        self.seed_buffers()

        interval = float(self.get_parameter('poll_interval').value)
        self.timer = self.create_timer(interval, self.poll_phyphox)

        self.get_logger().info(
            'Phone IMU bridge started. Publishing on /phone/imu'
        )

    def get_json(self, endpoint, params=None):
        url = self.base_url + endpoint

        if params:
            url += '?' + urllib.parse.urlencode(params)

        request = urllib.request.Request(
            url, headers={'Cache-Control': 'no-cache'}
        )

        with urllib.request.urlopen(request, timeout=1.0) as response:
            return json.loads(response.read().decode('utf-8'))

    @staticmethod
    def values(data, name):
        return data.get('buffer', {}).get(name, {}).get('buffer', [])

    def seed_buffers(self):
        try:
            data = self.get_json('/get', {
                'acc_time': '',
                'gyr_time': ''
            })

            acc_times = self.values(data, 'acc_time')
            gyr_times = self.values(data, 'gyr_time')

            if acc_times:
                self.last_acc_t = float(acc_times[-1])

            if gyr_times:
                self.last_gyr_t = float(gyr_times[-1])

            self.get_logger().info(
                f'Start position: accel={self.last_acc_t:.3f}s, '
                f'gyro={self.last_gyr_t:.3f}s'
            )

        except Exception as exc:
            self.get_logger().error(
                f'Could not initialize phyphox connection: {exc}'
            )

    def poll_phyphox(self):
        try:
            params = {
                'acc_time': str(self.last_acc_t),
                'accX': f'{self.last_acc_t}|acc_time',
                'accY': f'{self.last_acc_t}|acc_time',
                'accZ': f'{self.last_acc_t}|acc_time',

                'gyr_time': str(self.last_gyr_t),
                'gyrX': f'{self.last_gyr_t}|gyr_time',
                'gyrY': f'{self.last_gyr_t}|gyr_time',
                'gyrZ': f'{self.last_gyr_t}|gyr_time',
            }

            data = self.get_json('/get', params)

            status = data.get('status', {})
            if not status.get('measuring', False):
                return

            acc_t = self.values(data, 'acc_time')
            acc_x = self.values(data, 'accX')
            acc_y = self.values(data, 'accY')
            acc_z = self.values(data, 'accZ')

            gyr_t = self.values(data, 'gyr_time')
            gyr_x = self.values(data, 'gyrX')
            gyr_y = self.values(data, 'gyrY')
            gyr_z = self.values(data, 'gyrZ')

            # Each sensor stream is processed independently.
            acc_count = min(
                len(acc_t), len(acc_x), len(acc_y), len(acc_z)
            )
            gyr_count = min(
                len(gyr_t), len(gyr_x), len(gyr_y), len(gyr_z)
            )

            for i in range(acc_count):
                t = float(acc_t[i])
                if t > self.last_acc_t:
                    self.acc_queue.append((
                        t, float(acc_x[i]), float(acc_y[i]),
                        float(acc_z[i])
                    ))
                    self.last_acc_t = t
                    self.update_latest_time(t)

            for i in range(gyr_count):
                t = float(gyr_t[i])
                if t > self.last_gyr_t:
                    self.gyr_queue.append((
                        t, float(gyr_x[i]), float(gyr_y[i]),
                        float(gyr_z[i])
                    ))
                    self.last_gyr_t = t
                    self.update_latest_time(t)

            self.match_and_publish()

        except Exception as exc:
            self.get_logger().warning(
                f'phyphox read failed: {exc}'
            )

    def update_latest_time(self, t):
        if self.latest_sensor_t is None or t > self.latest_sensor_t:
            self.latest_sensor_t = t

    def match_and_publish(self):
        while self.acc_queue and self.gyr_queue:
            acc = self.acc_queue[0]
            gyr = self.gyr_queue[0]

            difference = acc[0] - gyr[0]

            if abs(difference) <= self.match_tolerance:
                self.acc_queue.popleft()
                self.gyr_queue.popleft()
                self.publish_imu(acc, gyr)

            elif difference < 0:
                self.acc_queue.popleft()

            else:
                self.gyr_queue.popleft()

        # Prevent stale unmatched samples from accumulating.
        while len(self.acc_queue) > 100:
            self.acc_queue.popleft()

        while len(self.gyr_queue) > 100:
            self.gyr_queue.popleft()

    def publish_imu(self, acc, gyr):
        msg = Imu()

        # Use the phone sensor clock for sample intervals.
        sample_t = (acc[0] + gyr[0]) / 2.0

        if (self.last_published_sensor_t is not None
                and sample_t <= self.last_published_sensor_t):
            return

        # Establish one fixed mapping between phone time and ROS time.
        if self.sensor_time_anchor is None:
            self.sensor_time_anchor = sample_t
            self.ros_time_anchor_ns = (
                self.get_clock().now().nanoseconds
            )

        stamp_ns = (
            self.ros_time_anchor_ns
            + int(
                (sample_t - self.sensor_time_anchor)
                * 1_000_000_000
            )
        )

        if (self.last_published_stamp_ns is not None
                and stamp_ns <= self.last_published_stamp_ns):
            return

        msg.header.stamp.sec = stamp_ns // 1_000_000_000
        msg.header.stamp.nanosec = stamp_ns % 1_000_000_000
        msg.header.frame_id = self.frame_id

        msg.linear_acceleration.x = acc[1]
        msg.linear_acceleration.y = acc[2]
        msg.linear_acceleration.z = acc[3]

        msg.angular_velocity.x = gyr[1]
        msg.angular_velocity.y = gyr[2]
        msg.angular_velocity.z = gyr[3]

        msg.orientation_covariance[0] = -1.0

        self.publisher.publish(msg)

        self.last_published_sensor_t = sample_t
        self.last_published_stamp_ns = stamp_ns
        self.received_count += 1

        if self.received_count % 50 == 0:
            self.get_logger().info(
                f'Published {self.received_count} IMU messages'
            )


def main(args=None):
    rclpy.init(args=args)
    node = PhoneImuNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
