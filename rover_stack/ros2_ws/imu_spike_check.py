
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

TARGET = 10070

class SpikeCheck(Node):
    def __init__(self):
        super().__init__('imu_spike_check')
        self.samples = []
        self.sub = self.create_subscription(
            Imu, '/imu', self.callback, 1000
        )
        self.get_logger().info(f'Waiting for {TARGET} samples...')

    def callback(self, msg):
        self.samples.append([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ])

        if len(self.samples) >= TARGET:
            self.analyse()
            rclpy.shutdown()

    def analyse(self):
        names = ['Gyro X', 'Gyro Y', 'Gyro Z']

        print('\n========== GYRO SPIKE ANALYSIS ==========')

        for axis, name in enumerate(names):
            values = [s[axis] for s in self.samples]
            mean = sum(values) / len(values)

            deviations = [
                (i, value, abs(value - mean))
                for i, value in enumerate(values)
            ]

            largest = sorted(
                deviations, key=lambda x: x[2], reverse=True
            )[:10]

            print(f'\n{name}:')
            print(f'Mean: {mean:.8f} rad/s')
            print('10 largest deviations:')

            for index, value, deviation in largest:
                print(
                    f'Sample {index}: {value:.8f} rad/s '
                    f'(deviation {deviation:.8f})'
                )

        print('\n=========================================')

def main():
    rclpy.init()
    node = SpikeCheck()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
