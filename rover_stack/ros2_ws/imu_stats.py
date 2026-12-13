import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

TARGET = 10070

class ImuStats(Node):
    def __init__(self):
        super().__init__('imu_stats')
        self.samples = []
        self.subscription = self.create_subscription(
            Imu, '/imu', self.callback, 1000
        )
        self.get_logger().info(
            f'Waiting for {TARGET} IMU messages from the bag...'
        )

    def callback(self, msg):
        self.samples.append([
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ])

        if len(self.samples) >= TARGET:
            self.analyse()
            rclpy.shutdown()

    def analyse(self):
        names = ['Accel X', 'Accel Y', 'Accel Z',
                 'Gyro X', 'Gyro Y', 'Gyro Z']

        print('\n========== IMU STATIC ANALYSIS ==========')
        print(f'Samples collected: {len(self.samples)}')

        for i, name in enumerate(names):
            values = [s[i] for s in self.samples]
            mean = sum(values) / len(values)
            variance = sum((x - mean)**2 for x in values) / (len(values) - 1)
            std = math.sqrt(variance)

            print(f'\n{name}:')
            print(f'  Mean:   {mean:.8f}')
            print(f'  Std:    {std:.8f}')
            print(f'  Min:    {min(values):.8f}')
            print(f'  Max:    {max(values):.8f}')

        magnitudes = [
            math.sqrt(s[0]**2 + s[1]**2 + s[2]**2)
            for s in self.samples
        ]
        print('\nAcceleration magnitude:')
        print(f'  Mean: {sum(magnitudes)/len(magnitudes):.8f} m/s^2')
        print('=========================================')

def main():
    rclpy.init()
    node = ImuStats()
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
