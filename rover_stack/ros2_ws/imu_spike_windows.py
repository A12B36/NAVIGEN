
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

TARGET = 10070
SPIKE_INDICES = [3438, 3818, 4849, 6458, 7747, 8442, 9359]
WINDOW = 3

class SpikeWindows(Node):
    def __init__(self):
        super().__init__('imu_spike_windows')
        self.samples = []
        self.sub = self.create_subscription(
            Imu, '/imu', self.callback, 1000
        )
        self.get_logger().info('Waiting for bag replay...')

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
        names = ['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz']

        print('\n========== SPIKE WINDOWS ==========')

        for center in SPIKE_INDICES:
            print(f'\nAround sample {center}:')
            print('Index       Ax        Ay        Az'
                  '        Gx        Gy        Gz')

            start = max(0, center - WINDOW)
            end = min(len(self.samples), center + WINDOW + 1)

            for i in range(start, end):
                values = self.samples[i]
                print(
                    f'{i:5d} ' +
                    ' '.join(f'{v:9.5f}' for v in values)
                )

        print('\n===================================')

def main():
    rclpy.init()
    node = SpikeWindows()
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
