import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist

from controller import Robot


class NavigenController(Node):
    def __init__(self, robot):
        super().__init__('navigen_webots_controller')

        self.robot = robot

        # --------------------------------------------------
        # Webots timing
        # --------------------------------------------------
        self.timestep = int(self.robot.getBasicTimeStep())

        # --------------------------------------------------
        # Wheel motors
        # --------------------------------------------------
        self.front_left = self.robot.getDevice('front_left_wheel')
        self.front_right = self.robot.getDevice('front_right_wheel')
        self.rear_left = self.robot.getDevice('rear_left_wheel')
        self.rear_right = self.robot.getDevice('rear_right_wheel')

        # Put motors into velocity-control mode
        self.front_left.setPosition(float('inf'))
        self.front_right.setPosition(float('inf'))
        self.rear_left.setPosition(float('inf'))
        self.rear_right.setPosition(float('inf'))

        # Start stopped
        self.set_wheel_velocity(0.0, 0.0)

        # --------------------------------------------------
        # Rover parameters
        # --------------------------------------------------
        self.wheel_radius = 0.08
        self.wheel_base = 0.30

        # Safety limit
        self.max_wheel_speed = 12.0

        # --------------------------------------------------
        # ROS 2
        # --------------------------------------------------
        self.subscription = self.create_subscription(
            Twist,
            '/navigen/cmd_vel',
            self.cmd_vel_callback,
            10
        )

        self.last_command_time = self.get_clock().now()

        self.get_logger().info(
            'NAVIGEN Webots controller started.'
        )

        self.get_logger().info(
            'Listening on /navigen/cmd_vel'
        )

    def cmd_vel_callback(self, msg):

        linear = float(msg.linear.x)
        angular = float(msg.angular.z)

        self.last_command_time = self.get_clock().now()

        # Differential/skid-steer conversion
        left_linear_velocity = (
            linear - (angular * self.wheel_base / 2.0)
        )

        right_linear_velocity = (
            linear + (angular * self.wheel_base / 2.0)
        )

        left_wheel_velocity = (
            left_linear_velocity / self.wheel_radius
        )

        right_wheel_velocity = (
            right_linear_velocity / self.wheel_radius
        )

        # Limit wheel speed
        left_wheel_velocity = max(
            -self.max_wheel_speed,
            min(self.max_wheel_speed, left_wheel_velocity)
        )

        right_wheel_velocity = max(
            -self.max_wheel_speed,
            min(self.max_wheel_speed, right_wheel_velocity)
        )

        self.set_wheel_velocity(
            left_wheel_velocity,
            right_wheel_velocity
        )

        self.get_logger().info(
            f'cmd_vel: linear={linear:.2f}, '
            f'angular={angular:.2f} | '
            f'wheels L={left_wheel_velocity:.2f}, '
            f'R={right_wheel_velocity:.2f}'
        )

    def set_wheel_velocity(self, left, right):

        self.front_left.setVelocity(left)
        self.rear_left.setVelocity(left)

        self.front_right.setVelocity(right)
        self.rear_right.setVelocity(right)

    def safety_check(self):

        # Stop the rover if ROS commands stop arriving.
        timeout = 1.0

        elapsed = (
            self.get_clock().now() -
            self.last_command_time
        ).nanoseconds / 1e9

        if elapsed > timeout:
            self.set_wheel_velocity(0.0, 0.0)


def main():

    rclpy.init()

    robot = Robot()

    node = NavigenController(robot)

    try:

        while robot.step(node.timestep) != -1:

            rclpy.spin_once(
                node,
                timeout_sec=0.0
            )

            node.safety_check()

    except KeyboardInterrupt:
        pass

    finally:

        node.set_wheel_velocity(0.0, 0.0)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
