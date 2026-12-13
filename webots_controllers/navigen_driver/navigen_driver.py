import rclpy

from geometry_msgs.msg import Twist

from controller import Robot


class NavigenDriver:
    def init(self, webots_node, properties):
        self.robot = webots_node.robot

        # Webots simulation timestep
        self.timestep = int(self.robot.getBasicTimeStep())

        # Get four wheel motors
        self.front_left = self.robot.getDevice('front_left_wheel')
        self.front_right = self.robot.getDevice('front_right_wheel')
        self.rear_left = self.robot.getDevice('rear_left_wheel')
        self.rear_right = self.robot.getDevice('rear_right_wheel')

        # Velocity-control mode
        self.front_left.setPosition(float('inf'))
        self.front_right.setPosition(float('inf'))
        self.rear_left.setPosition(float('inf'))
        self.rear_right.setPosition(float('inf'))

        # Start stopped
        self.set_wheel_velocity(0.0, 0.0)

        # ROS 2
        rclpy.init(args=None)

        self.node = rclpy.create_node('navigen_webots_driver')

        self.subscription = self.node.create_subscription(
            Twist,
            '/navigen/cmd_vel',
            self.cmd_vel_callback,
            10
        )

        self.node.get_logger().info(
            'NAVIGEN Webots ROS 2 driver started.'
        )

        self.node.get_logger().info(
            'Listening on /navigen/cmd_vel'
        )

    def cmd_vel_callback(self, msg):
        linear = msg.linear.x
        angular = msg.angular.z

        # Simple differential/skid-steer conversion
        wheel_base = 0.30
        wheel_radius = 0.08

        left_velocity = (
            linear - (angular * wheel_base / 2.0)
        ) / wheel_radius

        right_velocity = (
            linear + (angular * wheel_base / 2.0)
        ) / wheel_radius

        self.set_wheel_velocity(
            left_velocity,
            right_velocity
        )

        self.node.get_logger().info(
            f'cmd_vel -> linear={linear:.2f} '
            f'angular={angular:.2f} | '
            f'left={left_velocity:.2f} '
            f'right={right_velocity:.2f}'
        )

    def set_wheel_velocity(self, left, right):
        self.front_left.setVelocity(left)
        self.rear_left.setVelocity(left)

        self.front_right.setVelocity(right)
        self.rear_right.setVelocity(right)

    def step(self):
        rclpy.spin_once(
            self.node,
            timeout_sec=0
        )

    def cleanup(self):
        self.set_wheel_velocity(0.0, 0.0)

        self.node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()
