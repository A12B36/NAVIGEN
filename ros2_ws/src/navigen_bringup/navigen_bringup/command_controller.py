import rclpy
from rclpy.node import Node

from std_msgs.msg import String
from geometry_msgs.msg import Twist


class CommandController(Node):

    def __init__(self):
        super().__init__('navigen_command_controller')

        # Subscribe to NAVIGEN navigation decisions
        self.subscription = self.create_subscription(
            String,
            '/navigen/navigation_decision',
            self.decision_callback,
            10
        )

        # Publish velocity commands to Gazebo rover
        self.publisher = self.create_publisher(
            Twist,
            '/navigen/cmd_vel',
            10
        )

        # Rover speeds
        self.forward_speed = 0.20
        self.turn_speed = 0.60
        self.caution_speed = 0.10

        self.get_logger().info(
            'NAVIGEN command controller started.'
        )

        self.get_logger().info(
            'Listening on /navigen/navigation_decision'
        )

        self.get_logger().info(
            'Publishing velocity commands on /navigen/cmd_vel'
        )

    def decision_callback(self, msg):

        decision = msg.data.strip()

        command = Twist()

        # ---------------------------------
        # STOP
        # ---------------------------------
        if decision == 'STOP | STOP':

            command.linear.x = 0.0
            command.angular.z = 0.0

            self.get_logger().warning(
                'STOP command received.'
            )

        # ---------------------------------
        # CAUTION
        # ---------------------------------
        elif decision == 'CAUTION | LEFT':

            command.linear.x = self.caution_speed
            command.angular.z = self.turn_speed

            self.get_logger().info(
                'CAUTION -> SLOW + LEFT'
            )

        elif decision == 'CAUTION | RIGHT':

            command.linear.x = self.caution_speed
            command.angular.z = -self.turn_speed

            self.get_logger().info(
                'CAUTION -> SLOW + RIGHT'
            )

        # ---------------------------------
        # CLEAR
        # ---------------------------------
        elif decision == 'CLEAR | FORWARD':

            command.linear.x = self.forward_speed
            command.angular.z = 0.0

            self.get_logger().info(
                'CLEAR -> FORWARD'
            )

        elif decision == 'CLEAR | LEFT':

            command.linear.x = self.forward_speed
            command.angular.z = self.turn_speed

            self.get_logger().info(
                'CLEAR -> LEFT'
            )

        elif decision == 'CLEAR | RIGHT':

            command.linear.x = self.forward_speed
            command.angular.z = -self.turn_speed

            self.get_logger().info(
                'CLEAR -> RIGHT'
            )

        # ---------------------------------
        # CAUTION FORWARD
        # ---------------------------------
        elif decision == 'CAUTION | FORWARD':

            command.linear.x = self.caution_speed
            command.angular.z = 0.0

            self.get_logger().info(
                'CAUTION -> SLOW FORWARD'
            )

        # ---------------------------------
        # Unknown decision = SAFE STOP
        # ---------------------------------
        else:

            command.linear.x = 0.0
            command.angular.z = 0.0

            self.get_logger().warning(
                f'Unknown navigation decision: {decision}'
            )

        self.publisher.publish(command)


def main(args=None):

    rclpy.init(args=args)

    node = CommandController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info(
            'Command controller stopped by user.'
        )

    finally:

        # Send final stop command
        stop_command = Twist()
        node.publisher.publish(stop_command)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
