import rclpy
from rclpy.node import Node


class NavigenNode(Node):

    def __init__(self):
        super().__init__('navigen_node')

        self.timer = self.create_timer(1.0, self.timer_callback)

        self.get_logger().info(
            'NAVIGEN node started successfully!'
        )

    def timer_callback(self):
        self.get_logger().info(
            'NAVIGEN autonomous navigation system is alive.'
        )


def main(args=None):

    rclpy.init(args=args)

    node = NavigenNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info(
            'NAVIGEN node stopped by user.'
        )

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
