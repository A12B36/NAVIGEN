import time

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraSubscriber(Node):

    def __init__(self):
        super().__init__('navigen_camera_subscriber')

        self.bridge = CvBridge()
        self.frame_count = 0
        self.start_time = time.time()

        self.subscription = self.create_subscription(
            Image,
            '/navigen/camera/image_raw',
            self.image_callback,
            10
        )

        self.get_logger().info('OpenCV camera subscriber started.')
        self.get_logger().info('Waiting for camera frames...')

    def image_callback(self, msg):

        try:
            # ROS Image -> OpenCV image
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            self.frame_count += 1

            now = time.time()
            elapsed = now - self.start_time

            if elapsed > 0:
                fps = self.frame_count / elapsed
            else:
                fps = 0.0

            if self.frame_count % 10 == 0:
                height, width = frame.shape[:2]

                self.get_logger().info(
                    f'OpenCV received {self.frame_count} frames | '
                    f'FPS: {fps:.2f} | '
                    f'Resolution: {width}x{height}'
                )

        except Exception as error:
            self.get_logger().error(
                f'cv_bridge conversion failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = CameraSubscriber()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info(
            'OpenCV subscriber stopped by user.'
        )

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
