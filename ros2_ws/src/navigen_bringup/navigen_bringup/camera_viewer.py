import cv2
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraViewer(Node):

    def __init__(self):
        super().__init__('navigen_camera_viewer')

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            '/navigen/camera/image_raw',
            self.image_callback,
            10
        )

        self.get_logger().info(
            'NAVIGEN camera viewer started.'
        )

        self.get_logger().info(
            'Waiting for camera frames...'
        )

    def image_callback(self, msg):

        try:

            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            cv2.imshow(
                'NAVIGEN Camera',
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):

                self.get_logger().info(
                    'Camera viewer stopped by user.'
                )

                rclpy.shutdown()

        except Exception as error:

            self.get_logger().error(
                f'Camera viewer failed: {error}'
            )

    def destroy_node(self):

        cv2.destroyAllWindows()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = CameraViewer()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        node.get_logger().info(
            'Camera viewer stopped by user.'
        )

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
