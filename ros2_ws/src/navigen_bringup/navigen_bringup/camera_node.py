import time

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraNode(Node):
    def __init__(self):
        super().__init__('navigen_camera_node')

        self.bridge = CvBridge()

        # Camera
        self.camera = cv2.VideoCapture(0, cv2.CAP_V4L2)

        if not self.camera.isOpened():
            self.get_logger().error('Could not open camera /dev/video0')
            raise RuntimeError('Camera could not be opened')

        # Reduced resolution for real-time autonomous navigation
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)

        # ROS publisher
        self.publisher = self.create_publisher(
            Image,
            '/navigen/camera/image_raw',
            1
        )

        # Target ROS publishing rate
        self.target_fps = 15.0
        self.timer = self.create_timer(
            1.0 / self.target_fps,
            self.publish_frame
        )

        self.frame_count = 0
        self.last_log_time = time.time()

        self.get_logger().info('NAVIGEN optimized camera node started.')
        self.get_logger().info(
            'Publishing 640x480 BGR images on /navigen/camera/image_raw'
        )

    def publish_frame(self):
        ret, frame = self.camera.read()

        if not ret:
            self.get_logger().warning('Failed to capture camera frame')
            return

        try:
            ros_image = self.bridge.cv2_to_imgmsg(
                frame,
                encoding='bgr8'
            )

            ros_image.header.stamp = self.get_clock().now().to_msg()
            ros_image.header.frame_id = 'camera_link'

            self.publisher.publish(ros_image)

            self.frame_count += 1

            # Log approximately once per second
            now = time.time()

            if now - self.last_log_time >= 1.0:
                self.get_logger().info(
                    f'Camera publishing: {self.frame_count} frames'
                )
                self.last_log_time = now

        except Exception as error:
            self.get_logger().error(
                f'Image conversion/publishing failed: {error}'
            )

    def destroy_node(self):
        if self.camera is not None:
            self.camera.release()

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = None

    try:
        node = CameraNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    except Exception as error:
        print(f'Camera node error: {error}')

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
