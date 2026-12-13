cat > ~/NAVIGEN/ros2_ws/src/navigen_bringup/navigen_bringup/yolo_node.py <<'EOF'
import sys

# Make NAVIGEN virtual-environment packages available to ROS 2
VENV_SITE_PACKAGES = '/home/vaibhav/NAVIGEN/.venv/lib/python3.10/site-packages'

if VENV_SITE_PACKAGES not in sys.path:
    sys.path.append(VENV_SITE_PACKAGES)

import time

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO


class YoloNode(Node):

    def __init__(self):
        super().__init__('navigen_yolo_node')

        self.bridge = CvBridge()

        # Load YOLO11n
        self.get_logger().info('Loading YOLO11n model...')

        self.model = YOLO('yolo11n.pt')

        self.get_logger().info('YOLO11n model loaded successfully.')

        self.subscription = self.create_subscription(
            Image,
            '/navigen/camera/image_raw',
            self.image_callback,
            1
        )

        self.frame_count = 0
        self.start_time = time.time()
        self.last_report = time.time()

        self.get_logger().info('NAVIGEN YOLO11n node started.')
        self.get_logger().info(
            'Listening on /navigen/camera/image_raw'
        )

    def image_callback(self, msg):

        try:
            # ROS Image -> OpenCV
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            # Run YOLO11n
            results = self.model(
                frame,
                verbose=False
            )

            self.frame_count += 1

            # Count detections
            detection_count = 0

            for result in results:
                if result.boxes is not None:
                    detection_count += len(result.boxes)

            now = time.time()

            # Report approximately once per second
            if now - self.last_report >= 1.0:

                elapsed = now - self.start_time

                if elapsed > 0:
                    fps = self.frame_count / elapsed
                else:
                    fps = 0.0

                self.get_logger().info(
                    f'YOLO processed: {self.frame_count} frames | '
                    f'FPS: {fps:.2f} | '
                    f'Detections: {detection_count}'
                )

                # Print detected classes
                for result in results:

                    if result.boxes is None:
                        continue

                    for box in result.boxes:

                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])

                        class_name = self.model.names[class_id]

                        self.get_logger().info(
                            f'  Object: {class_name} | '
                            f'Confidence: {confidence:.2f}'
                        )

                self.last_report = now

        except Exception as error:

            self.get_logger().error(
                f'YOLO processing failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:
        node = YoloNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        if node is not None:
            node.get_logger().info(
                'YOLO node stopped by user.'
            )

    except Exception as error:
        print(f'YOLO node error: {error}')

    finally:

        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
EOF
