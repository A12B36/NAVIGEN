import sys

VENV_SITE_PACKAGES = '/home/vaibhav/NAVIGEN/.venv/lib/python3.10/site-packages'

if VENV_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_SITE_PACKAGES)

import time

import cv2
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D
from vision_msgs.msg import ObjectHypothesisWithPose

from cv_bridge import CvBridge
from ultralytics import YOLO


class YoloNode(Node):

    def __init__(self):
        super().__init__('navigen_yolo_node')

        self.bridge = CvBridge()

        self.get_logger().info('Loading YOLO11n model...')

        self.model = YOLO('yolo11n.pt')

        self.get_logger().info('YOLO11n model loaded successfully.')

        # Subscribe to camera
        self.subscription = self.create_subscription(
            Image,
            '/navigen/camera/image_raw',
            self.image_callback,
            10
        )

        # Publish detections
        self.detection_publisher = self.create_publisher(
            Detection2DArray,
            '/navigen/detections',
            10
        )

        self.frame_count = 0
        self.start_time = time.time()

        self.get_logger().info(
            'NAVIGEN YOLO11n node started.'
        )

        self.get_logger().info(
            'Listening on /navigen/camera/image_raw'
        )

        self.get_logger().info(
            'Publishing detections on /navigen/detections'
        )

    def image_callback(self, msg):

        try:

            # ROS Image → OpenCV
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            # YOLO inference
            results = self.model(
                frame,
                verbose=False
            )

            detection_array = Detection2DArray()

            detection_array.header = msg.header

            total_detections = 0

            for result in results:

                boxes = result.boxes

                if boxes is None:
                    continue

                for box in boxes:

                    detection = Detection2D()

                    # Bounding box
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                    width = float(x2 - x1)
                    height = float(y2 - y1)

                    center_x = float((x1 + x2) / 2.0)
                    center_y = float((y1 + y2) / 2.0)

                    detection.bbox.center.position.x = center_x
                    detection.bbox.center.position.y = center_y

                    detection.bbox.size_x = width
                    detection.bbox.size_y = height

                    # Class + confidence
                    class_id = int(
                        box.cls[0].item()
                    )

                    confidence = float(
                        box.conf[0].item()
                    )

                    hypothesis = ObjectHypothesisWithPose()

                    hypothesis.hypothesis.class_id = str(
                        class_id
                    )

                    hypothesis.hypothesis.score = confidence

                    detection.results.append(
                        hypothesis
                    )

                    detection_array.detections.append(
                        detection
                    )

                    total_detections += 1

            # Publish detections
            self.detection_publisher.publish(
                detection_array
            )

            # Statistics
            self.frame_count += 1

            elapsed = time.time() - self.start_time

            if elapsed > 0:
                fps = self.frame_count / elapsed
            else:
                fps = 0.0

            if self.frame_count % 15 == 0:

                self.get_logger().info(
                    f'YOLO processed: '
                    f'{self.frame_count} frames | '
                    f'FPS: {fps:.2f} | '
                    f'Detections: {total_detections}'
                )

                for detection in detection_array.detections:

                    if not detection.results:
                        continue

                    hypothesis = detection.results[0]

                    class_id = hypothesis.hypothesis.class_id
                    confidence = hypothesis.hypothesis.score

                    class_name = self.model.names[
                        int(class_id)
                    ]

                    self.get_logger().info(
                        f'  Object: {class_name} | '
                        f'Confidence: {confidence:.2f}'
                    )

        except Exception as error:

            self.get_logger().error(
                f'YOLO processing failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = YoloNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        node.get_logger().info(
            'YOLO node stopped by user.'
        )

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
