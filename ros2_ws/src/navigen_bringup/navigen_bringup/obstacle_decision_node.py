import time
from collections import deque

import rclpy
from rclpy.node import Node

from vision_msgs.msg import Detection2DArray
from std_msgs.msg import String


class ObstacleDecisionNode(Node):

    def __init__(self):
        super().__init__('navigen_obstacle_decision')

        # ---------------------------------------------------------
        # ROS topics
        # ---------------------------------------------------------
        self.subscription = self.create_subscription(
            Detection2DArray,
            '/navigen/detections',
            self.detection_callback,
            10
        )

        self.publisher = self.create_publisher(
            String,
            '/navigen/navigation_decision',
            10
        )

        # ---------------------------------------------------------
        # Camera dimensions
        # ---------------------------------------------------------
        self.image_width = 640
        self.image_height = 480

        # ---------------------------------------------------------
        # Detection thresholds
        # ---------------------------------------------------------
        self.confidence_threshold = 0.50

        # Ignore very small detections
        self.minimum_area_ratio = 0.03

        # ---------------------------------------------------------
        # Decision stabilization
        # ---------------------------------------------------------

        # Store recent raw directions.
        self.direction_history = deque(maxlen=7)

        # Current stable direction.
        self.stable_direction = 'FORWARD'

        # Candidate direction waiting for confirmation.
        self.candidate_direction = None

        # Number of consecutive frames required
        # before changing direction.
        self.required_confirmations = 4

        self.candidate_count = 0

        # Minimum time between normal direction changes.
        self.minimum_direction_hold = 0.40

        self.last_direction_change_time = time.time()

        # ---------------------------------------------------------
        # Logging
        # ---------------------------------------------------------
        self.frame_count = 0
        self.last_log_time = time.time()

        self.get_logger().info(
            'NAVIGEN stabilized obstacle decision node started.'
        )

        self.get_logger().info(
            'Listening on /navigen/detections'
        )

        self.get_logger().info(
            'Publishing on /navigen/navigation_decision'
        )

    # =============================================================
    # Determine raw direction from current detections
    # =============================================================

    def calculate_raw_direction(self, msg):

        if len(msg.detections) == 0:
            return 'FORWARD', False

        left_blocked = False
        center_blocked = False
        right_blocked = False

        valid_obstacle = False

        for detection in msg.detections:

            if not detection.results:
                continue

            confidence = detection.results[0].hypothesis.score

            if confidence < self.confidence_threshold:
                continue

            center_x = detection.bbox.center.position.x
            box_width = detection.bbox.size_x
            box_height = detection.bbox.size_y

            area_ratio = (
                box_width * box_height
            ) / (
                self.image_width * self.image_height
            )

            if area_ratio < self.minimum_area_ratio:
                continue

            valid_obstacle = True

            normalized_x = center_x / self.image_width

            if normalized_x < 0.33:
                left_blocked = True

            elif normalized_x > 0.66:
                right_blocked = True

            else:
                center_blocked = True

        # ---------------------------------------------------------
        # No meaningful obstacle
        # ---------------------------------------------------------

        if not valid_obstacle:
            return 'FORWARD', False

        # ---------------------------------------------------------
        # Obstacle decision logic
        # ---------------------------------------------------------

        if center_blocked:

            if not left_blocked:
                direction = 'LEFT'

            elif not right_blocked:
                direction = 'RIGHT'

            else:
                direction = 'STOP'

        elif left_blocked and right_blocked:

            # Both sides blocked but center is free.
            direction = 'FORWARD'

        elif left_blocked:

            direction = 'RIGHT'

        elif right_blocked:

            direction = 'LEFT'

        else:

            direction = 'FORWARD'

        return direction, True

    # =============================================================
    # Stabilize direction
    # =============================================================

    def stabilize_direction(self, raw_direction):

        current_time = time.time()

        # ---------------------------------------------------------
        # STOP has priority.
        # ---------------------------------------------------------

        if raw_direction == 'STOP':

            self.stable_direction = 'STOP'
            self.candidate_direction = None
            self.candidate_count = 0

            self.direction_history.clear()

            self.last_direction_change_time = current_time

            return 'STOP'

        # ---------------------------------------------------------
        # Add direction to history.
        # ---------------------------------------------------------

        self.direction_history.append(raw_direction)

        # ---------------------------------------------------------
        # If current direction is already stable,
        # check whether a different direction is consistently
        # appearing.
        # ---------------------------------------------------------

        if raw_direction == self.stable_direction:

            self.candidate_direction = None
            self.candidate_count = 0

            return self.stable_direction

        # ---------------------------------------------------------
        # New candidate direction
        # ---------------------------------------------------------

        if raw_direction != self.candidate_direction:

            self.candidate_direction = raw_direction
            self.candidate_count = 1

        else:

            self.candidate_count += 1

        # ---------------------------------------------------------
        # Prevent very rapid switching.
        # ---------------------------------------------------------

        time_since_change = (
            current_time - self.last_direction_change_time
        )

        if time_since_change < self.minimum_direction_hold:

            return self.stable_direction

        # ---------------------------------------------------------
        # Require repeated confirmation.
        # ---------------------------------------------------------

        if self.candidate_count >= self.required_confirmations:

            self.stable_direction = self.candidate_direction

            self.candidate_direction = None
            self.candidate_count = 0

            self.last_direction_change_time = current_time

        return self.stable_direction

    # =============================================================
    # Detection callback
    # =============================================================

    def detection_callback(self, msg):

        try:

            raw_direction, obstacle_present = (
                self.calculate_raw_direction(msg)
            )

            stable_direction = self.stabilize_direction(
                raw_direction
            )

            # -----------------------------------------------------
            # Determine status
            # -----------------------------------------------------

            if stable_direction == 'STOP':

                status = 'STOP'

            elif obstacle_present:

                if stable_direction == 'FORWARD':
                    status = 'CAUTION'

                elif stable_direction in ('LEFT', 'RIGHT'):
                    status = 'CAUTION'

                else:
                    status = 'CAUTION'

            else:

                status = 'CLEAR'

            # -----------------------------------------------------
            # Publish navigation decision
            # -----------------------------------------------------

            decision = String()

            decision.data = (
                f'{status} | {stable_direction}'
            )

            self.publisher.publish(decision)

            # -----------------------------------------------------
            # Logging
            # -----------------------------------------------------

            self.frame_count += 1

            now = time.time()

            if now - self.last_log_time >= 1.0:

                self.get_logger().info(
                    f'Raw: {raw_direction} | '
                    f'Stable: {stable_direction} | '
                    f'Confirmations: {self.candidate_count} | '
                    f'Obstacle: {obstacle_present}'
                )

                self.last_log_time = now

        except Exception as error:

            self.get_logger().error(
                f'Obstacle decision processing failed: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = ObstacleDecisionNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        node.get_logger().info(
            'Obstacle decision node stopped by user.'
        )

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
