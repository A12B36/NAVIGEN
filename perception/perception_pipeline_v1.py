import cv2
import time
from ultralytics import YOLO


# ============================================================
# NAVIGEN - Perception Pipeline v1
# ============================================================
#
# Current capabilities:
#   1. YOLO object detection
#   2. ByteTrack object tracking
#   3. Navigation zones
#   4. Approximate proximity from bounding-box size
#   5. Image-space motion estimation
#
# IMPORTANT:
#   Proximity is NOT physical distance.
#   Motion is NOT physical velocity.
#   These will later be replaced/enhanced by depth,
#   visual odometry and SLAM.
# ============================================================


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

MODEL_PATH = "yolo11n.pt"

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAMERA_FPS = 30

CONFIDENCE_THRESHOLD = 0.40

# Image-space movement threshold.
# This is measured in pixels between consecutive frames.
MOTION_THRESHOLD = 8


# ------------------------------------------------------------
# Objects currently treated as navigation obstacles
# ------------------------------------------------------------

OBSTACLE_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "train",
    "chair",
    "bench",
    "dog",
    "cat",
}


# ------------------------------------------------------------
# Load YOLO
# ------------------------------------------------------------

print("========================================")
print("NAVIGEN - Perception Pipeline v1")
print("========================================")
print()
print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully.")
print()


# ------------------------------------------------------------
# Open camera
# ------------------------------------------------------------

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():

    print("ERROR: Could not open camera.")
    exit()


# ------------------------------------------------------------
# Configure camera
# ------------------------------------------------------------

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

cap.set(
    cv2.CAP_PROP_FPS,
    CAMERA_FPS
)


# ------------------------------------------------------------
# Read actual camera settings
# ------------------------------------------------------------

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_setting = cap.get(cv2.CAP_PROP_FPS)


print("Camera configuration:")
print(f"Resolution: {width}x{height}")
print(f"Camera FPS setting: {fps_setting}")
print()
print("Tracker: ByteTrack")
print()
print("Press Q to quit.")
print()


# ------------------------------------------------------------
# Previous tracked-object positions
# ------------------------------------------------------------

previous_positions = {}


# ------------------------------------------------------------
# FPS measurement
# ------------------------------------------------------------

frame_count = 0
start_time = time.time()


# ============================================================
# Main loop
# ============================================================

while True:

    # --------------------------------------------------------
    # Capture frame
    # --------------------------------------------------------

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Could not read camera frame.")
        break


    # --------------------------------------------------------
    # Run YOLO + ByteTrack
    # --------------------------------------------------------

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]


    # --------------------------------------------------------
    # Create clean visualization
    # --------------------------------------------------------

    output = frame.copy()


    # --------------------------------------------------------
    # Navigation zones
    # --------------------------------------------------------

    left_boundary = width // 3
    right_boundary = (width * 2) // 3


    cv2.line(
        output,
        (left_boundary, 0),
        (left_boundary, height),
        (255, 255, 255),
        2
    )

    cv2.line(
        output,
        (right_boundary, 0),
        (right_boundary, height),
        (255, 255, 255),
        2
    )


    # Zone labels

    cv2.putText(
        output,
        "LEFT",
        (50, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "CENTER",
        (width // 2 - 60, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "RIGHT",
        (width - 120, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # Risk counters
    # --------------------------------------------------------

    left_risk = 0
    center_risk = 0
    right_risk = 0


    # --------------------------------------------------------
    # Track closest-looking obstacle
    # --------------------------------------------------------

    closest_area_ratio = 0.0

    closest_object = "NONE"
    closest_zone = "NONE"
    closest_proximity = "NONE"
    closest_motion = "NONE"


    # --------------------------------------------------------
    # Current positions
    # --------------------------------------------------------

    current_positions = {}

    tracked_objects = 0


    # ========================================================
    # Process tracked objects
    # ========================================================

    if (
        result.boxes is not None
        and result.boxes.id is not None
    ):

        track_ids = result.boxes.id.int().cpu().tolist()

        tracked_objects = len(track_ids)


        for box, track_id in zip(
            result.boxes,
            track_ids
        ):

            # ------------------------------------------------
            # Class information
            # ------------------------------------------------

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            confidence = float(box.conf[0])


            # ------------------------------------------------
            # Ignore weak detections
            # ------------------------------------------------

            if confidence < CONFIDENCE_THRESHOLD:

                continue


            # ------------------------------------------------
            # Ignore classes not considered obstacles
            # ------------------------------------------------

            if class_name not in OBSTACLE_CLASSES:

                continue


            # ------------------------------------------------
            # Bounding box
            # ------------------------------------------------

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )


            box_width = max(
                0,
                x2 - x1
            )

            box_height = max(
                0,
                y2 - y1
            )


            # ------------------------------------------------
            # Bounding-box area ratio
            # ------------------------------------------------

            box_area = box_width * box_height

            image_area = width * height

            area_ratio = box_area / image_area


            # ------------------------------------------------
            # Approximate proximity
            # ------------------------------------------------

            if area_ratio >= 0.18:

                proximity = "NEAR"

            elif area_ratio >= 0.06:

                proximity = "MEDIUM"

            else:

                proximity = "FAR"


            # ------------------------------------------------
            # Object center
            # ------------------------------------------------

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2


            current_positions[track_id] = (
                center_x,
                center_y
            )


            # ------------------------------------------------
            # Navigation zone
            # ------------------------------------------------

            if center_x < left_boundary:

                zone = "LEFT"

                left_risk += 1

            elif center_x < right_boundary:

                zone = "CENTER"

                center_risk += 1

            else:

                zone = "RIGHT"

                right_risk += 1


            # ------------------------------------------------
            # Image-space motion
            # ------------------------------------------------

            movement_pixels = 0.0


            if track_id in previous_positions:

                previous_x, previous_y = (
                    previous_positions[track_id]
                )

                dx = center_x - previous_x
                dy = center_y - previous_y

                movement_pixels = (
                    (dx ** 2 + dy ** 2) ** 0.5
                )


            # ------------------------------------------------
            # Motion classification
            # ------------------------------------------------

            if movement_pixels >= MOTION_THRESHOLD:

                motion = "MOVING"

            else:

                motion = "STATIC"


            # ------------------------------------------------
            # Draw bounding box
            # ------------------------------------------------

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                2
            )


            # ------------------------------------------------
            # Draw object center
            # ------------------------------------------------

            cv2.circle(
                output,
                (center_x, center_y),
                5,
                (255, 255, 255),
                -1
            )


            # ------------------------------------------------
            # Object label
            # ------------------------------------------------

            label_1 = (
                f"ID {track_id} | "
                f"{class_name} | "
                f"{confidence:.2f}"
            )

            label_2 = (
                f"{zone} | "
                f"{proximity} | "
                f"{motion}"
            )


            label_y = max(
                y1 - 35,
                20
            )


            cv2.putText(
                output,
                label_1,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )


            cv2.putText(
                output,
                label_2,
                (x1, max(y1 - 10, 40)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )


            # ------------------------------------------------
            # Save the largest detected obstacle
            # ------------------------------------------------

            if area_ratio > closest_area_ratio:

                closest_area_ratio = area_ratio

                closest_object = class_name

                closest_zone = zone

                closest_proximity = proximity

                closest_motion = motion


    # --------------------------------------------------------
    # Update previous positions
    # --------------------------------------------------------

    previous_positions = current_positions


    # ========================================================
    # Navigation decision
    # ========================================================

    if closest_proximity == "NEAR":

        if closest_zone == "CENTER":

            navigation = "STOP / REPLAN"

        elif left_risk == 0:

            navigation = "GO LEFT"

        elif right_risk == 0:

            navigation = "GO RIGHT"

        else:

            navigation = "STOP / REPLAN"

    elif center_risk == 0:

        navigation = "GO CENTER"

    elif left_risk < right_risk:

        navigation = "GO LEFT"

    elif right_risk < left_risk:

        navigation = "GO RIGHT"

    else:

        navigation = "STOP / REPLAN"


    # ========================================================
    # FPS
    # ========================================================

    frame_count += 1

    elapsed_time = time.time() - start_time


    if elapsed_time > 0:

        fps = frame_count / elapsed_time

    else:

        fps = 0


    # ========================================================
    # Information panel
    # ========================================================

    panel_top = height - 175
    panel_bottom = height - 20


    cv2.rectangle(
        output,
        (20, panel_top),
        (720, panel_bottom),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        output,
        f"TRACKED OBJECTS: {tracked_objects}",
        (35, panel_top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        output,
        (
            f"RISK  L:{left_risk}  "
            f"C:{center_risk}  "
            f"R:{right_risk}"
        ),
        (35, panel_top + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        output,
        (
            f"CLOSEST: {closest_object} | "
            f"{closest_proximity} | "
            f"{closest_motion}"
        ),
        (35, panel_top + 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )


    cv2.putText(
        output,
        f"NAVIGATION: {navigation}",
        (35, panel_top + 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
        (255, 255, 255),
        2
    )


    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (width - 150, height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2
    )


    # ========================================================
    # Display
    # ========================================================

    cv2.imshow(
        "NAVIGEN - Perception Pipeline v1",
        output
    )


    # --------------------------------------------------------
    # Quit
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# Cleanup
# ============================================================

cap.release()

cv2.destroyAllWindows()


print()
print("========================================")
print("NAVIGEN perception pipeline stopped.")
print(f"Frames processed: {frame_count}")

if elapsed_time > 0:

    print(f"Average FPS: {frame_count / elapsed_time:.2f}")

print("========================================")
