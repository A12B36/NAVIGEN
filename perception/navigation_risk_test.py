import cv2
import time
from ultralytics import YOLO


# ============================================================
# NAVIGEN - Navigation Risk Test
# ============================================================

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera")
    exit()

# Force MJPEG
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Read actual camera settings
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("========================================")
print("NAVIGEN - Navigation Risk Test")
print("========================================")
print(f"Camera: {width}x{height}")
print("YOLO model: YOLO11n")
print()
print("Press Q to quit.")
print()


# Classes that we consider potential navigation obstacles.
# YOLO11n COCO classes include these common objects.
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


# FPS measurement
frame_count = 0
start_time = time.time()

while True:

    # --------------------------------------------------------
    # Read camera frame
    # --------------------------------------------------------
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read frame")
        break

    # --------------------------------------------------------
    # Run YOLO
    # --------------------------------------------------------
    results = model(frame, verbose=False)

    result = results[0]

    # Draw YOLO detections
    annotated_frame = result.plot()

    # --------------------------------------------------------
    # Divide image into three navigation zones
    # --------------------------------------------------------
    frame_height, frame_width = frame.shape[:2]

    left_boundary = frame_width // 3
    right_boundary = (frame_width * 2) // 3

    # Draw zone boundaries
    cv2.line(
        annotated_frame,
        (left_boundary, 0),
        (left_boundary, frame_height),
        (255, 255, 255),
        2
    )

    cv2.line(
        annotated_frame,
        (right_boundary, 0),
        (right_boundary, frame_height),
        (255, 255, 255),
        2
    )

    # Zone names
    cv2.putText(
        annotated_frame,
        "LEFT",
        (50, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        "CENTER",
        (frame_width // 2 - 60, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        "RIGHT",
        (frame_width - 120, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Navigation risk counters
    # --------------------------------------------------------
    left_risk = 0
    center_risk = 0
    right_risk = 0

    detected_obstacles = []

    # --------------------------------------------------------
    # Process YOLO detections
    # --------------------------------------------------------
    if result.boxes is not None:

        for box in result.boxes:

            # Get class ID
            class_id = int(box.cls[0])

            # Get class name
            class_name = model.names[class_id]

            # Get confidence
            confidence = float(box.conf[0])

            # Ignore low-confidence detections
            if confidence < 0.40:
                continue

            # Ignore objects that are not currently considered
            # potential navigation obstacles.
            if class_name not in OBSTACLE_CLASSES:
                continue

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Center of bounding box
            object_center_x = (x1 + x2) // 2

            # Determine zone
            if object_center_x < left_boundary:
                zone = "LEFT"
                left_risk += 1

            elif object_center_x < right_boundary:
                zone = "CENTER"
                center_risk += 1

            else:
                zone = "RIGHT"
                right_risk += 1

            detected_obstacles.append(
                f"{class_name} ({confidence:.2f}) -> {zone}"
            )

    # --------------------------------------------------------
    # Select navigation direction
    # --------------------------------------------------------
    if center_risk == 0:
        navigation = "GO CENTER"

    elif left_risk < right_risk:
        navigation = "GO LEFT"

    elif right_risk < left_risk:
        navigation = "GO RIGHT"

    else:
        navigation = "STOP / REPLAN"

    # --------------------------------------------------------
    # Display navigation information
    # --------------------------------------------------------
    cv2.rectangle(
        annotated_frame,
        (20, frame_height - 115),
        (600, frame_height - 20),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"LEFT RISK: {left_risk}",
        (35, frame_height - 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"CENTER RISK: {center_risk}",
        (200, frame_height - 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"RIGHT RISK: {right_risk}",
        (410, frame_height - 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"NAVIGATION: {navigation}",
        (35, frame_height - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # FPS calculation
    # --------------------------------------------------------
    frame_count += 1

    elapsed_time = time.time() - start_time

    if elapsed_time > 0:
        fps = frame_count / elapsed_time
    else:
        fps = 0

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (frame_width - 150, frame_height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Show result
    # --------------------------------------------------------
    cv2.imshow("NAVIGEN - Navigation Risk", annotated_frame)

    # --------------------------------------------------------
    # Quit with Q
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
print("NAVIGEN test stopped.")
print("========================================")
