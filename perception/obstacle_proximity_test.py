import cv2
import time
from ultralytics import YOLO


# ============================================================
# NAVIGEN - Obstacle Proximity Test
# ============================================================

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera")
    exit()

# Force MJPEG
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

# Camera settings
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Read actual settings
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("========================================")
print("NAVIGEN - Obstacle Proximity Test")
print("========================================")
print(f"Camera: {width}x{height}")
print("YOLO model: YOLO11n")
print()
print("Proximity is estimated from bounding-box size.")
print("This is NOT true physical distance.")
print()
print("Press Q to quit.")
print()


# Objects that we currently consider obstacles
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


# FPS variables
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

    frame_height, frame_width = frame.shape[:2]

    # --------------------------------------------------------
    # Run YOLO
    # --------------------------------------------------------
    results = model(frame, verbose=False)

    result = results[0]

    # Draw YOLO detections
    annotated_frame = result.plot()

    # --------------------------------------------------------
    # Draw navigation zones
    # --------------------------------------------------------
    left_boundary = frame_width // 3
    right_boundary = (frame_width * 2) // 3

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
    # Risk counters
    # --------------------------------------------------------
    left_risk = 0
    center_risk = 0
    right_risk = 0

    # Track the closest-looking obstacle
    closest_level = "NONE"
    closest_area_ratio = 0.0
    closest_object = "NONE"
    closest_zone = "NONE"

    # --------------------------------------------------------
    # Process detections
    # --------------------------------------------------------
    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            confidence = float(box.conf[0])

            # Ignore weak detections
            if confidence < 0.40:
                continue

            # Ignore classes not considered obstacles
            if class_name not in OBSTACLE_CLASSES:
                continue

            # Bounding box
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)

            # Bounding-box area relative to image area
            box_area = box_width * box_height
            image_area = frame_width * frame_height

            area_ratio = box_area / image_area

            # ------------------------------------------------
            # Estimate proximity
            #
            # These are image-size thresholds only.
            # They are NOT measured distances.
            # ------------------------------------------------
            if area_ratio >= 0.18:
                proximity = "NEAR"

            elif area_ratio >= 0.06:
                proximity = "MEDIUM"

            else:
                proximity = "FAR"

            # Object center
            object_center_x = (x1 + x2) // 2

            # Determine navigation zone
            if object_center_x < left_boundary:

                zone = "LEFT"
                left_risk += 1

            elif object_center_x < right_boundary:

                zone = "CENTER"
                center_risk += 1

            else:

                zone = "RIGHT"
                right_risk += 1

            # ------------------------------------------------
            # Highlight proximity
            # ------------------------------------------------
            label = (
                f"{class_name} "
                f"{confidence:.2f} "
                f"{proximity}"
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # ------------------------------------------------
            # Find largest obstacle
            # ------------------------------------------------
            if area_ratio > closest_area_ratio:

                closest_area_ratio = area_ratio
                closest_level = proximity
                closest_object = class_name
                closest_zone = zone

    # --------------------------------------------------------
    # Navigation decision
    # --------------------------------------------------------
    #
    # If a large obstacle occupies a significant part of the
    # image, treat it as a strong warning.
    #
    if closest_level == "NEAR":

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

    # --------------------------------------------------------
    # Display information panel
    # --------------------------------------------------------
    panel_top = frame_height - 155
    panel_bottom = frame_height - 20

    cv2.rectangle(
        annotated_frame,
        (20, panel_top),
        (650, panel_bottom),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"LEFT RISK: {left_risk}",
        (35, panel_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"CENTER RISK: {center_risk}",
        (210, panel_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"RIGHT RISK: {right_risk}",
        (440, panel_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"CLOSEST: {closest_object}",
        (35, panel_top + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"PROXIMITY: {closest_level}",
        (260, panel_top + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"ZONE: {closest_zone}",
        (500, panel_top + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"NAVIGATION: {navigation}",
        (35, panel_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # FPS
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
    cv2.imshow(
        "NAVIGEN - Obstacle Proximity",
        annotated_frame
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
print("NAVIGEN proximity test stopped.")
print("========================================")
