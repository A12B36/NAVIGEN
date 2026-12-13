import cv2
import time
from ultralytics import YOLO


# ============================================================
# NAVIGEN - Object Tracking Test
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

# Read actual camera settings
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("========================================")
print("NAVIGEN - Object Tracking Test")
print("========================================")
print(f"Camera: {width}x{height}")
print("Model: YOLO11n")
print("Tracker: ByteTrack")
print()
print("Press Q to quit.")
print()


# ------------------------------------------------------------
# FPS variables
# ------------------------------------------------------------

frame_count = 0
start_time = time.time()


while True:

    # --------------------------------------------------------
    # Read camera frame
    # --------------------------------------------------------

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame")
        break

    # --------------------------------------------------------
    # Run YOLO tracking
    #
    # persist=True tells YOLO to maintain object identities
    # across consecutive frames.
    # --------------------------------------------------------

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]

    # --------------------------------------------------------
    # Draw tracking results
    # --------------------------------------------------------

    annotated_frame = result.plot()

    # --------------------------------------------------------
    # Draw navigation zones
    # --------------------------------------------------------

    left_boundary = width // 3
    right_boundary = (width * 2) // 3

    cv2.line(
        annotated_frame,
        (left_boundary, 0),
        (left_boundary, height),
        (255, 255, 255),
        2
    )

    cv2.line(
        annotated_frame,
        (right_boundary, 0),
        (right_boundary, height),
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
        (width // 2 - 60, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        "RIGHT",
        (width - 120, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Count tracked objects
    # --------------------------------------------------------

    tracked_objects = 0

    if result.boxes is not None and result.boxes.id is not None:

        track_ids = result.boxes.id.int().cpu().tolist()

        tracked_objects = len(track_ids)

        # ----------------------------------------------------
        # Process every tracked object
        # ----------------------------------------------------

        for box, track_id in zip(
            result.boxes,
            track_ids
        ):

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            # Object center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Determine navigation zone
            if center_x < left_boundary:

                zone = "LEFT"

            elif center_x < right_boundary:

                zone = "CENTER"

            else:

                zone = "RIGHT"

            # ------------------------------------------------
            # Display tracking information
            # ------------------------------------------------

            tracking_text = (
                f"ID {track_id} | "
                f"{class_name} | "
                f"{confidence:.2f} | "
                f"{zone}"
            )

            text_y = max(y1 - 10, 20)

            cv2.putText(
                annotated_frame,
                tracking_text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            # Draw object center
            cv2.circle(
                annotated_frame,
                (center_x, center_y),
                5,
                (255, 255, 255),
                -1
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

    # --------------------------------------------------------
    # Information panel
    # --------------------------------------------------------

    panel_top = height - 105
    panel_bottom = height - 20

    cv2.rectangle(
        annotated_frame,
        (20, panel_top),
        (500, panel_bottom),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"TRACKED OBJECTS: {tracked_objects}",
        (35, panel_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (35, panel_top + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    cv2.imshow(
        "NAVIGEN - Object Tracking",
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
print("NAVIGEN tracking test stopped.")
print("========================================")
