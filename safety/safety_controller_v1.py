import cv2
import numpy as np
import time

from ultralytics import YOLO
import torch


# ============================================================
# NAVIGEN - SAFETY CONTROLLER V1
# ============================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

YOLO_MODEL = "yolo11n.pt"

# Safety thresholds
MIN_TRAVERSABILITY = 35.0

# Relative depth thresholds.
# These are NOT metric distances.
DEPTH_HIGH = 0.72
DEPTH_MEDIUM = 0.55

# Object confidence
MIN_OBJECT_CONF = 0.50

# Classes that can create navigation risk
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
    "cat"
}


# ============================================================
# TRAVERSABILITY
# ============================================================

def calculate_traversability(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Basic candidate traversable region.
    mask = (
        (v > 45) &
        (v < 245) &
        (s < 180)
    ).astype(np.uint8) * 255

    kernel = np.ones((7, 7), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


def get_traversability_scores(mask):
    h, w = mask.shape

    third = w // 3

    left = mask[:, :third]
    center = mask[:, third:2 * third]
    right = mask[:, 2 * third:]

    left_score = 100.0 * np.count_nonzero(left) / left.size
    center_score = 100.0 * np.count_nonzero(center) / center.size
    right_score = 100.0 * np.count_nonzero(right) / right.size

    return left_score, center_score, right_score


# ============================================================
# DEPTH
# ============================================================

def load_depth_model():

    print()
    print("Loading MiDaS depth model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    midas = torch.hub.load(
        "intel-isl/MiDaS",
        "MiDaS_small"
    )

    midas.to(device)
    midas.eval()

    transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms"
    )

    transform = transforms.small_transform

    print("MiDaS model loaded successfully.")

    return midas, transform, device


def calculate_relative_depth(frame, midas, transform, device):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    input_batch = transform(rgb).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth = prediction.cpu().numpy()

    # Normalize to 0-1 for relative comparison.
    min_value = np.min(depth)
    max_value = np.max(depth)

    if max_value - min_value < 1e-6:
        normalized = np.zeros_like(depth)
    else:
        normalized = (
            depth - min_value
        ) / (
            max_value - min_value
        )

    return normalized


def get_depth_scores(depth):

    h, w = depth.shape

    # Focus on lower/forward navigation region.
    y1 = int(h * 0.45)
    y2 = int(h * 0.90)

    x1 = 0
    x2 = w

    roi = depth[y1:y2, x1:x2]

    third = roi.shape[1] // 3

    left = roi[:, :third]
    center = roi[:, third:2 * third]
    right = roi[:, 2 * third:]

    # Higher MiDaS inverse-depth generally indicates closer structure.
    left_score = float(np.percentile(left, 85))
    center_score = float(np.percentile(center, 85))
    right_score = float(np.percentile(right, 85))

    return left_score, center_score, right_score


# ============================================================
# YOLO OBSTACLE ANALYSIS
# ============================================================

def detect_obstacles(model, frame):

    results = model(
        frame,
        verbose=False
    )

    detections = []

    if len(results) == 0:
        return detections

    result = results[0]

    if result.boxes is None:
        return detections

    names = result.names

    for box in result.boxes:

        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = names[cls_id]

        if class_name not in OBSTACLE_CLASSES:
            continue

        if confidence < MIN_OBJECT_CONF:
            continue

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        box_area = max(1, (x2 - x1) * (y2 - y1))
        frame_area = frame.shape[0] * frame.shape[1]

        area_ratio = box_area / frame_area

        frame_center = frame.shape[1] / 2

        if center_x < frame_center / 1.5:
            zone = "LEFT"

        elif center_x > frame_center * 1.5:
            zone = "RIGHT"

        else:
            zone = "CENTER"

        detections.append({
            "class": class_name,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2),
            "zone": zone,
            "area_ratio": area_ratio
        })

    return detections


# ============================================================
# PERCEPTION CONFIDENCE
# ============================================================

def calculate_perception_confidence(detections):

    if not detections:
        return 0.80

    confidences = [
        d["confidence"]
        for d in detections
    ]

    return float(np.mean(confidences))


# ============================================================
# NAVIGATION DIRECTION
# ============================================================

def choose_navigation_direction(
    left_trav,
    center_trav,
    right_trav
):

    scores = {
        "LEFT": left_trav,
        "CENTER": center_trav,
        "RIGHT": right_trav
    }

    return max(
        scores,
        key=scores.get
    )


# ============================================================
# SAFETY DECISION
# ============================================================

def safety_decision(
    detections,
    left_trav,
    center_trav,
    right_trav,
    left_depth,
    center_depth,
    right_depth,
    perception_confidence
):

    # --------------------------------------------------------
    # 1. Determine best traversable direction
    # --------------------------------------------------------

    direction = choose_navigation_direction(
        left_trav,
        center_trav,
        right_trav
    )

    # --------------------------------------------------------
    # 2. Find dangerous center obstacles
    # --------------------------------------------------------

    center_obstacle = False
    large_center_obstacle = False

    for d in detections:

        if d["zone"] != "CENTER":
            continue

        center_obstacle = True

        # Large image-space obstacle.
        # This is only a relative indicator.
        if d["area_ratio"] > 0.08:
            large_center_obstacle = True

    # --------------------------------------------------------
    # 3. Determine depth danger
    # --------------------------------------------------------

    center_depth_danger = center_depth >= DEPTH_HIGH
    center_depth_warning = center_depth >= DEPTH_MEDIUM

    # --------------------------------------------------------
    # 4. Low confidence -> STOP
    # --------------------------------------------------------

    if perception_confidence < 0.45:

        return (
            "STOP",
            "LOW PERCEPTION CONFIDENCE",
            direction
        )

    # --------------------------------------------------------
    # 5. Center blocked + alternative path -> REPLAN
    # --------------------------------------------------------

    if center_obstacle:

        if direction != "CENTER" and center_trav >= MIN_TRAVERSABILITY:

            return (
                "REPLAN",
                f"CENTER OBSTACLE - USE {direction}",
                direction
            )

    # --------------------------------------------------------
    # 6. Large center obstacle -> STOP
    # --------------------------------------------------------

    if large_center_obstacle:

        return (
            "STOP",
            "LARGE CENTER OBSTACLE",
            direction
        )

    # --------------------------------------------------------
    # 7. Strong depth warning -> STOP
    # --------------------------------------------------------

    if center_depth_danger:

        return (
            "STOP",
            "HIGH RELATIVE DEPTH RISK",
            direction
        )

    # --------------------------------------------------------
    # 8. Poor center traversability -> REPLAN
    # --------------------------------------------------------

    if center_trav < MIN_TRAVERSABILITY:

        if direction != "CENTER":

            return (
                "REPLAN",
                f"LOW CENTER TRAVERSABILITY - USE {direction}",
                direction
            )

        return (
            "STOP",
            "NO SAFE TRAVERSABLE PATH",
            direction
        )

    # --------------------------------------------------------
    # 9. Moderate risk -> SLOW
    # --------------------------------------------------------

    if center_obstacle or center_depth_warning:

        return (
            "SLOW",
            "MODERATE NAVIGATION RISK",
            direction
        )

    # --------------------------------------------------------
    # 10. Otherwise GO
    # --------------------------------------------------------

    return (
        "GO",
        "PATH ACCEPTABLE",
        direction
    )


# ============================================================
# VISUALIZATION
# ============================================================

def draw_depth_bar(frame, x, y, value):

    bar_width = 180
    bar_height = 18

    cv2.rectangle(
        frame,
        (x, y),
        (x + bar_width, y + bar_height),
        (40, 40, 40),
        -1
    )

    filled = int(
        np.clip(value, 0.0, 1.0) * bar_width
    )

    cv2.rectangle(
        frame,
        (x, y),
        (x + filled, y + bar_height),
        (255, 255, 255),
        -1
    )


def draw_detections(frame, detections):

    for d in detections:

        x1, y1, x2, y2 = d["bbox"]

        label = (
            f'{d["class"]} '
            f'{d["confidence"]:.2f} '
            f'{d["zone"]}'
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            label,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )


def draw_safety_state(frame, state):

    if state == "GO":
        text = "SAFETY: GO"

    elif state == "SLOW":
        text = "SAFETY: SLOW"

    elif state == "REPLAN":
        text = "SAFETY: REPLAN"

    else:
        text = "SAFETY: STOP"

    cv2.putText(
        frame,
        text,
        (30, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        3
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("==============================================")
    print(" NAVIGEN - SAFETY CONTROLLER V1")
    print("==============================================")
    print()

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print("Loading YOLO model...")

    model = YOLO(YOLO_MODEL)

    print("YOLO model loaded successfully.")

    # --------------------------------------------------------
    # Load MiDaS
    # --------------------------------------------------------

    midas, transform, device = load_depth_model()

    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_V4L2
    )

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
        30
    )

    if not cap.isOpened():

        print("ERROR: Camera could not be opened.")
        return

    print("Camera started.")
    print()
    print("Safety controller active.")
    print("MOTOR CONTROL: DISABLED")
    print("Press Q to quit.")
    print()

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    previous_time = time.time()

    fps = 0.0

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:

            print("Camera frame failed.")
            break

        # ----------------------------------------------------
        # Resize if necessary
        # ----------------------------------------------------

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        # ----------------------------------------------------
        # Traversability
        # ----------------------------------------------------

        roi_start = int(
            FRAME_HEIGHT * 0.45
        )

        roi = frame[
            roi_start:,
            :
        ]

        trav_mask = calculate_traversability(
            roi
        )

        left_trav, center_trav, right_trav = (
            get_traversability_scores(
                trav_mask
            )
        )

        # ----------------------------------------------------
        # Depth
        # ----------------------------------------------------

        depth = calculate_relative_depth(
            frame,
            midas,
            transform,
            device
        )

        left_depth, center_depth, right_depth = (
            get_depth_scores(depth)
        )

        # ----------------------------------------------------
        # Object detection
        # ----------------------------------------------------

        detections = detect_obstacles(
            model,
            frame
        )

        perception_confidence = (
            calculate_perception_confidence(
                detections
            )
        )

        # ----------------------------------------------------
        # Safety decision
        # ----------------------------------------------------

        state, reason, direction = safety_decision(

            detections,

            left_trav,
            center_trav,
            right_trav,

            left_depth,
            center_depth,
            right_depth,

            perception_confidence
        )

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()

        dt = current_time - previous_time

        if dt > 0:

            instant_fps = 1.0 / dt

            fps = (
                0.9 * fps +
                0.1 * instant_fps
            )

        previous_time = current_time

        # ----------------------------------------------------
        # Draw detections
        # ----------------------------------------------------

        draw_detections(
            frame,
            detections
        )

        # ----------------------------------------------------
        # Draw navigation zones
        # ----------------------------------------------------

        cv2.line(
            frame,
            (FRAME_WIDTH // 3, roi_start),
            (FRAME_WIDTH // 3, FRAME_HEIGHT),
            (255, 255, 255),
            2
        )

        cv2.line(
            frame,
            (2 * FRAME_WIDTH // 3, roi_start),
            (2 * FRAME_WIDTH // 3, FRAME_HEIGHT),
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Overlay information
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"LEFT TRAV: {left_trav:.1f}%",
            (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"CENTER TRAV: {center_trav:.1f}%",
            (300, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"RIGHT TRAV: {right_trav:.1f}%",
            (650, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"NAVIGATION: {direction}",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"DEPTH L/C/R: "
            f"{left_depth:.2f} / "
            f"{center_depth:.2f} / "
            f"{right_depth:.2f}",
            (30, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"PERCEPTION CONF: "
            f"{perception_confidence:.2f}",
            (30, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"REASON: {reason}",
            (30, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (30, 310),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Safety state
        # ----------------------------------------------------

        draw_safety_state(
            frame,
            state
        )

        # ----------------------------------------------------
        # Motor status
        # ----------------------------------------------------

        cv2.putText(
            frame,
            "MOTOR CONTROL: DISABLED",
            (30, FRAME_HEIGHT - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "NAVIGEN - Safety Controller",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()

    cv2.destroyAllWindows()

    print()
    print("==============================================")
    print(" SAFETY CONTROLLER TEST STOPPED")
    print("==============================================")
    print()
    print("Motor control was NOT activated.")


if __name__ == "__main__":
    main()
