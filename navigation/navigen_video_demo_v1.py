import sys
import time
from collections import deque

# ---------------------------------------------------------
# NAVIGEN VIDEO DEMONSTRATION V1
# Camera input replaced by prerecorded video.
# Motor control intentionally disabled.
# ---------------------------------------------------------

VENV_SITE_PACKAGES = '/home/vaibhav/NAVIGEN/.venv/lib/python3.10/site-packages'

if VENV_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_SITE_PACKAGES)

import cv2
import numpy as np
import torch

from ultralytics import YOLO


# =========================================================
# CONFIGURATION
# =========================================================

VIDEO_PATH = "/home/vaibhav/NAVIGEN/demo_video.mp4"

YOLO_MODEL = "yolo11n.pt"

DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540

# Video playback speed.
# 1.0 = approximately original speed
# 0.75 = slower
# 1.25 = faster
PLAYBACK_SPEED = 1.0

# YOLO confidence
CONFIDENCE_THRESHOLD = 0.40

# Navigation zones
LEFT_ZONE = (0.00, 0.33)
CENTER_ZONE = (0.33, 0.67)
RIGHT_ZONE = (0.67, 1.00)

# Safety thresholds
HIGH_RISK = 0.70
MEDIUM_RISK = 0.40

# Number of frames used to stabilize decisions
DECISION_HISTORY_LENGTH = 7

# Number of confirmations needed before changing state
REQUIRED_CONFIRMATIONS = 4


# =========================================================
# GLOBAL DEVICE
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# LOAD YOLO
# =========================================================

print("=" * 70)
print("NAVIGEN - VIDEO AUTONOMOUS NAVIGATION DEMONSTRATION V1")
print("=" * 70)

print(f"[INFO] Device: {DEVICE}")
print("[INFO] Loading YOLO11n...")

yolo = YOLO(YOLO_MODEL)

print("[INFO] YOLO11n loaded successfully.")


# =========================================================
# LOAD MiDaS
# =========================================================

print("[INFO] Loading MiDaS_small relative depth model...")

try:
    midas = torch.hub.load(
        "intel-isl/MiDaS",
        "MiDaS_small"
    )

    midas.to(DEVICE)
    midas.eval()

    midas_transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms"
    )

    transform = midas_transforms.small_transform

    print("[INFO] MiDaS_small loaded successfully.")

except Exception as error:
    print("[ERROR] Could not load MiDaS:")
    print(error)
    print()
    print("Make sure the MiDaS model is already available.")
    sys.exit(1)


# =========================================================
# OPEN VIDEO
# =========================================================

print()
print(f"[INFO] Opening video:")
print(VIDEO_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("[ERROR] Could not open prerecorded video.")
    print()
    print("Change VIDEO_PATH at the top of this program.")
    sys.exit(1)

video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_fps = cap.get(cv2.CAP_PROP_FPS)

if video_fps <= 0:
    video_fps = 30.0

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / video_fps if video_fps > 0 else 0

print(
    f"[INFO] Video resolution: "
    f"{video_width}x{video_height}"
)

print(f"[INFO] Video FPS: {video_fps:.2f}")
print(f"[INFO] Total frames: {total_frames}")
print(f"[INFO] Duration: {duration:.2f} seconds")

print()
print("[INFO] Starting NAVIGEN video demonstration...")
print("[INFO] Press Q to quit.")
print("[INFO] Press R to restart the video.")
print("=" * 70)


# =========================================================
# DECISION HISTORY
# =========================================================

decision_history = deque(
    maxlen=DECISION_HISTORY_LENGTH
)

last_stable_decision = "FORWARD"
last_stable_state = "CLEAR"

pending_decision = None
pending_count = 0


# =========================================================
# FPS
# =========================================================

frame_counter = 0
fps_start = time.time()
display_fps = 0.0


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_zone(x_center, width):
    """
    Convert image x-position into LEFT/CENTER/RIGHT zone.
    """

    ratio = x_center / max(width, 1)

    if ratio < CENTER_ZONE[0]:
        return "LEFT"

    if ratio < CENTER_ZONE[1]:
        return "CENTER"

    return "RIGHT"


def calculate_object_risk(box, frame_width, frame_height, confidence):
    """
    Estimate navigation risk from bounding-box size,
    position and confidence.

    This is NOT metric distance.
    """

    x1, y1, x2, y2 = box

    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)

    area_ratio = (
        box_width * box_height
    ) / float(frame_width * frame_height)

    # Larger object = approximately closer/more important.
    size_risk = min(area_ratio * 5.0, 1.0)

    # Object near bottom of image is generally more relevant
    # to the rover's immediate path.
    bottom_ratio = y2 / max(frame_height, 1)

    proximity_risk = min(bottom_ratio, 1.0)

    risk = (
        0.50 * size_risk +
        0.25 * proximity_risk +
        0.25 * confidence
    )

    return min(max(risk, 0.0), 1.0)


def calculate_depth(frame):
    """
    Generate relative monocular depth.

    MiDaS output is relative depth, NOT metric distance.
    """

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    input_batch = transform(rgb).to(DEVICE)

    with torch.no_grad():

        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()

    # Normalize for visualization.
    depth_min = depth.min()
    depth_max = depth.max()

    if depth_max - depth_min < 1e-6:
        depth_normalized = np.zeros_like(depth)
    else:
        depth_normalized = (
            (depth - depth_min) /
            (depth_max - depth_min)
        )

    return depth, depth_normalized


def calculate_traversability(
    depth_normalized,
    obstacle_mask
):
    """
    Basic traversability estimation.

    Higher value = more traversable.
    """

    # MiDaS visualization:
    # brighter/darker regions represent relative depth.
    #
    # We use image gradients as a simple scene-change cue.

    gradient_x = cv2.Sobel(
        depth_normalized,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        depth_normalized,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    gradient = cv2.magnitude(
        gradient_x,
        gradient_y
    )

    gradient = cv2.normalize(
        gradient,
        None,
        0.0,
        1.0,
        cv2.NORM_MINMAX
    )

    traversability = 1.0 - gradient

    # Penalize detected objects.
    traversability[obstacle_mask > 0] *= 0.15

    traversability = np.clip(
        traversability,
        0.0,
        1.0
    )

    return traversability


def create_cost_map(
    traversability,
    obstacle_mask
):
    """
    Convert traversability into navigation cost.

    0   = low cost / safer
    1   = high cost / dangerous
    """

    cost = 1.0 - traversability

    cost[obstacle_mask > 0] = 1.0

    # Smooth cost map.
    cost = cv2.GaussianBlur(
        cost.astype(np.float32),
        (21, 21),
        0
    )

    return np.clip(cost, 0.0, 1.0)


def get_direction_costs(
    cost_map,
    obstacle_mask
):
    """
    Calculate LEFT/CENTER/RIGHT navigation costs.
    """

    height, width = cost_map.shape

    # Focus more strongly on the lower portion,
    # representing the immediate ground/path region.
    y_start = int(height * 0.45)

    region = cost_map[y_start:, :]

    left = region[:, :int(width * 0.33)]
    center = region[
        :,
        int(width * 0.33):int(width * 0.67)
    ]
    right = region[:, int(width * 0.67):]

    left_cost = float(np.mean(left))
    center_cost = float(np.mean(center))
    right_cost = float(np.mean(right))

    # Add explicit obstacle penalty.
    mask_region = obstacle_mask[y_start:, :]

    left_occ = np.mean(
        mask_region[:, :int(width * 0.33)] > 0
    )

    center_occ = np.mean(
        mask_region[
            :,
            int(width * 0.33):int(width * 0.67)
        ] > 0
    )

    right_occ = np.mean(
        mask_region[:, int(width * 0.67):] > 0
    )

    left_cost += float(left_occ) * 0.8
    center_cost += float(center_occ) * 0.8
    right_cost += float(right_occ) * 0.8

    return {
        "LEFT": min(left_cost, 2.0),
        "CENTER": min(center_cost, 2.0),
        "RIGHT": min(right_cost, 2.0)
    }


def choose_navigation_direction(costs):
    """
    Select the lowest-cost direction.
    """

    left = costs["LEFT"]
    center = costs["CENTER"]
    right = costs["RIGHT"]

    minimum = min(left, center, right)

    if minimum == left:
        return "LEFT"

    if minimum == right:
        return "RIGHT"

    return "FORWARD"


def calculate_safety_state(
    costs,
    obstacle_count,
    max_object_risk
):
    """
    Safety decision.

    STOP has highest priority.
    """

    center = costs["CENTER"]

    if max_object_risk >= HIGH_RISK:
        return "STOP"

    if center >= 0.90 and obstacle_count > 0:
        return "STOP"

    if (
        max_object_risk >= MEDIUM_RISK
        or center >= 0.55
    ):
        return "CAUTION"

    return "CLEAR"


def stabilize_decision(
    raw_decision,
    raw_state
):
    """
    Temporal stabilization prevents rapid decision changes.
    """

    global last_stable_decision
    global last_stable_state
    global pending_decision
    global pending_count

    candidate = f"{raw_state}|{raw_decision}"

    current = (
        f"{last_stable_state}|"
        f"{last_stable_decision}"
    )

    if candidate == current:
        pending_decision = None
        pending_count = 0
        return (
            last_stable_state,
            last_stable_decision
        )

    if candidate != pending_decision:

        pending_decision = candidate
        pending_count = 1

    else:

        pending_count += 1

    if pending_count >= REQUIRED_CONFIRMATIONS:

        last_stable_state = raw_state
        last_stable_decision = raw_decision

        pending_decision = None
        pending_count = 0

    return (
        last_stable_state,
        last_stable_decision
    )


def colorize_depth(depth_normalized):
    """
    Convert relative depth to display image.
    """

    depth_uint8 = (
        depth_normalized * 255
    ).astype(np.uint8)

    return cv2.applyColorMap(
        depth_uint8,
        cv2.COLORMAP_TURBO
    )


def colorize_traversability(traversability):
    """
    Convert traversability to display image.
    """

    image = (
        traversability * 255
    ).astype(np.uint8)

    return cv2.applyColorMap(
        image,
        cv2.COLORMAP_VIRIDIS
    )


def colorize_cost_map(cost_map):
    """
    Convert navigation cost to display image.
    """

    image = (
        cost_map * 255
    ).astype(np.uint8)

    return cv2.applyColorMap(
        image,
        cv2.COLORMAP_JET
    )


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print()
        print("[INFO] End of video reached.")
        print("[INFO] Press R to restart or Q to quit.")

        # Hold on last frame until user decides.
        while True:

            key = cv2.waitKey(100) & 0xFF

            if key == ord("q"):
                cap.release()

                cv2.destroyAllWindows()

                print("[INFO] NAVIGEN video demo stopped.")
                sys.exit(0)

            if key == ord("r"):

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )

                break

        continue

    frame_counter += 1

    frame_height, frame_width = frame.shape[:2]

    # -----------------------------------------------------
    # YOLO + BYTE TRACK
    # -----------------------------------------------------

    results = yolo.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    obstacle_mask = np.zeros(
        (frame_height, frame_width),
        dtype=np.uint8
    )

    detections = []

    max_object_risk = 0.0

    # -----------------------------------------------------
    # PROCESS DETECTIONS
    # -----------------------------------------------------

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(
                box.conf[0].item()
            )

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
            )

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(frame_width - 1, int(x2))
            y2 = min(frame_height - 1, int(y2))

            class_id = int(
                box.cls[0].item()
            )

            class_name = yolo.names[class_id]

            center_x = (
                x1 + x2
            ) / 2.0

            zone = get_zone(
                center_x,
                frame_width
            )

            risk = calculate_object_risk(
                (x1, y1, x2, y2),
                frame_width,
                frame_height,
                confidence
            )

            max_object_risk = max(
                max_object_risk,
                risk
            )

            track_id = None

            if box.id is not None:
                track_id = int(
                    box.id[0].item()
                )

            detections.append({
                "box": (x1, y1, x2, y2),
                "class": class_name,
                "confidence": confidence,
                "zone": zone,
                "risk": risk,
                "track_id": track_id
            })

            # Add obstacle to mask.
            obstacle_mask[
                y1:y2,
                x1:x2
            ] = 255

    # -----------------------------------------------------
    # DEPTH
    # -----------------------------------------------------

    depth_raw, depth_normalized = calculate_depth(
        frame
    )

    # -----------------------------------------------------
    # TRAVERSABILITY
    # -----------------------------------------------------

    traversability = calculate_traversability(
        depth_normalized,
        obstacle_mask
    )

    # -----------------------------------------------------
    # COST MAP
    # -----------------------------------------------------

    cost_map = create_cost_map(
        traversability,
        obstacle_mask
    )

    # -----------------------------------------------------
    # NAVIGATION COSTS
    # -----------------------------------------------------

    costs = get_direction_costs(
        cost_map,
        obstacle_mask
    )

    # -----------------------------------------------------
    # PLANNER
    # -----------------------------------------------------

    raw_direction = choose_navigation_direction(
        costs
    )

    # -----------------------------------------------------
    # SAFETY
    # -----------------------------------------------------

    raw_state = calculate_safety_state(
        costs,
        len(detections),
        max_object_risk
    )

    # Safety override.
    if raw_state == "STOP":
        raw_direction = "STOP"

    # -----------------------------------------------------
    # TEMPORAL STABILIZATION
    # -----------------------------------------------------

    stable_state, stable_direction = (
        stabilize_decision(
            raw_direction,
            raw_state
        )
    )

    # -----------------------------------------------------
    # FPS
    # -----------------------------------------------------

    elapsed = time.time() - fps_start

    if elapsed >= 1.0:

        display_fps = (
            frame_counter / elapsed
        )

        frame_counter = 0
        fps_start = time.time()

    # =====================================================
    # WINDOW 1 - YOLO
    # =====================================================

    yolo_view = frame.copy()

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        label = (
            f'{detection["class"]} '
            f'{detection["confidence"]:.2f}'
        )

        if detection["track_id"] is not None:

            label += (
                f' ID:{detection["track_id"]}'
            )

        cv2.rectangle(
            yolo_view,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            yolo_view,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            yolo_view,
            (
                f'{detection["zone"]} '
                f'R:{detection["risk"]:.2f}'
            ),
            (x1, min(
                frame_height - 10,
                y2 + 20
            )),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

    # Draw navigation zones.
    cv2.line(
        yolo_view,
        (int(frame_width * 0.33), 0),
        (int(frame_width * 0.33), frame_height),
        (255, 255, 0),
        1
    )

    cv2.line(
        yolo_view,
        (int(frame_width * 0.67), 0),
        (int(frame_width * 0.67), frame_height),
        (255, 255, 0),
        1
    )

    cv2.putText(
        yolo_view,
        f"YOLO11n + ByteTrack | Objects: {len(detections)}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        yolo_view,
        f"FPS: {display_fps:.1f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    # =====================================================
    # WINDOW 2 - DEPTH
    # =====================================================

    depth_view = colorize_depth(
        depth_normalized
    )

    cv2.putText(
        depth_view,
        "MiDaS Relative Depth",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        depth_view,
        "RELATIVE - NOT METRIC",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # =====================================================
    # WINDOW 3 - TRAVERSABILITY
    # =====================================================

    traversability_view = (
        colorize_traversability(
            traversability
        )
    )

    mean_traversability = float(
        np.mean(traversability)
    )

    cv2.putText(
        traversability_view,
        (
            f"Traversability: "
            f"{mean_traversability * 100:.1f}%"
        ),
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # =====================================================
    # WINDOW 4 - COST MAP
    # =====================================================

    cost_view = colorize_cost_map(
        cost_map
    )

    cv2.putText(
        cost_view,
        "LOCAL NAVIGATION COST MAP",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        cost_view,
        (
            f"L:{costs['LEFT']:.2f}  "
            f"C:{costs['CENTER']:.2f}  "
            f"R:{costs['RIGHT']:.2f}"
        ),
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # =====================================================
    # WINDOW 5 - NAVIGATION DECISION
    # =====================================================

    decision_view = np.zeros(
        (500, 900, 3),
        dtype=np.uint8
    )

    cv2.putText(
        decision_view,
        "NAVIGEN - NAVIGATION DECISION",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2
    )

    cv2.putText(
        decision_view,
        f"RAW DIRECTION : {raw_direction}",
        (40, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        decision_view,
        f"STABLE DIRECTION : {stable_direction}",
        (40, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        decision_view,
        f"RAW SAFETY : {raw_state}",
        (40, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        decision_view,
        f"STABLE SAFETY : {stable_state}",
        (40, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        decision_view,
        (
            f"LEFT COST   : "
            f"{costs['LEFT']:.3f}"
        ),
        (40, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        decision_view,
        (
            f"CENTER COST : "
            f"{costs['CENTER']:.3f}"
        ),
        (40, 370),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        decision_view,
        (
            f"RIGHT COST  : "
            f"{costs['RIGHT']:.3f}"
        ),
        (40, 410),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        decision_view,
        (
            f"OBJECTS: {len(detections)} | "
            f"MAX RISK: {max_object_risk:.2f}"
        ),
        (40, 460),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # =====================================================
    # RESIZE
    # =====================================================

    yolo_view = cv2.resize(
        yolo_view,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    depth_view = cv2.resize(
        depth_view,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    traversability_view = cv2.resize(
        traversability_view,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    cost_view = cv2.resize(
        cost_view,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    # =====================================================
    # DISPLAY
    # =====================================================

    cv2.imshow(
        "NAVIGEN - YOLO",
        yolo_view
    )

    cv2.imshow(
        "NAVIGEN - Depth",
        depth_view
    )

    cv2.imshow(
        "NAVIGEN - Traversability",
        traversability_view
    )

    cv2.imshow(
        "NAVIGEN - Cost Map",
        cost_view
    )

    cv2.imshow(
        "NAVIGEN - Navigation Decision",
        decision_view
    )

    # =====================================================
    # KEYBOARD
    # =====================================================

    delay = max(
        1,
        int(
            1000 /
            (video_fps * PLAYBACK_SPEED)
        )
    )

    key = cv2.waitKey(delay) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("r"):

        print("[INFO] Restarting video...")

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            0
        )


# =========================================================
# CLEANUP
# =========================================================

cap.release()

cv2.destroyAllWindows()

print()
print("=" * 70)
print("NAVIGEN video demonstration stopped.")
print("=" * 70)
