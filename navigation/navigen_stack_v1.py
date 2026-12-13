import cv2
import numpy as np
import torch
import time
from ultralytics import YOLO

print("=" * 70)
print("NAVIGEN - INTEGRATED AUTONOMOUS NAVIGATION STACK V1")
print("=" * 70)

# ============================================================
# CONFIGURATION
# ============================================================

WIDTH = 1280
HEIGHT = 720

# Navigation zones
LEFT = "LEFT"
CENTER = "CENTER"
RIGHT = "RIGHT"

# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera started.")

# ============================================================
# YOLO
# ============================================================

print("Loading YOLO11n...")

yolo = YOLO("yolo11n.pt")

print("YOLO11n loaded.")

# ============================================================
# MiDaS
# ============================================================

print("Loading MiDaS depth model...")

device = torch.device("cpu")

midas = torch.hub.load(
    "intel-isl/MiDaS",
    "MiDaS_small"
)

midas.to(device)
midas.eval()

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = midas_transforms.small_transform

print("MiDaS loaded.")

# ============================================================
# STATE
# ============================================================

previous_time = time.time()

frame_count = 0

# ============================================================
# FUNCTIONS
# ============================================================


def calculate_traversability(frame):
    """
    Estimate visually traversable regions.

    This is a baseline CV estimator.
    It is NOT a final semantic segmentation model.
    """

    h, w = frame.shape[:2]

    # Lower portion of image
    roi = frame[
        int(h * 0.50):h,
        0:w
    ]

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Basic ground-like candidate
    mask = (
        (saturation < 180) &
        (value > 45)
    )

    mask = (
        mask.astype(np.uint8) *
        255
    )

    # Morphological cleanup
    kernel = np.ones(
        (7, 7),
        np.uint8
    )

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


def calculate_depth(frame):
    """
    MiDaS monocular relative depth.
    Bright regions represent relatively closer areas.
    """

    img = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    input_batch = transform(img)

    with torch.no_grad():

        prediction = midas(
            input_batch.to(device)
        )

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth = prediction.cpu().numpy()

    # Normalize
    depth_min = depth.min()
    depth_max = depth.max()

    if depth_max - depth_min > 1e-6:

        depth = (
            (depth - depth_min) /
            (depth_max - depth_min)
        )

    else:

        depth = np.zeros_like(depth)

    return depth


def analyze_obstacles(frame):
    """
    YOLO obstacle detection.
    """

    results = yolo(
        frame,
        verbose=False,
        imgsz=640,
        conf=0.35
    )

    result = results[0]

    obstacle_info = []

    if result.boxes is None:
        return obstacle_info, frame

    annotated = result.plot()

    for box in result.boxes:

        cls_id = int(
            box.cls[0].item()
        )

        confidence = float(
            box.conf[0].item()
        )

        x1, y1, x2, y2 = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
        )

        center_x = (
            x1 + x2
        ) // 2

        width = frame.shape[1]

        if center_x < width / 3:

            zone = LEFT

        elif center_x < 2 * width / 3:

            zone = CENTER

        else:

            zone = RIGHT

        obstacle_info.append({
            "class": cls_id,
            "confidence": confidence,
            "box": (x1, y1, x2, y2),
            "zone": zone
        })

    return obstacle_info, annotated


def calculate_navigation_cost(
    traversability,
    depth,
    obstacles
):
    """
    Generate simple navigation costs
    for LEFT / CENTER / RIGHT.

    Lower cost = better direction.
    """

    h, w = depth.shape

    # Divide lower image into zones
    left_depth = depth[
        int(h * 0.55):,
        :int(w / 3)
    ]

    center_depth = depth[
        int(h * 0.55):,
        int(w / 3):int(2 * w / 3)
    ]

    right_depth = depth[
        int(h * 0.55):,
        int(2 * w / 3):
    ]

    # Traversability percentages
    tw = traversability.shape[1]

    left_trav = traversability[
        :,
        :int(tw / 3)
    ].mean() / 255.0

    center_trav = traversability[
        :,
        int(tw / 3):int(2 * tw / 3)
    ].mean() / 255.0

    right_trav = traversability[
        :,
        int(2 * tw / 3):
    ].mean() / 255.0

    # Relative depth:
    # higher value = relatively closer
    left_depth_risk = float(
        np.mean(left_depth)
    )

    center_depth_risk = float(
        np.mean(center_depth)
    )

    right_depth_risk = float(
        np.mean(right_depth)
    )

    # Base cost
    left_cost = (
        1.0 - left_trav
    ) * 50.0 + left_depth_risk * 50.0

    center_cost = (
        1.0 - center_trav
    ) * 50.0 + center_depth_risk * 50.0

    right_cost = (
        1.0 - right_trav
    ) * 50.0 + right_depth_risk * 50.0

    # YOLO obstacle penalty
    for obstacle in obstacles:

        zone = obstacle["zone"]
        confidence = obstacle["confidence"]

        penalty = 40.0 * confidence

        if zone == LEFT:

            left_cost += penalty

        elif zone == CENTER:

            center_cost += penalty

        elif zone == RIGHT:

            right_cost += penalty

    costs = {
        LEFT: left_cost,
        CENTER: center_cost,
        RIGHT: right_cost
    }

    return costs


def choose_direction(costs):
    """
    Select lowest-cost direction.
    """

    direction = min(
        costs,
        key=costs.get
    )

    return direction


def safety_decision(
    direction,
    costs,
    obstacles
):
    """
    High-level safety controller.

    MOTOR COMMANDS ARE DISABLED.
    """

    center_cost = costs[CENTER]

    obstacle_in_center = any(
        obj["zone"] == CENTER
        and obj["confidence"] > 0.50
        for obj in obstacles
    )

    # --------------------------------------------------------
    # EMERGENCY STOP
    # --------------------------------------------------------

    if center_cost > 85:

        return "STOP"

    # --------------------------------------------------------
    # CENTER OBSTACLE
    # --------------------------------------------------------

    if obstacle_in_center:

        if direction != CENTER:

            return "REPLAN"

        return "STOP"

    # --------------------------------------------------------
    # HIGH COST
    # --------------------------------------------------------

    if center_cost > 65:

        return "SLOW"

    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    return "GO"


def create_cost_map(
    traversability,
    depth
):
    """
    Visualization of combined navigation cost.
    """

    trav = cv2.resize(
        traversability,
        (
            depth.shape[1],
            depth.shape[0]
        )
    )

    trav_norm = (
        trav.astype(np.float32) /
        255.0
    )

    cost = (
        0.55 * (1.0 - trav_norm) +
        0.45 * depth
    )

    cost = np.clip(
        cost,
        0.0,
        1.0
    )

    cost_img = (
        cost * 255
    ).astype(np.uint8)

    return cost_img


# ============================================================
# MAIN LOOP
# ============================================================

print()
print("NAVIGATION STACK ACTIVE")
print("Motor control: DISABLED")
print("Press Q to quit.")
print()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame lost.")
        break

    # ========================================================
    # PERCEPTION
    # ========================================================

    obstacles, yolo_view = analyze_obstacles(
        frame
    )

    # ========================================================
    # TRAVERSABILITY
    # ========================================================

    traversability = calculate_traversability(
        frame
    )

    # ========================================================
    # DEPTH
    # ========================================================

    depth = calculate_depth(
        frame
    )

    # ========================================================
    # COST MAP
    # ========================================================

    cost_map = create_cost_map(
        traversability,
        depth
    )

    # ========================================================
    # NAVIGATION COST
    # ========================================================

    costs = calculate_navigation_cost(
        traversability,
        depth,
        obstacles
    )

    # ========================================================
    # PLANNER
    # ========================================================

    direction = choose_direction(
        costs
    )

    # ========================================================
    # SAFETY
    # ========================================================

    safety = safety_decision(
        direction,
        costs,
        obstacles
    )

    # ========================================================
    # FPS
    # ========================================================

    current_time = time.time()

    dt = (
        current_time -
        previous_time
    )

    fps = (
        1.0 / dt
        if dt > 0
        else 0
    )

    previous_time = current_time

    frame_count += 1

    # ========================================================
    # TRAVERSABILITY DISPLAY
    # ========================================================

    trav_display = cv2.cvtColor(
        traversability,
        cv2.COLOR_GRAY2BGR
    )

    # ========================================================
    # DEPTH DISPLAY
    # ========================================================

    depth_display = (
        depth * 255
    ).astype(np.uint8)

    depth_display = cv2.applyColorMap(
        depth_display,
        cv2.COLORMAP_INFERNO
    )

    # ========================================================
    # COST DISPLAY
    # ========================================================

    cost_display = cv2.applyColorMap(
        cost_map,
        cv2.COLORMAP_JET
    )

    # ========================================================
    # NAVIGATION PANEL
    # ========================================================

    panel = np.zeros(
        (300, 500, 3),
        dtype=np.uint8
    )

    cv2.putText(
        panel,
        "NAVIGEN NAVIGATION STACK V1",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"Direction: {direction}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"Safety: {safety}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"LEFT cost: {costs[LEFT]:.1f}",
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"CENTER cost: {costs[CENTER]:.1f}",
        (20, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"RIGHT cost: {costs[RIGHT]:.1f}",
        (20, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"Objects: {len(obstacles)}",
        (20, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        f"FPS: {fps:.1f}",
        (20, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ========================================================
    # COMBINE VISUALIZATION
    # ========================================================

    top_width = 640
    top_height = 360

    yolo_small = cv2.resize(
        yolo_view,
        (top_width, top_height)
    )

    depth_small = cv2.resize(
        depth_display,
        (top_width, top_height)
    )

    trav_small = cv2.resize(
        trav_display,
        (top_width, top_height)
    )

    cost_small = cv2.resize(
        cost_display,
        (top_width, top_height)
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    cv2.putText(
        yolo_small,
        "YOLO PERCEPTION",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        depth_small,
        "RELATIVE DEPTH",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        trav_small,
        "TRAVERSABILITY",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        cost_small,
        "NAVIGATION COST MAP",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ========================================================
    # SHOW WINDOWS
    # ========================================================

    cv2.imshow(
        "NAVIGEN - YOLO",
        yolo_small
    )

    cv2.imshow(
        "NAVIGEN - Depth",
        depth_small
    )

    cv2.imshow(
        "NAVIGEN - Traversability",
        trav_small
    )

    cv2.imshow(
        "NAVIGEN - Cost Map",
        cost_small
    )

    cv2.imshow(
        "NAVIGEN - Navigation Decision",
        panel
    )

    # ========================================================
    # EXIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print()
print("=" * 70)
print("NAVIGEN INTEGRATED STACK STOPPED")
print("=" * 70)
print(f"Frames processed: {frame_count}")
print("Motor control: NOT ACTIVATED")
print("=" * 70)
