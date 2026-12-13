import cv2
import numpy as np
import torch
import time


# ============================================================
# NAVIGEN - LOCAL COST MAP V2
# Depth + Traversability Fusion
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

PROCESS_WIDTH = 640
PROCESS_HEIGHT = 360

DEPTH_WEIGHT = 0.40
TRAVERSABILITY_WEIGHT = 0.60


# ============================================================
# HEADER
# ============================================================

print()
print("==============================================")
print(" NAVIGEN - LOCAL COST MAP V2")
print("==============================================")
print()
print("Loading MiDaS depth model...")


# ============================================================
# LOAD MiDaS
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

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

print("MiDaS model loaded successfully.")


# ============================================================
# DEPTH
# ============================================================

def estimate_depth(frame):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    input_batch = transform(rgb)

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

    # Normalize locally
    depth_min = np.percentile(
        depth,
        2
    )

    depth_max = np.percentile(
        depth,
        98
    )

    depth = np.clip(
        depth,
        depth_min,
        depth_max
    )

    depth = (
        (depth - depth_min) /
        (depth_max - depth_min + 1e-6)
    )

    return depth


# ============================================================
# TRAVERSABILITY
# ============================================================

def calculate_traversability(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Basic candidate ground/traversable mask

    mask = (
        (value > 45) &
        (value < 245) &
        (saturation < 180)
    )

    mask = (
        mask.astype(np.uint8) *
        255
    )

    # Morphological cleaning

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

    # Only lower 55% is relevant
    # for local ground navigation.

    ground_mask = np.zeros_like(mask)

    start_y = int(
        mask.shape[0] * 0.45
    )

    ground_mask[start_y:, :] = (
        mask[start_y:, :]
    )

    return ground_mask


# ============================================================
# DIRECTION SCORES
# ============================================================

def get_direction_scores(mask):

    h, w = mask.shape

    start_y = int(
        h * 0.50
    )

    region = mask[start_y:, :]

    third = w // 3

    left = region[:, :third]
    center = region[:, third:2 * third]
    right = region[:, 2 * third:]

    left_score = (
        np.count_nonzero(left) /
        left.size
    )

    center_score = (
        np.count_nonzero(center) /
        center.size
    )

    right_score = (
        np.count_nonzero(right) /
        right.size
    )

    return (
        left_score,
        center_score,
        right_score
    )


# ============================================================
# NAVIGATION DECISION
# ============================================================

def navigation_decision(
    left,
    center,
    right
):

    minimum = 0.20

    if (
        left < minimum and
        center < minimum and
        right < minimum
    ):
        return "STOP"

    scores = {
        "LEFT": left,
        "CENTER": center,
        "RIGHT": right
    }

    best = max(
        scores,
        key=scores.get
    )

    return "GO " + best


# ============================================================
# CREATE COST MAP
# ============================================================

def create_cost_map(
    depth,
    traversability
):

    h, w = depth.shape

    # --------------------------------------------------------
    # Use lower camera region
    # --------------------------------------------------------

    start_y = int(
        h * 0.42
    )

    depth_roi = depth[
        start_y:, :
    ]

    trav_roi = traversability[
        start_y:, :
    ]

    # --------------------------------------------------------
    # Traversability cost
    #
    # traversable = LOW cost
    # non-traversable = HIGH cost
    # --------------------------------------------------------

    trav_binary = (
        trav_roi > 0
    ).astype(np.float32)

    trav_cost = (
        1.0 -
        trav_binary
    )

    # --------------------------------------------------------
    # Depth cost
    #
    # MiDaS is monocular and arbitrary-scale.
    #
    # We use relative depth only.
    # --------------------------------------------------------

    depth_cost = depth_roi.copy()

    # Normalize again inside ROI

    dmin = np.percentile(
        depth_cost,
        5
    )

    dmax = np.percentile(
        depth_cost,
        95
    )

    depth_cost = np.clip(
        depth_cost,
        dmin,
        dmax
    )

    depth_cost = (
        depth_cost - dmin
    ) / (
        dmax - dmin + 1e-6
    )

    # --------------------------------------------------------
    # Combined cost
    # --------------------------------------------------------

    combined = (
        TRAVERSABILITY_WEIGHT *
        trav_cost
        +
        DEPTH_WEIGHT *
        depth_cost
    )

    # --------------------------------------------------------
    # Perspective warp
    #
    # Camera image:
    #
    #       FAR
    #        ↓
    #      GROUND
    #        ↓
    #       NEAR
    #
    # Convert to approximate BEV.
    # --------------------------------------------------------

    roi_h, roi_w = combined.shape

    src = np.float32([
        [0, 0],
        [roi_w - 1, 0],
        [roi_w - 1, roi_h - 1],
        [0, roi_h - 1]
    ])

    dst = np.float32([
        [150, 0],
        [450, 0],
        [600, 600],
        [0, 600]
    ])

    matrix = cv2.getPerspectiveTransform(
        src,
        dst
    )

    bev = cv2.warpPerspective(
        combined.astype(np.float32),
        matrix,
        (600, 600)
    )

    # --------------------------------------------------------
    # Fill areas outside valid projection
    # with HIGH cost.
    # --------------------------------------------------------

    valid = cv2.warpPerspective(
        np.ones_like(
            combined,
            dtype=np.uint8
        ),
        matrix,
        (600, 600)
    )

    bev[valid == 0] = 1.0

    # --------------------------------------------------------
    # Smooth cost map
    # --------------------------------------------------------

    bev = cv2.GaussianBlur(
        bev,
        (11, 11),
        0
    )

    return bev


# ============================================================
# DRAW COST MAP
# ============================================================

def draw_cost_map(
    cost_map,
    decision
):

    # Convert 0...1 → 0...255

    cost_uint8 = (
        np.clip(
            cost_map,
            0,
            1
        )
        * 255
    ).astype(np.uint8)

    # Use a proper cost visualization

    display = cv2.applyColorMap(
        cost_uint8,
        cv2.COLORMAP_TURBO
    )

    h, w = display.shape[:2]

    # --------------------------------------------------------
    # Rover position
    # --------------------------------------------------------

    rover_x = w // 2
    rover_y = h - 30

    cv2.circle(
        display,
        (
            rover_x,
            rover_y
        ),
        12,
        (255, 255, 255),
        -1
    )

    # --------------------------------------------------------
    # Navigation corridor
    # --------------------------------------------------------

    corridor_width = 80

    cv2.rectangle(
        display,
        (
            rover_x - corridor_width,
            h - 200
        ),
        (
            rover_x + corridor_width,
            h - 20
        ),
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Direction zones
    # --------------------------------------------------------

    cv2.line(
        display,
        (w // 3, 0),
        (w // 3, h),
        (255, 255, 255),
        1
    )

    cv2.line(
        display,
        (2 * w // 3, 0),
        (2 * w // 3, h),
        (255, 255, 255),
        1
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    cv2.putText(
        display,
        "LEFT",
        (40, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        "CENTER",
        (240, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        "RIGHT",
        (450, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        "LOCAL COST MAP V2",
        (20, 575),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        decision,
        (20, 535),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    return display


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_V4L2
)

if not cap.isOpened():

    print("ERROR: Camera could not be opened.")
    exit()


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


print("Camera started.")
print()
print("Move the camera slowly.")
print("Try different parts of the room.")
print()
print("Press Q to quit.")
print()


# ============================================================
# MAIN LOOP
# ============================================================

frame_count = 0

start_time = time.time()

fps = 0.0


while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame capture failed.")
        break

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    frame_small = cv2.resize(
        frame,
        (
            PROCESS_WIDTH,
            PROCESS_HEIGHT
        )
    )

    # --------------------------------------------------------
    # Depth
    # --------------------------------------------------------

    depth = estimate_depth(
        frame_small
    )

    # --------------------------------------------------------
    # Traversability
    # --------------------------------------------------------

    traversability = (
        calculate_traversability(
            frame_small
        )
    )

    # --------------------------------------------------------
    # Direction
    # --------------------------------------------------------

    left_score, center_score, right_score = (
        get_direction_scores(
            traversability
        )
    )

    decision = navigation_decision(
        left_score,
        center_score,
        right_score
    )

    # --------------------------------------------------------
    # Cost map
    # --------------------------------------------------------

    cost_map = create_cost_map(
        depth,
        traversability
    )

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    frame_count += 1

    elapsed = (
        time.time() -
        start_time
    )

    if elapsed > 0:
        fps = frame_count / elapsed

    # ========================================================
    # CAMERA VIEW
    # ========================================================

    camera_view = frame_small.copy()

    cv2.putText(
        camera_view,
        f"LEFT: {left_score * 100:.1f}%",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"CENTER: {center_score * 100:.1f}%",
        (215, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"RIGHT: {right_score * 100:.1f}%",
        (460, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"NAVIGATION: {decision}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"FPS: {fps:.1f}",
        (15, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # ========================================================
    # DEPTH VIEW
    # ========================================================

    depth_display = (
        np.clip(
            depth * 255,
            0,
            255
        )
        .astype(np.uint8)
    )

    depth_display = cv2.applyColorMap(
        depth_display,
        cv2.COLORMAP_INFERNO
    )

    cv2.putText(
        depth_display,
        "RELATIVE DEPTH",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ========================================================
    # TRAVERSABILITY VIEW
    # ========================================================

    trav_display = cv2.cvtColor(
        traversability,
        cv2.COLOR_GRAY2BGR
    )

    cv2.putText(
        trav_display,
        "TRAVERSABILITY MASK",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "NAVIGEN - Camera",
        camera_view
    )

    cv2.imshow(
        "NAVIGEN - Relative Depth",
        depth_display
    )

    cv2.imshow(
        "NAVIGEN - Traversability",
        trav_display
    )

    cost_display = draw_cost_map(
        cost_map,
        decision
    )

    cv2.imshow(
        "NAVIGEN - Local Cost Map",
        cost_display
    )

    # --------------------------------------------------------
    # Quit
    # --------------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()


print()
print("==============================================")
print(" LOCAL COST MAP V2 STOPPED")
print("==============================================")
print()
print("Processed frames:", frame_count)
print(f"Average FPS: {fps:.1f}")
print()
print("Cost map generation completed.")
