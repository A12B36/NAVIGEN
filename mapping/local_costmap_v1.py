import cv2
import numpy as np
import torch
import time


# ============================================================
# NAVIGEN - LOCAL COST MAP V1
# Depth + Traversability
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Processing resolution
PROCESS_WIDTH = 640
PROCESS_HEIGHT = 360

# ------------------------------------------------------------
# Camera approximation
# ------------------------------------------------------------

FX = 450.0
FY = 450.0
CX = PROCESS_WIDTH / 2.0
CY = PROCESS_HEIGHT / 2.0


# ============================================================
# LOAD MiDaS
# ============================================================

print()
print("==============================================")
print(" NAVIGEN - LOCAL COST MAP V1")
print("==============================================")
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

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = midas_transforms.small_transform

print("MiDaS model loaded successfully.")


# ============================================================
# DEPTH ESTIMATION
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

    depth = cv2.normalize(
        depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    return depth


# ============================================================
# TRAVERSABILITY
# ============================================================

def calculate_traversability(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    h, s, v = cv2.split(hsv)

    # Basic candidate traversability:
    #
    # Avoid extremely dark pixels
    # Avoid extremely saturated pixels
    #
    # This is deliberately simple V1 logic.

    mask = (
        (v > 45) &
        (v < 245) &
        (s < 180)
    )

    mask = (
        mask.astype(np.uint8) *
        255
    )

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

    # Only lower portion of image is
    # considered relevant for ground.

    roi_mask = np.zeros_like(mask)

    start_y = int(
        mask.shape[0] * 0.45
    )

    roi_mask[start_y:, :] = (
        mask[start_y:, :]
    )

    return roi_mask


# ============================================================
# DIRECTION SCORES
# ============================================================

def direction_scores(mask):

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
# COST MAP CREATION
# ============================================================

def create_cost_map(
    depth,
    traversability
):

    h, w = depth.shape

    # --------------------------------------------------------
    # Only use lower camera region
    # --------------------------------------------------------

    ground_start = int(
        h * 0.45
    )

    depth_roi = depth[
        ground_start:,
        :
    ]

    trav_roi = traversability[
        ground_start:,
        :
    ]

    roi_h, roi_w = depth_roi.shape

    # --------------------------------------------------------
    # Resize to bird's-eye-like representation
    # --------------------------------------------------------

    map_width = 600
    map_height = 600

    cost_map = np.zeros(
        (map_height, map_width),
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # Perspective approximation
    #
    # Bottom of image = near
    # Top of ROI = farther
    # --------------------------------------------------------

    for y in range(roi_h):

        # Normalize vertical position

        normalized_y = (
            y /
            max(roi_h - 1, 1)
        )

        # Map image rows into
        # distance-like rows.
        #
        # Nonlinear mapping gives more
        # resolution near the rover.

        map_y = int(
            map_height -
            1 -
            (
                normalized_y ** 0.65
                *
                (map_height - 1)
            )
        )

        if map_y < 0:
            map_y = 0

        if map_y >= map_height:
            map_y = map_height - 1

        for x in range(roi_w):

            map_x = int(
                x /
                roi_w *
                map_width
            )

            if map_x >= map_width:
                map_x = map_width - 1

            trav_value = (
                trav_roi[y, x]
            )

            depth_value = (
                depth_roi[y, x]
            )

            # ------------------------------------------------
            # Traversability contribution
            # ------------------------------------------------

            if trav_value > 0:

                traversability_cost = 30

            else:

                traversability_cost = 220


            # ------------------------------------------------
            # Relative depth contribution
            #
            # MiDaS output has arbitrary scale.
            # We therefore use normalized depth.
            # ------------------------------------------------

            # Bright depth values generally represent
            # stronger relative depth response, but exact
            # near/far interpretation is model-dependent.
            #
            # We use local contrast instead of pretending
            # this is metric distance.

            depth_cost = int(
                255 -
                depth_value
            )


            # ------------------------------------------------
            # Combined cost
            # ------------------------------------------------

            cost = int(
                0.65 *
                traversability_cost
                +
                0.35 *
                depth_cost
            )

            cost = max(
                0,
                min(
                    255,
                    cost
                )
            )

            # Keep the lowest cost if multiple
            # image pixels map into same cell.

            previous = (
                cost_map[map_y, map_x]
            )

            if previous == 0:

                cost_map[
                    map_y,
                    map_x
                ] = cost

            else:

                cost_map[
                    map_y,
                    map_x
                ] = min(
                    previous,
                    cost
                )

    # --------------------------------------------------------
    # Fill empty cells
    # --------------------------------------------------------

    cost_map = cv2.GaussianBlur(
        cost_map,
        (9, 9),
        0
    )

    return cost_map


# ============================================================
# NAVIGATION DECISION
# ============================================================

def navigation_decision(
    left,
    center,
    right
):

    threshold = 0.25

    if (
        left < threshold and
        center < threshold and
        right < threshold
    ):

        return "STOP"

    scores = {
        "LEFT": left,
        "CENTER": center,
        "RIGHT": right
    }

    best_direction = max(
        scores,
        key=scores.get
    )

    return "GO " + best_direction


# ============================================================
# DRAW COST MAP
# ============================================================

def draw_cost_map(
    cost_map,
    decision
):

    display = cv2.cvtColor(
        cost_map,
        cv2.COLOR_GRAY2BGR
    )

    h, w = display.shape[:2]

    # --------------------------------------------------------
    # Cost thresholds
    # --------------------------------------------------------

    low = cost_map < 80
    medium = (
        (cost_map >= 80) &
        (cost_map < 170)
    )
    high = cost_map >= 170

    # Use grayscale visualization with
    # explicit labels rather than relying
    # on artificial metric meaning.

    display[low] = (
        255,
        255,
        255
    )

    display[medium] = (
        150,
        150,
        150
    )

    display[high] = (
        30,
        30,
        30
    )

    # --------------------------------------------------------
    # Navigation corridor
    # --------------------------------------------------------

    center_x = w // 2

    corridor_width = 90

    cv2.rectangle(
        display,
        (
            center_x -
            corridor_width,
            h - 180
        ),
        (
            center_x +
            corridor_width,
            h - 20
        ),
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Rover
    # --------------------------------------------------------

    rover_y = h - 25

    cv2.circle(
        display,
        (
            center_x,
            rover_y
        ),
        10,
        (255, 255, 255),
        -1
    )

    cv2.line(
        display,
        (
            center_x,
            rover_y
        ),
        (
            center_x,
            rover_y - 50
        ),
        (255, 255, 255),
        3
    )

    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    cv2.putText(
        display,
        "LOCAL COST MAP",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        decision,
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        "LOW COST = MORE TRAVERSABLE",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        display,
        "HIGH COST = LESS TRAVERSABLE",
        (20, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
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

    print("ERROR: Could not open camera.")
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
print("Point toward different parts of the room.")
print()
print("Press Q to quit.")
print()


# ============================================================
# MAIN LOOP
# ============================================================

frame_count = 0
start_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break


    # --------------------------------------------------------
    # Resize for processing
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
    # Direction scores
    # --------------------------------------------------------

    left_score, center_score, right_score = (
        direction_scores(
            traversability
        )
    )


    # --------------------------------------------------------
    # Navigation decision
    # --------------------------------------------------------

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

    fps = (
        frame_count /
        elapsed
        if elapsed > 0
        else 0
    )


    # ========================================================
    # CAMERA VIEW
    # ========================================================

    camera_view = frame_small.copy()

    cv2.putText(
        camera_view,
        f"LEFT: {left_score * 100:.1f}%",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"CENTER: {center_score * 100:.1f}%",
        (220, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"RIGHT: {right_score * 100:.1f}%",
        (470, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"NAVIGATION: {decision}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        camera_view,
        f"FPS: {fps:.1f}",
        (15, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # DEPTH VIEW
    # ========================================================

    depth_view = cv2.applyColorMap(
        depth,
        cv2.COLORMAP_INFERNO
    )

    cv2.putText(
        depth_view,
        "RELATIVE DEPTH",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "NAVIGEN - Camera",
        camera_view
    )

    cv2.imshow(
        "NAVIGEN - Relative Depth",
        depth_view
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
print(" LOCAL COST MAP TEST STOPPED")
print("==============================================")
print()
print(f"Processed frames: {frame_count}")
print(f"Average FPS: {fps:.1f}")
print()
print("LOCAL COST MAP V1 COMPLETE")
print()
