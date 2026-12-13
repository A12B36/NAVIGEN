import cv2
import numpy as np
import torch
import time


# ============================================================
# NAVIGEN - LOCAL PATH PLANNER V1
# ============================================================

CAMERA_INDEX = 0
WIDTH = 1280
HEIGHT = 720

# Candidate path positions
PATH_POSITIONS = [-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75]

# Traversability threshold
TRAVERSABILITY_THRESHOLD = 0.35

# Planner parameters
PATH_WIDTH = 0.12
ROI_START = 0.45

print()
print("==============================================")
print(" NAVIGEN - LOCAL PATH PLANNER V1")
print("==============================================")
print()


# ============================================================
# LOAD MiDaS
# ============================================================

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
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

print("Camera started.")
print()
print("Move the camera slowly.")
print("The planner will select the lowest-cost path.")
print()
print("Press Q to quit.")
print()


# ============================================================
# TRAVERSABILITY
# ============================================================

def calculate_traversability(roi):

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Basic candidate traversability mask
    mask = (
        (v > 45) &
        (v < 245) &
        (s < 180)
    )

    mask = mask.astype(np.uint8) * 255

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


# ============================================================
# DEPTH ESTIMATION
# ============================================================

def estimate_depth(frame):

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    input_batch = transform(img).to(device)

    with torch.no_grad():

        prediction = midas(input_batch)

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

    if depth_max - depth_min < 1e-6:
        return np.zeros_like(depth)

    depth = (
        (depth - depth_min) /
        (depth_max - depth_min)
    )

    return depth


# ============================================================
# PATH COST
# ============================================================

def calculate_path_cost(
    traversability,
    depth,
    x_center
):

    h, w = traversability.shape

    # Path corridor width
    half_width = int(w * PATH_WIDTH)

    x1 = max(0, x_center - half_width)
    x2 = min(w, x_center + half_width)

    corridor = traversability[:, x1:x2]

    if corridor.size == 0:
        return 999.0, 0.0, 0.0

    # --------------------------------------------------------
    # Traversability score
    # --------------------------------------------------------

    traversable_ratio = np.mean(
        corridor > 0
    )

    # --------------------------------------------------------
    # Depth score
    #
    # Higher MiDaS value means closer/farther depending
    # on representation. We use relative contrast only.
    # --------------------------------------------------------

    depth_region = depth[:, x1:x2]

    depth_score = float(
        np.mean(depth_region)
    )

    # --------------------------------------------------------
    # Edge penalty
    #
    # Penalize paths near the extreme left/right.
    # --------------------------------------------------------

    normalized_position = (
        x_center - w / 2
    ) / (w / 2)

    lateral_penalty = abs(
        normalized_position
    ) * 0.25

    # --------------------------------------------------------
    # Traversability penalty
    # --------------------------------------------------------

    traversal_penalty = (
        1.0 - traversable_ratio
    )

    # --------------------------------------------------------
    # Final cost
    # --------------------------------------------------------

    cost = (
        traversal_penalty * 3.0
        + lateral_penalty
        + depth_score * 0.5
    )

    return (
        float(cost),
        float(traversable_ratio),
        float(depth_score)
    )


# ============================================================
# DRAW PATH
# ============================================================

def draw_candidate_path(
    image,
    x,
    cost,
    traversability,
    selected
):

    h, w = image.shape[:2]

    y_bottom = h - 10
    y_top = int(h * 0.48)

    color = (0, 255, 0) if selected else (255, 255, 255)

    thickness = 5 if selected else 2

    cv2.line(
        image,
        (x, y_bottom),
        (x, y_top),
        color,
        thickness
    )

    label = (
        f"C:{cost:.2f} T:{traversability * 100:.0f}%"
    )

    cv2.putText(
        image,
        label,
        (max(5, x - 70), y_top - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA
    )


# ============================================================
# MAIN LOOP
# ============================================================

frame_count = 0
start_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame failed.")
        break

    frame_count += 1

    # --------------------------------------------------------
    # Resize if required
    # --------------------------------------------------------

    frame = cv2.resize(
        frame,
        (WIDTH, HEIGHT)
    )

    # --------------------------------------------------------
    # Ground ROI
    # --------------------------------------------------------

    roi_y = int(HEIGHT * ROI_START)

    roi = frame[
        roi_y:HEIGHT,
        :
    ]

    # --------------------------------------------------------
    # Traversability
    # --------------------------------------------------------

    trav_mask = calculate_traversability(roi)

    # --------------------------------------------------------
    # Depth
    # --------------------------------------------------------

    depth = estimate_depth(frame)

    depth_roi = depth[
        roi_y:HEIGHT,
        :
    ]

    # --------------------------------------------------------
    # Candidate paths
    # --------------------------------------------------------

    h, w = trav_mask.shape

    path_results = []

    for position in PATH_POSITIONS:

        x = int(
            (position + 1.0) *
            0.5 *
            w
        )

        cost, trav, depth_score = calculate_path_cost(
            trav_mask,
            depth_roi,
            x
        )

        path_results.append(
            {
                "position": position,
                "x": x,
                "cost": cost,
                "trav": trav,
                "depth": depth_score
            }
        )

    # --------------------------------------------------------
    # Select best path
    # --------------------------------------------------------

    path_results.sort(
        key=lambda item: item["cost"]
    )

    best = path_results[0]

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if best["trav"] < TRAVERSABILITY_THRESHOLD:

        navigation_state = "STOP - NO SAFE PATH"

        selected_x = w // 2

    else:

        selected_x = best["x"]

        if best["position"] < -0.15:

            navigation_state = "STEER LEFT"

        elif best["position"] > 0.15:

            navigation_state = "STEER RIGHT"

        else:

            navigation_state = "GO CENTER"

    # --------------------------------------------------------
    # Visualize traversability
    # --------------------------------------------------------

    mask_display = cv2.cvtColor(
        trav_mask,
        cv2.COLOR_GRAY2BGR
    )

    mask_display = cv2.resize(
        mask_display,
        (w, HEIGHT - roi_y)
    )

    # --------------------------------------------------------
    # Draw candidates
    # --------------------------------------------------------

    for result in path_results:

        draw_candidate_path(
            frame,
            result["x"],
            result["cost"],
            result["trav"],
            result["x"] == selected_x
        )

    # --------------------------------------------------------
    # Draw target point
    # --------------------------------------------------------

    cv2.circle(
        frame,
        (selected_x, HEIGHT - 30),
        12,
        (0, 255, 0),
        -1
    )

    # --------------------------------------------------------
    # Overlay navigation state
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"NAVIGATION: {navigation_state}",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        f"BEST COST: {best['cost']:.2f}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        f"TRAVERSABILITY: {best['trav'] * 100:.1f}%",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    elapsed = time.time() - start_time

    fps = frame_count / elapsed if elapsed > 0 else 0

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (30, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # ROI line
    # --------------------------------------------------------

    cv2.line(
        frame,
        (0, roi_y),
        (WIDTH, roi_y),
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Show windows
    # --------------------------------------------------------

    cv2.imshow(
        "NAVIGEN - Local Planner",
        frame
    )

    cv2.imshow(
        "NAVIGEN - Traversability",
        mask_display
    )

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
print(" LOCAL PLANNER TEST STOPPED")
print("==============================================")
print()
print(f"Average FPS: {fps:.1f}")
print()
