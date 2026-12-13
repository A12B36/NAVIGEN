import cv2
import numpy as np
import torch
import time


# ============================================================
# NAVIGEN - DEPTH + TRAVERSABILITY FUSION V1
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

ROI_START = 0.45

# Minimum traversability required
TRAVERSABILITY_THRESHOLD = 0.30

# Weight given to visual traversability
TRAVERSABILITY_WEIGHT = 0.65

# Weight given to depth safety
DEPTH_WEIGHT = 0.35


# ============================================================
# LOAD DEPTH MODEL
# ============================================================

def load_depth_model():

    print("\nLoading MiDaS depth model...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = torch.hub.load(
        "intel-isl/MiDaS",
        "MiDaS_small"
    )

    model.to(device)
    model.eval()

    midas_transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms"
    )

    transform = midas_transforms.small_transform

    print("MiDaS model loaded successfully.")

    return model, transform, device


# ============================================================
# TRAVERSABILITY
# ============================================================

def calculate_traversability(roi):

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    h, s, v = cv2.split(hsv)

    # Basic visual candidate for traversable surface
    mask = (
        (v > 45) &
        (v < 245) &
        (s < 180)
    )

    mask = mask.astype(np.uint8) * 255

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


# ============================================================
# DEPTH
# ============================================================

def estimate_depth(
    frame,
    model,
    transform,
    device
):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    input_batch = transform(rgb)

    input_batch = input_batch.to(device)

    with torch.no_grad():

        prediction = model(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth = prediction.cpu().numpy()

    return depth


# ============================================================
# NORMALIZE DEPTH
# ============================================================

def normalize_depth(depth):

    depth_normalized = cv2.normalize(
        depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return depth_normalized.astype(np.uint8)


# ============================================================
# REGION ANALYSIS
# ============================================================

def analyze_regions(
    traversability_mask,
    depth
):

    height, width = traversability_mask.shape

    third = width // 3

    # --------------------------------------------------------
    # Work only in lower part of image
    # --------------------------------------------------------

    start_y = int(
        height * ROI_START
    )

    trav_roi = traversability_mask[
        start_y:,
        :
    ]

    depth_roi = depth[
        start_y:,
        :
    ]

    # --------------------------------------------------------
    # Determine relatively near objects
    #
    # MiDaS output is relative.
    # Higher value in our current model output
    # corresponds to relatively closer regions.
    # --------------------------------------------------------

    near_threshold = np.percentile(
        depth_roi,
        75
    )

    regions = []

    for i in range(3):

        x1 = i * third

        if i == 2:
            x2 = width
        else:
            x2 = (i + 1) * third

        region_trav = trav_roi[
            :,
            x1:x2
        ]

        region_depth = depth_roi[
            :,
            x1:x2
        ]

        # Traversability percentage
        traversable_pixels = np.sum(
            region_trav > 0
        )

        total_pixels = region_trav.size

        trav_score = (
            traversable_pixels /
            total_pixels
        )

        # Percentage of region classified as near
        near_pixels = np.sum(
            region_depth >= near_threshold
        )

        total_depth_pixels = region_depth.size

        near_fraction = (
            near_pixels /
            total_depth_pixels
        )

        # Convert near fraction to safety score
        depth_safety = 1.0 - near_fraction

        # Fusion
        fusion_score = (
            TRAVERSABILITY_WEIGHT * trav_score
            +
            DEPTH_WEIGHT * depth_safety
        )

        regions.append({
            "traversability": trav_score,
            "near_fraction": near_fraction,
            "depth_safety": depth_safety,
            "fusion": fusion_score
        })

    return regions, near_threshold


# ============================================================
# NAVIGATION DECISION
# ============================================================

def navigation_decision(regions):

    left = regions[0]
    center = regions[1]
    right = regions[2]

    # --------------------------------------------------------
    # Center safety check
    # --------------------------------------------------------

    center_blocked = (
        center["traversability"]
        < TRAVERSABILITY_THRESHOLD
        and
        center["near_fraction"] > 0.35
    )

    # --------------------------------------------------------
    # If center is safe, prefer center
    # --------------------------------------------------------

    if not center_blocked:

        if center["fusion"] >= left["fusion"] * 0.90 \
                and center["fusion"] >= right["fusion"] * 0.90:

            return "GO CENTER"

    # --------------------------------------------------------
    # Otherwise select safest alternative
    # --------------------------------------------------------

    scores = [
        left["fusion"],
        center["fusion"],
        right["fusion"]
    ]

    best_index = int(
        np.argmax(scores)
    )

    best_score = scores[best_index]

    # --------------------------------------------------------
    # Very poor overall situation
    # --------------------------------------------------------

    if best_score < 0.30:

        return "STOP"

    if best_index == 0:

        return "GO LEFT"

    elif best_index == 1:

        return "GO CENTER"

    else:

        return "GO RIGHT"


# ============================================================
# DRAW TEXT
# ============================================================

def draw_region_info(
    frame,
    regions,
    decision,
    fps
):

    output = frame.copy()

    height, width = output.shape[:2]

    start_y = int(
        height * ROI_START
    )

    third = width // 3

    # Region lines
    cv2.line(
        output,
        (third, start_y),
        (third, height),
        (255, 255, 255),
        2
    )

    cv2.line(
        output,
        (2 * third, start_y),
        (2 * third, height),
        (255, 255, 255),
        2
    )

    cv2.line(
        output,
        (0, start_y),
        (width, start_y),
        (255, 255, 255),
        2
    )

    names = [
        "LEFT",
        "CENTER",
        "RIGHT"
    ]

    x_positions = [
        25,
        third + 20,
        2 * third + 20
    ]

    for i in range(3):

        r = regions[i]

        text1 = (
            f"{names[i]} "
            f"TRAV:{r['traversability'] * 100:.1f}%"
        )

        text2 = (
            f"NEAR:{r['near_fraction'] * 100:.1f}%"
        )

        text3 = (
            f"FUSION:{r['fusion']:.2f}"
        )

        cv2.putText(
            output,
            text1,
            (x_positions[i], 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            text2,
            (x_positions[i], 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            text3,
            (x_positions[i], 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    cv2.putText(
        output,
        f"NAVIGATION: {decision}",
        (25, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (25, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print(" NAVIGEN - DEPTH + TRAVERSABILITY FUSION V1")
    print("==============================================")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model, transform, device = load_depth_model()

    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_V4L2
    )

    if not cap.isOpened():

        print("ERROR: Could not open camera.")
        return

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
        TARGET_FPS
    )

    print("Camera started")
    print("Press Q to quit\n")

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

            print(
                "ERROR: Failed to read camera frame."
            )

            break

        # ----------------------------------------------------
        # Traversability
        # ----------------------------------------------------

        height, width = frame.shape[:2]

        start_y = int(
            height * ROI_START
        )

        trav_roi = frame[
            start_y:,
            :
        ]

        traversability_mask = (
            calculate_traversability(
                trav_roi
            )
        )

        # ----------------------------------------------------
        # Depth
        # ----------------------------------------------------

        depth = estimate_depth(
            frame,
            model,
            transform,
            device
        )

        # ----------------------------------------------------
        # Analyze regions
        # ----------------------------------------------------

        regions, near_threshold = (
            analyze_regions(
                traversability_mask,
                depth
            )
        )

        # ----------------------------------------------------
        # Navigation
        # ----------------------------------------------------

        decision = navigation_decision(
            regions
        )

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()

        elapsed = (
            current_time -
            previous_time
        )

        if elapsed > 0:

            fps = 1.0 / elapsed

        previous_time = current_time

        # ----------------------------------------------------
        # Depth visualization
        # ----------------------------------------------------

        depth_display = normalize_depth(
            depth
        )

        depth_color = cv2.applyColorMap(
            depth_display,
            cv2.COLORMAP_MAGMA
        )

        # ----------------------------------------------------
        # Traversability visualization
        # ----------------------------------------------------

        trav_display = np.zeros_like(
            frame
        )

        trav_display[
            start_y:,
            :
        ] = cv2.cvtColor(
            traversability_mask,
            cv2.COLOR_GRAY2BGR
        )

        # ----------------------------------------------------
        # Camera navigation overlay
        # ----------------------------------------------------

        camera_view = draw_region_info(
            frame,
            regions,
            decision,
            fps
        )

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        display_width = 640
        display_height = 360

        camera_small = cv2.resize(
            camera_view,
            (
                display_width,
                display_height
            )
        )

        depth_small = cv2.resize(
            depth_color,
            (
                display_width,
                display_height
            )
        )

        # ----------------------------------------------------
        # Combine
        # ----------------------------------------------------

        combined = np.hstack(
            (
                camera_small,
                depth_small
            )
        )

        cv2.imshow(
            "NAVIGEN - Navigation Fusion V1",
            combined
        )

        # ----------------------------------------------------
        # Quit
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()

    cv2.destroyAllWindows()

    print(
        "\nNavigation fusion test stopped."
    )


if __name__ == "__main__":

    main()
