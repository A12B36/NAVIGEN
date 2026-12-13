import cv2
import numpy as np
import torch
import time


# ============================================================
# NAVIGEN - MONOCULAR DEPTH ESTIMATION V1
# ============================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30


def load_depth_model():
    print("\nLoading MiDaS depth model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    # Load lightweight MiDaS model
    model = torch.hub.load(
        "intel-isl/MiDaS",
        "MiDaS_small"
    )

    model.to(device)
    model.eval()

    # MiDaS preprocessing
    midas_transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms"
    )

    transform = midas_transforms.small_transform

    print("MiDaS model loaded successfully.")

    return model, transform, device


def normalize_depth(depth):
    """
    Convert raw MiDaS output into a displayable 0-255 image.
    """

    depth = cv2.normalize(
        depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    depth = depth.astype(np.uint8)

    return depth


def create_depth_visualization(depth):
    """
    Create a colored visualization of the relative depth map.
    """

    depth_normalized = normalize_depth(depth)

    depth_color = cv2.applyColorMap(
        depth_normalized,
        cv2.COLORMAP_MAGMA
    )

    return depth_color


def get_region_depth(depth):
    """
    Divide the lower part of the image into
    LEFT / CENTER / RIGHT regions.

    We use median depth values to obtain a
    stable regional measurement.
    """

    height, width = depth.shape

    # Focus more on the region in front of the rover.
    start_y = int(height * 0.45)

    roi = depth[start_y:, :]

    third = width // 3

    left = roi[:, :third]
    center = roi[:, third:2 * third]
    right = roi[:, 2 * third:]

    left_value = float(np.median(left))
    center_value = float(np.median(center))
    right_value = float(np.median(right))

    return left_value, center_value, right_value


def create_overlay(frame, depth_color,
                   left_depth,
                   center_depth,
                   right_depth,
                   fps):

    output = frame.copy()

    height, width = output.shape[:2]

    roi_y = int(height * 0.45)

    # Draw region boundaries
    cv2.line(
        output,
        (width // 3, roi_y),
        (width // 3, height),
        (255, 255, 255),
        2
    )

    cv2.line(
        output,
        (2 * width // 3, roi_y),
        (2 * width // 3, height),
        (255, 255, 255),
        2
    )

    cv2.line(
        output,
        (0, roi_y),
        (width, roi_y),
        (255, 255, 255),
        2
    )

    # Text
    cv2.putText(
        output,
        f"LEFT DEPTH: {left_depth:.1f}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"CENTER DEPTH: {center_depth:.1f}",
        (420, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"RIGHT DEPTH: {right_depth:.1f}",
        (850, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return output


def main():

    print("\n==============================================")
    print(" NAVIGEN - MONOCULAR DEPTH ESTIMATION V1")
    print("==============================================")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model, transform, device = load_depth_model()

    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    print("Camera started")
    print("Press Q to quit\n")

    # --------------------------------------------------------
    # FPS calculation
    # --------------------------------------------------------

    previous_time = time.time()
    fps = 0.0

    while True:

        ret, frame = cap.read()

        if not ret:
            print("ERROR: Failed to read camera frame.")
            break

        # ----------------------------------------------------
        # MiDaS preprocessing
        # ----------------------------------------------------

        img_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        input_batch = transform(img_rgb)

        input_batch = input_batch.to(device)

        # ----------------------------------------------------
        # Depth inference
        # ----------------------------------------------------

        with torch.no_grad():

            prediction = model(input_batch)

            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth = prediction.cpu().numpy()

        # ----------------------------------------------------
        # Depth visualization
        # ----------------------------------------------------

        depth_color = create_depth_visualization(depth)

        # ----------------------------------------------------
        # Regional depth
        # ----------------------------------------------------

        left_depth, center_depth, right_depth = get_region_depth(depth)

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()

        elapsed = current_time - previous_time

        if elapsed > 0:
            fps = 1.0 / elapsed

        previous_time = current_time

        # ----------------------------------------------------
        # Overlay
        # ----------------------------------------------------

        camera_view = create_overlay(
            frame,
            depth_color,
            left_depth,
            center_depth,
            right_depth,
            fps
        )

        # ----------------------------------------------------
        # Resize depth for side-by-side display
        # ----------------------------------------------------

        display_width = 640
        display_height = 360

        camera_small = cv2.resize(
            camera_view,
            (display_width, display_height)
        )

        depth_small = cv2.resize(
            depth_color,
            (display_width, display_height)
        )

        combined = np.hstack(
            (camera_small, depth_small)
        )

        cv2.imshow(
            "NAVIGEN - Depth Estimation V1",
            combined
        )

        # ----------------------------------------------------
        # Quit
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\nDepth estimation test stopped.")


if __name__ == "__main__":
    main()
