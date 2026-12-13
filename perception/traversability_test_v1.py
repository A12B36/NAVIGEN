import cv2
import numpy as np
import time


# ============================================================
# NAVIGEN - TRAVERSABILITY DETECTION V1
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Lower portion of image is treated as ground/driveable region
ROI_START = int(FRAME_HEIGHT * 0.45)

# Minimum percentage of candidate traversable pixels
# needed for a direction to be considered usable.
TRAVERSABLE_THRESHOLD = 0.35


def calculate_traversability(roi):
    """
    Estimate candidate traversable terrain using HSV properties.

    This is a BASELINE CV method.
    It is NOT a learned terrain segmentation model.
    """

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # HSV channels
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Basic outdoor-ground assumptions:
    # - avoid extremely dark regions
    # - avoid extremely saturated regions
    #
    # This is intentionally simple for V1.
    mask = (
        (value > 45) &
        (value < 245) &
        (saturation < 180)
    )

    mask = mask.astype(np.uint8) * 255

    # Remove small noisy regions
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


def get_direction_scores(mask):
    """
    Divide the traversability mask into
    LEFT / CENTER / RIGHT regions.
    """

    height, width = mask.shape

    left = mask[:, :width // 3]
    center = mask[:, width // 3:2 * width // 3]
    right = mask[:, 2 * width // 3:]

    left_score = np.mean(left > 0)
    center_score = np.mean(center > 0)
    right_score = np.mean(right > 0)

    return left_score, center_score, right_score


def navigation_decision(left, center, right):
    """
    Select the safest candidate direction.
    """

    scores = {
        "LEFT": left,
        "CENTER": center,
        "RIGHT": right
    }

    best_direction = max(scores, key=scores.get)
    best_score = scores[best_direction]

    if best_score < TRAVERSABLE_THRESHOLD:
        return "STOP"

    return f"GO {best_direction}"


def main():

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    # Force MJPEG for 1280x720 performance
    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    previous_time = time.time()

    print()
    print("==============================================")
    print(" NAVIGEN - TRAVERSABILITY DETECTION V1")
    print("==============================================")
    print("Camera started")
    print("Press Q to quit")
    print()

    while True:

        ret, frame = cap.read()

        if not ret:
            print("ERROR: Failed to capture frame.")
            break

        # ----------------------------------------------------
        # Ground / navigation region
        # ----------------------------------------------------

        roi = frame[ROI_START:, :]

        # ----------------------------------------------------
        # Traversability estimation
        # ----------------------------------------------------

        mask = calculate_traversability(roi)

        # ----------------------------------------------------
        # Direction scores
        # ----------------------------------------------------

        left_score, center_score, right_score = \
            get_direction_scores(mask)

        # ----------------------------------------------------
        # Navigation decision
        # ----------------------------------------------------

        decision = navigation_decision(
            left_score,
            center_score,
            right_score
        )

        # ----------------------------------------------------
        # Convert mask into display overlay
        # ----------------------------------------------------

        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        # Resize mask to original ROI size
        mask_bgr = cv2.resize(
            mask_bgr,
            (frame.shape[1], frame.shape[0] - ROI_START)
        )

        # Create overlay
        display = frame.copy()

        # Draw candidate traversable regions
        display[ROI_START:] = cv2.addWeighted(
            display[ROI_START:],
            0.65,
            mask_bgr,
            0.35,
            0
        )

        # ----------------------------------------------------
        # Draw ROI boundary
        # ----------------------------------------------------

        cv2.line(
            display,
            (0, ROI_START),
            (frame.shape[1], ROI_START),
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Draw direction boundaries
        # ----------------------------------------------------

        width = frame.shape[1]

        cv2.line(
            display,
            (width // 3, ROI_START),
            (width // 3, frame.shape[0]),
            (255, 255, 255),
            2
        )

        cv2.line(
            display,
            (2 * width // 3, ROI_START),
            (2 * width // 3, frame.shape[0]),
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()
        dt = current_time - previous_time
        previous_time = current_time

        fps = 1.0 / dt if dt > 0 else 0

        # ----------------------------------------------------
        # Display scores
        # ----------------------------------------------------

        cv2.putText(
            display,
            f"LEFT: {left_score * 100:.1f}%",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"CENTER: {center_score * 100:.1f}%",
            (450, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"RIGHT: {right_score * 100:.1f}%",
            (900, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Navigation decision
        # ----------------------------------------------------

        cv2.putText(
            display,
            f"NAVIGATION: {decision}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            3
        )

        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (30, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Show
        # ----------------------------------------------------

        cv2.imshow(
            "NAVIGEN - Traversability V1",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print()
    print("Traversability test stopped.")
    print()


if __name__ == "__main__":
    main()
