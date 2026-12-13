import cv2
import numpy as np
import time
import math


# ============================================================
# NAVIGEN - LOCAL PLANNER V1
# Camera + Traversability -> Candidate Trajectories -> Best Path
#
# IMPORTANT:
# This is a SOFTWARE PLANNING DEMONSTRATOR.
# It does NOT control motors.
# ============================================================


CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Ground / navigation region
ROI_START = 0.45

# Minimum traversability required
MIN_TRAVERSABILITY = 0.25

# Candidate steering angles in degrees
STEERING_ANGLES = [-35, -25, -15, 0, 15, 25, 35]

# How far into the image each candidate trajectory looks
LOOKAHEAD = 0.92


# ------------------------------------------------------------
# Traversability estimation
# ------------------------------------------------------------

def calculate_traversability(roi):

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Basic candidate ground region
    mask = (
        (v > 40) &
        (v < 250) &
        (s < 190)
    ).astype(np.uint8) * 255

    # Remove small noise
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


# ------------------------------------------------------------
# Calculate traversability around a trajectory
# ------------------------------------------------------------

def trajectory_score(mask, steering_angle):

    height, width = mask.shape

    # Start near bottom-center
    start_x = width // 2
    start_y = height - 5

    # Steering angle determines target point
    angle_rad = math.radians(steering_angle)

    # Horizontal displacement
    max_shift = int(width * 0.38)

    target_x = int(
        start_x + math.sin(angle_rad) * max_shift
    )

    target_x = max(0, min(width - 1, target_x))

    target_y = int(height * (1.0 - LOOKAHEAD))

    # Draw a trajectory corridor
    trajectory_mask = np.zeros_like(mask)

    thickness = max(15, int(width * 0.035))

    cv2.line(
        trajectory_mask,
        (start_x, start_y),
        (target_x, target_y),
        255,
        thickness
    )

    # Slightly enlarge the corridor
    kernel = np.ones((15, 15), np.uint8)

    trajectory_mask = cv2.dilate(
        trajectory_mask,
        kernel,
        iterations=1
    )

    # Evaluate traversability
    valid_pixels = mask[trajectory_mask > 0]

    if len(valid_pixels) == 0:
        traversability = 0.0
    else:
        traversability = np.mean(valid_pixels > 0)

    # --------------------------------------------------------
    # Heading cost
    # Straight path is preferred unless blocked
    # --------------------------------------------------------

    heading_cost = abs(steering_angle) / 35.0

    # --------------------------------------------------------
    # Final trajectory cost
    #
    # Lower = better
    # --------------------------------------------------------

    terrain_cost = 1.0 - traversability

    cost = (
        0.70 * terrain_cost +
        0.20 * heading_cost +
        0.10 * (abs(steering_angle) / 35.0)
    )

    safe = traversability >= MIN_TRAVERSABILITY

    return traversability, cost, safe, trajectory_mask


# ------------------------------------------------------------
# Navigation decision
# ------------------------------------------------------------

def navigation_decision(best_angle, safe):

    if not safe:
        return "STOP / REPLAN"

    if best_angle < -8:
        return "TURN LEFT"

    elif best_angle > 8:
        return "TURN RIGHT"

    else:
        return "GO CENTER"


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print()
    print("==============================================")
    print(" NAVIGEN - LOCAL PLANNER V1")
    print("==============================================")
    print()
    print("Camera started.")
    print()
    print("Generating candidate trajectories...")
    print("Press Q to quit.")
    print()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():

        print("ERROR: Could not open camera.")
        return

    # Force MJPEG for the known working camera configuration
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

    previous_time = time.time()

    fps = 0.0

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame failed.")
            break

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        height, width = frame.shape[:2]

        # ----------------------------------------------------
        # Ground ROI
        # ----------------------------------------------------

        roi_start = int(height * ROI_START)

        roi = frame[roi_start:, :]

        # ----------------------------------------------------
        # Traversability
        # ----------------------------------------------------

        traversability_mask = calculate_traversability(roi)

        roi_height, roi_width = traversability_mask.shape

        # ----------------------------------------------------
        # Evaluate every candidate trajectory
        # ----------------------------------------------------

        candidates = []

        for angle in STEERING_ANGLES:

            traversability, cost, safe, path_mask = \
                trajectory_score(
                    traversability_mask,
                    angle
                )

            candidates.append({
                "angle": angle,
                "traversability": traversability,
                "cost": cost,
                "safe": safe,
                "mask": path_mask
            })

        # ----------------------------------------------------
        # Select safe trajectory with minimum cost
        # ----------------------------------------------------

        safe_candidates = [
            c for c in candidates
            if c["safe"]
        ]

        if len(safe_candidates) > 0:

            best = min(
                safe_candidates,
                key=lambda x: x["cost"]
            )

            best_angle = best["angle"]
            best_cost = best["cost"]
            best_traversability = best["traversability"]
            best_safe = True

        else:

            best = None
            best_angle = 0
            best_cost = 1.0
            best_traversability = 0.0
            best_safe = False

        decision = navigation_decision(
            best_angle,
            best_safe
        )

        # ----------------------------------------------------
        # Create display
        # ----------------------------------------------------

        display = frame.copy()

        # Draw ROI boundary
        cv2.line(
            display,
            (0, roi_start),
            (width, roi_start),
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Draw all candidate trajectories
        # ----------------------------------------------------

        for candidate in candidates:

            angle = candidate["angle"]

            start_x = width // 2
            start_y = height - 5

            angle_rad = math.radians(angle)

            max_shift = int(width * 0.38)

            target_x = int(
                start_x +
                math.sin(angle_rad) * max_shift
            )

            target_x = max(
                0,
                min(width - 1, target_x)
            )

            target_y = int(
                roi_start +
                roi_height * (1.0 - LOOKAHEAD)
            )

            if not candidate["safe"]:

                line_color = (0, 0, 255)

            elif best is not None and \
                    candidate["angle"] == best["angle"]:

                line_color = (0, 255, 0)

            else:

                line_color = (255, 180, 0)

            cv2.line(
                display,
                (start_x, height - 5),
                (target_x, target_y),
                line_color,
                5
            )

        # ----------------------------------------------------
        # Draw traversability mask in separate window
        # ----------------------------------------------------

        mask_display = cv2.cvtColor(
            traversability_mask,
            cv2.COLOR_GRAY2BGR
        )

        # ----------------------------------------------------
        # Text information
        # ----------------------------------------------------

        cv2.putText(
            display,
            f"BEST ANGLE: {best_angle:+d} deg",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"BEST COST: {best_cost:.2f}",
            (30, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"TRAVERSABILITY: {best_traversability * 100:.1f}%",
            (30, 119),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"NAVIGATION: {decision}",
            (30, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0) if best_safe else (0, 0, 255),
            3
        )

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()

        dt = current_time - previous_time

        if dt > 0:
            fps = 1.0 / dt

        previous_time = current_time

        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (30, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Candidate information
        # ----------------------------------------------------

        y = 245

        for candidate in candidates:

            angle = candidate["angle"]

            text = (
                f"{angle:+3d} deg | "
                f"T:{candidate['traversability'] * 100:5.1f}% | "
                f"C:{candidate['cost']:.2f}"
            )

            if not candidate["safe"]:
                text += " | BLOCKED"

            elif best is not None and \
                    angle == best["angle"]:
                text += " | BEST"

            cv2.putText(
                display,
                text,
                (30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            y += 28

        # ----------------------------------------------------
        # Show windows
        # ----------------------------------------------------

        cv2.imshow(
            "NAVIGEN - Local Planner",
            display
        )

        cv2.imshow(
            "NAVIGEN - Traversability",
            mask_display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

    cap.release()

    cv2.destroyAllWindows()

    print()
    print("==============================================")
    print(" LOCAL PLANNER TEST STOPPED")
    print("==============================================")
    print()
    print("Candidate trajectory generation completed.")
    print("Motor control was NOT activated.")
    print()


if __name__ == "__main__":
    main()
