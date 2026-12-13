import cv2
import numpy as np
import os
import time


# ============================================================
# NAVIGEN - CAMERA CALIBRATION
# Checkerboard: 9 x 6 INTERNAL corners
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ------------------------------------------------------------
# Checkerboard configuration
# ------------------------------------------------------------

CHECKERBOARD = (9, 6)

# Physical square size is not important for intrinsic
# calibration. We use 1.0 arbitrary unit.
SQUARE_SIZE = 1.0

# Number of calibration views we want
TARGET_IMAGES = 20


# ============================================================
# CREATE 3D OBJECT POINTS
# ============================================================

object_points_single = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

object_points_single[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

object_points_single *= SQUARE_SIZE


# ============================================================
# STORAGE
# ============================================================

object_points = []
image_points = []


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


print()
print("==============================================")
print(" NAVIGEN - CAMERA CALIBRATION")
print("==============================================")
print()
print("Checkerboard: 9 x 6 internal corners")
print()
print("CONTROLS:")
print("  SPACE = capture calibration image")
print("  Q     = quit")
print()
print("Target calibration images:", TARGET_IMAGES)
print()
print("Make sure the COMPLETE checkerboard")
print("is visible before pressing SPACE.")
print()


# ============================================================
# CALIBRATION LOOP
# ============================================================

last_capture_time = 0

while True:

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Failed to read camera.")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------------
    # Detect checkerboard
    # --------------------------------------------------------

    found, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
        + cv2.CALIB_CB_FAST_CHECK
    )

    display = frame.copy()

    if found:

        # ----------------------------------------------------
        # Refine corner positions
        # ----------------------------------------------------

        criteria = (
            cv2.TERM_CRITERIA_EPS
            + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        refined_corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        cv2.drawChessboardCorners(
            display,
            CHECKERBOARD,
            refined_corners,
            found
        )

        status = "CHECKERBOARD DETECTED - PRESS SPACE"

    else:

        status = "CHECKERBOARD NOT DETECTED"

    # --------------------------------------------------------
    # Display information
    # --------------------------------------------------------

    cv2.putText(
        display,
        f"CALIBRATION IMAGES: {len(image_points)}/{TARGET_IMAGES}",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        status,
        (25, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        "SPACE = CAPTURE    Q = QUIT",
        (25, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "NAVIGEN - Camera Calibration",
        display
    )

    key = cv2.waitKey(1) & 0xFF

    # --------------------------------------------------------
    # Capture calibration image
    # --------------------------------------------------------

    if key == ord(" "):

        current_time = time.time()

        # Prevent accidental double capture
        if current_time - last_capture_time < 0.7:
            continue

        last_capture_time = current_time

        if found:

            object_points.append(
                object_points_single.copy()
            )

            image_points.append(
                refined_corners.copy()
            )

            print(
                f"[{len(image_points)}/{TARGET_IMAGES}] "
                "Calibration view captured."
            )

        else:

            print(
                "Checkerboard not detected. "
                "Move camera and try again."
            )

    # --------------------------------------------------------
    # Quit
    # --------------------------------------------------------

    if key == ord("q"):

        break

    # --------------------------------------------------------
    # Automatically finish after target
    # --------------------------------------------------------

    if len(image_points) >= TARGET_IMAGES:

        print()
        print("Target number of calibration images reached.")
        break


# ============================================================
# CLEANUP CAMERA
# ============================================================

cap.release()
cv2.destroyAllWindows()


# ============================================================
# CHECK DATA
# ============================================================

if len(image_points) < 10:

    print()
    print("==============================================")
    print(" CALIBRATION FAILED")
    print("==============================================")
    print()
    print(
        "At least 10 good views are recommended."
    )
    print(
        "Captured:",
        len(image_points)
    )
    print()

    exit()


# ============================================================
# CAMERA CALIBRATION
# ============================================================

print()
print("Calculating camera parameters...")
print()


image_size = (
    FRAME_WIDTH,
    FRAME_HEIGHT
)


ret, camera_matrix, distortion, rvecs, tvecs = (
    cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )
)


# ============================================================
# REPROJECTION ERROR
# ============================================================

total_error = 0.0

for i in range(len(object_points)):

    projected_points, _ = cv2.projectPoints(
        object_points[i],
        rvecs[i],
        tvecs[i],
        camera_matrix,
        distortion
    )

    error = cv2.norm(
        image_points[i],
        projected_points,
        cv2.NORM_L2
    ) / len(projected_points)

    total_error += error


mean_error = (
    total_error /
    len(object_points)
)


# ============================================================
# SAVE CALIBRATION
# ============================================================

os.makedirs(
    "calibration",
    exist_ok=True
)

output_file = (
    "calibration/camera_calibration.npz"
)

np.savez(
    output_file,
    camera_matrix=camera_matrix,
    distortion_coefficients=distortion,
    image_width=FRAME_WIDTH,
    image_height=FRAME_HEIGHT,
    reprojection_error=mean_error
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("==============================================")
print(" CAMERA CALIBRATION COMPLETE")
print("==============================================")
print()

print(
    "Calibration images:",
    len(image_points)
)

print()

print("Camera Matrix:")
print(camera_matrix)

print()

print("Distortion Coefficients:")
print(distortion)

print()

print(
    f"Mean Reprojection Error: {mean_error:.4f} pixels"
)

print()

print(
    "Saved to:",
    output_file
)

print()
print("==============================================")
