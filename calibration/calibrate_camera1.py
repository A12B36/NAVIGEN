import cv2
import numpy as np
import os


# ============================================================
# NAVIGEN - ROBUST CAMERA CALIBRATION V2
# Checkerboard: 9 x 6 INTERNAL corners
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

CHECKERBOARD = (9, 6)

TARGET_IMAGES = 20

SQUARE_SIZE = 1.0


# ============================================================
# 3D CHECKERBOARD POINTS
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
# CHECKERBOARD DETECTION
# ============================================================

def detect_checkerboard(gray):

    # --------------------------------------------------------
    # Method 1:
    # findChessboardCornersSB
    # --------------------------------------------------------

    if hasattr(cv2, "findChessboardCornersSB"):

        flags = (
            cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
        )

        found, corners = cv2.findChessboardCornersSB(
            gray,
            CHECKERBOARD,
            flags
        )

        if found:

            return True, corners

    # --------------------------------------------------------
    # Method 2:
    # Normal checkerboard detector
    # --------------------------------------------------------

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        flags
    )

    if found:

        criteria = (
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        return True, corners

    # --------------------------------------------------------
    # Method 3:
    # CLAHE enhanced image
    # --------------------------------------------------------

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    found, corners = cv2.findChessboardCorners(
        enhanced,
        CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if found:

        criteria = (
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        corners = cv2.cornerSubPix(
            enhanced,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        return True, corners

    return False, None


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
print(" NAVIGEN - ROBUST CAMERA CALIBRATION V2")
print("==============================================")
print()
print("Checkerboard: 9 x 6 internal corners")
print()
print("CONTROLS:")
print("SPACE = capture")
print("Q     = quit")
print()
print("Target:", TARGET_IMAGES, "images")
print()
print("Keep the COMPLETE checkerboard visible.")
print()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Camera frame failed.")
        break


    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    # --------------------------------------------------------
    # Detect
    # --------------------------------------------------------

    found, corners = detect_checkerboard(gray)


    display = frame.copy()


    if found:

        cv2.drawChessboardCorners(
            display,
            CHECKERBOARD,
            corners,
            True
        )

        status = "CHECKERBOARD DETECTED"

    else:

        status = "SEARCHING FOR CHECKERBOARD"


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    cv2.putText(
        display,
        f"CAPTURED: {len(image_points)}/{TARGET_IMAGES}",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        status,
        (25, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        "SPACE = CAPTURE",
        (25, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        "Q = QUIT",
        (25, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.imshow(
        "NAVIGEN - Camera Calibration V2",
        display
    )


    key = cv2.waitKey(1) & 0xFF


    # --------------------------------------------------------
    # Capture
    # --------------------------------------------------------

    if key == ord(" "):

        if found:

            object_points.append(
                object_points_single.copy()
            )

            image_points.append(
                corners.copy()
            )

            print(
                f"[{len(image_points)}/{TARGET_IMAGES}] "
                "Calibration image captured."
            )

        else:

            print(
                "Checkerboard not detected. "
                "Adjust the camera position."
            )


    # --------------------------------------------------------
    # Quit
    # --------------------------------------------------------

    if key == ord("q"):

        break


    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    if len(image_points) >= TARGET_IMAGES:

        print()
        print("20 calibration views collected.")
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()


# ============================================================
# VALIDATION
# ============================================================

if len(image_points) < 10:

    print()
    print("==============================================")
    print(" CALIBRATION FAILED")
    print("==============================================")
    print()
    print(
        "Only",
        len(image_points),
        "valid images were captured."
    )
    print()
    exit()


# ============================================================
# CALIBRATE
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
# SAVE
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
# RESULTS
# ============================================================

print()
print("==============================================")
print(" CAMERA CALIBRATION COMPLETE")
print("==============================================")
print()

print(
    "Images used:",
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
    f"Mean Reprojection Error: "
    f"{mean_error:.4f} pixels"
)

print()

print(
    "Saved:",
    output_file
)

print()
