import cv2
import numpy as np
import time


# ============================================================
# NAVIGEN - VISUAL ODOMETRY V3
# Shi-Tomasi + Lucas-Kanade Optical Flow + Essential Matrix
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

# Number of tracked features
MAX_FEATURES = 800

# Minimum features required for motion estimation
MIN_TRACKED = 30

# Minimum geometric inliers
MIN_INLIERS = 15

# Approximate camera intrinsics
# Temporary values.
# Proper camera calibration will replace these later.

FX = 900.0
FY = 900.0
CX = FRAME_WIDTH / 2.0
CY = FRAME_HEIGHT / 2.0

K = np.array(
    [
        [FX, 0.0, CX],
        [0.0, FY, CY],
        [0.0, 0.0, 1.0]
    ],
    dtype=np.float64
)


# ============================================================
# FEATURE DETECTION
# ============================================================

def detect_features(gray):

    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
        useHarrisDetector=False
    )

    if points is None:
        return None

    return points.astype(np.float32)


# ============================================================
# OPTICAL FLOW
# ============================================================

def track_features(
    previous_gray,
    current_gray,
    previous_points
):

    if previous_points is None:
        return None, None

    current_points, status, error = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS |
            cv2.TERM_CRITERIA_COUNT,
            30,
            0.01
        )
    )

    if current_points is None:

        return None, None

    status = status.reshape(-1)

    error = error.reshape(-1)

    good = (
        (status == 1) &
        (error < 30)
    )

    previous_good = previous_points[
        good
    ]

    current_good = current_points[
        good
    ]

    return (
        previous_good,
        current_good
    )


# ============================================================
# ESTIMATE CAMERA MOTION
# ============================================================

def estimate_motion(
    previous_points,
    current_points
):

    if previous_points is None:
        return None, None, 0

    if current_points is None:
        return None, None, 0

    if len(previous_points) < MIN_TRACKED:

        return None, None, 0

    # --------------------------------------------------------
    # Essential matrix
    # --------------------------------------------------------

    E, mask = cv2.findEssentialMat(
        previous_points,
        current_points,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5
    )

    if E is None:

        return None, None, 0

    # --------------------------------------------------------
    # Recover camera pose
    # --------------------------------------------------------

    inliers, R, t, pose_mask = cv2.recoverPose(
        E,
        previous_points,
        current_points,
        K
    )

    if pose_mask is None:

        return None, None, 0

    inlier_count = int(
        np.count_nonzero(
            pose_mask
        )
    )

    if inlier_count < MIN_INLIERS:

        return None, None, inlier_count

    return R, t, inlier_count


# ============================================================
# ROTATION TO EULER ANGLES
# ============================================================

def rotation_to_euler(R):

    sy = np.sqrt(
        R[0, 0] ** 2 +
        R[1, 0] ** 2
    )

    singular = sy < 1e-6

    if not singular:

        roll = np.arctan2(
            R[2, 1],
            R[2, 2]
        )

        pitch = np.arctan2(
            -R[2, 0],
            sy
        )

        yaw = np.arctan2(
            R[1, 0],
            R[0, 0]
        )

    else:

        roll = np.arctan2(
            -R[1, 2],
            R[1, 1]
        )

        pitch = np.arctan2(
            -R[2, 0],
            sy
        )

        yaw = 0.0

    return (
        np.degrees(roll),
        np.degrees(pitch),
        np.degrees(yaw)
    )


# ============================================================
# DRAW OPTICAL FLOW
# ============================================================

def draw_tracks(
    frame,
    previous_points,
    current_points
):

    output = frame.copy()

    if (
        previous_points is None or
        current_points is None
    ):

        return output

    number = min(
        len(previous_points),
        150
    )

    for i in range(number):

        p1 = previous_points[i].ravel()
        p2 = current_points[i].ravel()

        x1 = int(p1[0])
        y1 = int(p1[1])

        x2 = int(p2[0])
        y2 = int(p2[1])

        cv2.circle(
            output,
            (x2, y2),
            3,
            (255, 255, 255),
            -1
        )

        cv2.line(
            output,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            1
        )

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print(" NAVIGEN - VISUAL ODOMETRY V3")
    print("==============================================")

    print("\nMethod:")
    print("Shi-Tomasi feature detection")
    print("Lucas-Kanade optical flow")
    print("RANSAC Essential Matrix")
    print("Camera motion estimation")

    print("\nNOTE:")
    print("Monocular translation has arbitrary scale.")
    print("Camera calibration will be added later.")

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

    print("\nCamera started.")
    print("Move the camera slowly.")
    print("Press Q to quit.\n")

    # --------------------------------------------------------
    # First frame
    # --------------------------------------------------------

    ret, previous_frame = cap.read()

    if not ret:

        print("ERROR: Could not read first frame.")
        cap.release()
        return

    previous_gray = cv2.cvtColor(
        previous_frame,
        cv2.COLOR_BGR2GRAY
    )

    previous_points = detect_features(
        previous_gray
    )

    # --------------------------------------------------------
    # Pose
    # --------------------------------------------------------

    position = np.zeros(
        3,
        dtype=np.float64
    )

    total_rotation = np.eye(
        3,
        dtype=np.float64
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    tracking_state = "INITIALIZING"

    successful_frames = 0
    rejected_frames = 0

    frame_count = 0

    previous_time = time.time()

    fps = 0.0

    last_inliers = 0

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

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------------------
        # Track existing features
        # ----------------------------------------------------

        previous_tracked, current_tracked = track_features(
            previous_gray,
            gray,
            previous_points
        )

        tracked_count = 0

        if current_tracked is not None:

            tracked_count = len(
                current_tracked
            )

        # ----------------------------------------------------
        # Estimate motion
        # ----------------------------------------------------

        R, t, inlier_count = estimate_motion(
            previous_tracked,
            current_tracked
        )

        last_inliers = inlier_count

        # ----------------------------------------------------
        # Accept motion
        # ----------------------------------------------------

        if R is not None:

            tracking_state = "TRACKING"

            successful_frames += 1

            translation = t.flatten()

            norm = np.linalg.norm(
                translation
            )

            if norm > 1e-6:

                translation = (
                    translation / norm
                )

            position += (
                total_rotation @ translation
            )

            total_rotation = (
                total_rotation @ R
            )

        else:

            tracking_state = "MOTION LOST"

            rejected_frames += 1

        # ----------------------------------------------------
        # Re-detect features when necessary
        # ----------------------------------------------------

        if (
            current_tracked is None
            or tracked_count < 150
        ):

            previous_points = detect_features(
                gray
            )

        else:

            previous_points = (
                current_tracked.reshape(
                    -1,
                    1,
                    2
                )
            )

        # ----------------------------------------------------
        # Euler angles
        # ----------------------------------------------------

        roll, pitch, yaw = rotation_to_euler(
            total_rotation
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

        frame_count += 1

        # ----------------------------------------------------
        # Visualization
        # ----------------------------------------------------

        output = draw_tracks(
            frame,
            previous_tracked,
            current_tracked
        )

        # ----------------------------------------------------
        # Text
        # ----------------------------------------------------

        cv2.putText(
            output,
            f"TRACKED FEATURES: {tracked_count}",
            (25, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"INLIERS: {last_inliers}",
            (25, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"STATE: {tracking_state}",
            (25, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE X: {position[0]:.2f}",
            (25, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE Y: {position[1]:.2f}",
            (25, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE Z: {position[2]:.2f}",
            (25, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"YAW: {yaw:.1f} deg",
            (25, 260),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"PITCH: {pitch:.1f} deg",
            (25, 295),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (25, 335),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"SUCCESS: {successful_frames}",
            (25, 375),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"REJECTED: {rejected_frames}",
            (25, 410),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            "MONOCULAR SCALE: ARBITRARY",
            (25, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "NAVIGEN - Visual Odometry V3",
            output
        )

        # ----------------------------------------------------
        # Prepare next frame
        # ----------------------------------------------------

        previous_gray = gray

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

    print("\n==============================================")
    print(" Visual odometry V3 stopped.")
    print("==============================================")

    print(
        f"Frames processed: {frame_count}"
    )

    print(
        f"Successful frames: {successful_frames}"
    )

    print(
        f"Rejected frames: {rejected_frames}"
    )

    print(
        "Final relative position:",
        position
    )

    print(
        f"Final yaw: {yaw:.2f} degrees"
    )


if __name__ == "__main__":

    main()
