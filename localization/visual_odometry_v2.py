import cv2
import numpy as np
import time


# ============================================================
# NAVIGEN - ROBUST MONOCULAR VISUAL ODOMETRY V2
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

MAX_FEATURES = 1500

MIN_MATCHES = 30
MIN_INLIERS = 15

# Approximate camera intrinsics for V2
# Proper calibration will replace these later.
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
# ORB
# ============================================================

def create_orb():

    return cv2.ORB_create(
        nfeatures=MAX_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        firstLevel=0,
        WTA_K=2,
        scoreType=cv2.ORB_HARRIS_SCORE,
        patchSize=31,
        fastThreshold=15
    )


# ============================================================
# FEATURE DETECTION
# ============================================================

def get_features(gray, orb):

    keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    return keypoints, descriptors


# ============================================================
# ROBUST FEATURE MATCHING
# ============================================================

def match_features(desc1, desc2):

    if desc1 is None or desc2 is None:
        return []

    if len(desc1) < 2 or len(desc2) < 2:
        return []

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING
    )

    knn_matches = matcher.knnMatch(
        desc1,
        desc2,
        k=2
    )

    good_matches = []

    for pair in knn_matches:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < 0.70 * n.distance:

            good_matches.append(m)

    # Best matches first
    good_matches.sort(
        key=lambda x: x.distance
    )

    return good_matches


# ============================================================
# ESTIMATE MOTION
# ============================================================

def estimate_motion(
    kp1,
    kp2,
    matches
):

    if len(matches) < MIN_MATCHES:

        return None, None, 0, None, None

    points1 = np.float32(
        [
            kp1[m.queryIdx].pt
            for m in matches
        ]
    )

    points2 = np.float32(
        [
            kp2[m.trainIdx].pt
            for m in matches
        ]
    )

    # --------------------------------------------------------
    # Essential matrix with RANSAC
    # --------------------------------------------------------

    E, mask = cv2.findEssentialMat(
        points1,
        points2,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0
    )

    if E is None:

        return None, None, 0, None, None

    # --------------------------------------------------------
    # Recover pose
    # --------------------------------------------------------

    inliers, R, t, pose_mask = cv2.recoverPose(
        E,
        points1,
        points2,
        K,
        mask=mask
    )

    if pose_mask is None:

        return None, None, 0, None, None

    # Actual inlier points
    valid_mask = pose_mask.ravel() > 0

    inlier_points1 = points1[valid_mask]
    inlier_points2 = points2[valid_mask]

    inlier_count = len(
        inlier_points1
    )

    if inlier_count < MIN_INLIERS:

        return (
            None,
            None,
            inlier_count,
            inlier_points1,
            inlier_points2
        )

    return (
        R,
        t,
        inlier_count,
        inlier_points1,
        inlier_points2
    )


# ============================================================
# ROTATION TO EULER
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
# DRAW TRACKING
# ============================================================

def draw_tracking(
    frame,
    kp1,
    kp2,
    matches
):

    output = frame.copy()

    for m in matches[:100]:

        p1 = kp1[m.queryIdx].pt
        p2 = kp2[m.trainIdx].pt

        x1, y1 = map(
            int,
            p1
        )

        x2, y2 = map(
            int,
            p2
        )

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
    print(" NAVIGEN - ROBUST VISUAL ODOMETRY V2")
    print("==============================================")

    print("\nCamera matrix:")
    print(K)

    print("\nV2 improvements:")
    print("- Stricter feature matching")
    print("- RANSAC geometric verification")
    print("- Explicit inlier filtering")
    print("- Bad frames rejected")
    print("- Motion confidence state")

    print(
        "\nNOTE: Translation scale remains arbitrary."
    )

    # --------------------------------------------------------
    # Create ORB
    # --------------------------------------------------------

    orb = create_orb()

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

        print("ERROR: Could not read camera.")
        cap.release()
        return

    previous_gray = cv2.cvtColor(
        previous_frame,
        cv2.COLOR_BGR2GRAY
    )

    previous_kp, previous_desc = get_features(
        previous_gray,
        orb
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

    previous_time = time.time()

    fps = 0.0

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:

            print(
                "ERROR: Failed to read frame."
            )

            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------------------
        # Features
        # ----------------------------------------------------

        current_kp, current_desc = get_features(
            gray,
            orb
        )

        # ----------------------------------------------------
        # Matches
        # ----------------------------------------------------

        matches = match_features(
            previous_desc,
            current_desc
        )

        # ----------------------------------------------------
        # Motion
        # ----------------------------------------------------

        R, t, inlier_count, inlier_p1, inlier_p2 = (
            estimate_motion(
                previous_kp,
                current_kp,
                matches
            )
        )

        # ----------------------------------------------------
        # Accept / reject motion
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

            # Update pose ONLY after successful geometry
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

        # ----------------------------------------------------
        # Draw
        # ----------------------------------------------------

        output = draw_tracking(
            frame,
            previous_kp,
            current_kp,
            matches
        )

        # ----------------------------------------------------
        # Information
        # ----------------------------------------------------

        cv2.putText(
            output,
            f"FEATURES: {len(current_kp)}",
            (25, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"MATCHES: {len(matches)}",
            (25, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"INLIERS: {inlier_count}",
            (25, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"STATE: {tracking_state}",
            (25, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE X: {position[0]:.2f}",
            (25, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE Y: {position[1]:.2f}",
            (25, 205),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE Z: {position[2]:.2f}",
            (25, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"YAW: {yaw:.1f} deg",
            (25, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"PITCH: {pitch:.1f} deg",
            (25, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (25, 345),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"SUCCESS: {successful_frames}",
            (25, 385),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"REJECTED: {rejected_frames}",
            (25, 415),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            "MONOCULAR SCALE: ARBITRARY",
            (25, 455),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "NAVIGEN - Visual Odometry V2",
            output
        )

        # ----------------------------------------------------
        # Prepare next frame
        # ----------------------------------------------------

        previous_kp = current_kp
        previous_desc = current_desc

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
    print(" Visual odometry V2 stopped.")
    print("==============================================")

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
