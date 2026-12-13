import cv2
import numpy as np
import time


# ============================================================
# NAVIGEN - MONOCULAR VISUAL ODOMETRY V1
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

# ORB parameters
MAX_FEATURES = 1500

# Minimum number of valid feature matches required
MIN_MATCHES = 20

# Camera intrinsic approximation
#
# IMPORTANT:
# These are temporary approximate values.
# Proper camera calibration will be done later.
#
# For a 1280x720 camera we start with:
FX = 900.0
FY = 900.0
CX = FRAME_WIDTH / 2.0
CY = FRAME_HEIGHT / 2.0


# ============================================================
# CAMERA MATRIX
# ============================================================

K = np.array(
    [
        [FX, 0.0, CX],
        [0.0, FY, CY],
        [0.0, 0.0, 1.0]
    ],
    dtype=np.float64
)


# ============================================================
# CREATE ORB
# ============================================================

def create_orb():

    orb = cv2.ORB_create(
        nfeatures=MAX_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        firstLevel=0,
        WTA_K=2,
        scoreType=cv2.ORB_HARRIS_SCORE,
        patchSize=31,
        fastThreshold=20
    )

    return orb


# ============================================================
# FEATURE MATCHER
# ============================================================

def create_matcher():

    return cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False
    )


# ============================================================
# GET FEATURES
# ============================================================

def get_features(
    gray,
    orb
):

    keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    return keypoints, descriptors


# ============================================================
# MATCH FEATURES
# ============================================================

def match_features(
    desc1,
    desc2,
    matcher
):

    if desc1 is None or desc2 is None:

        return []

    if len(desc1) < 2 or len(desc2) < 2:

        return []

    matches = matcher.knnMatch(
        desc1,
        desc2,
        k=2
    )

    good_matches = []

    # Lowe ratio test
    for pair in matches:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:

            good_matches.append(m)

    return good_matches


# ============================================================
# ESTIMATE CAMERA MOTION
# ============================================================

def estimate_motion(
    kp1,
    kp2,
    matches
):

    if len(matches) < MIN_MATCHES:

        return None, None, None, None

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
    # Essential matrix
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

        return None, None, None, None

    # --------------------------------------------------------
    # Recover relative rotation and translation
    # --------------------------------------------------------

    inliers, R, t, pose_mask = cv2.recoverPose(
        E,
        points1,
        points2,
        K
    )

    if inliers < MIN_MATCHES:

        return None, None, None, inliers

    return R, t, points1, points2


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

        yaw = 0

    return (
        np.degrees(roll),
        np.degrees(pitch),
        np.degrees(yaw)
    )


# ============================================================
# DRAW FEATURES
# ============================================================

def draw_feature_matches(
    frame,
    kp1,
    kp2,
    matches
):

    if len(matches) == 0:

        return frame

    # Draw only a limited number to keep visualization clean
    display_matches = matches[:80]

    output = frame.copy()

    for m in display_matches:

        p1 = kp1[m.queryIdx].pt
        p2 = kp2[m.trainIdx].pt

        x1, y1 = int(p1[0]), int(p1[1])
        x2, y2 = int(p2[0]), int(p2[1])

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
    print(" NAVIGEN - MONOCULAR VISUAL ODOMETRY V1")
    print("==============================================")

    print("\nCamera matrix:")
    print(K)

    print(
        "\nNOTE: Camera intrinsics are approximate for V1."
    )

    print(
        "Proper camera calibration will be added later."
    )

    # --------------------------------------------------------
    # ORB + matcher
    # --------------------------------------------------------

    orb = create_orb()

    matcher = create_matcher()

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

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Could not read first frame.")

        cap.release()

        return

    previous_gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    previous_kp, previous_desc = get_features(
        previous_gray,
        orb
    )

    # --------------------------------------------------------
    # Accumulated pose
    #
    # IMPORTANT:
    # Translation has arbitrary monocular scale.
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
    # FPS
    # --------------------------------------------------------

    previous_time = time.time()

    fps = 0.0

    frame_count = 0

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
        # Current features
        # ----------------------------------------------------

        current_kp, current_desc = get_features(
            gray,
            orb
        )

        # ----------------------------------------------------
        # Match
        # ----------------------------------------------------

        matches = match_features(
            previous_desc,
            current_desc,
            matcher
        )

        # ----------------------------------------------------
        # Estimate motion
        # ----------------------------------------------------

        R, t, points1, points2 = estimate_motion(
            previous_kp,
            current_kp,
            matches
        )

        inlier_count = 0

        if R is not None:

            # ------------------------------------------------
            # Translation direction
            # ------------------------------------------------

            translation = t.flatten()

            # Normalize because monocular scale is unknown
            norm = np.linalg.norm(
                translation
            )

            if norm > 1e-6:

                translation = (
                    translation / norm
                )

            # ------------------------------------------------
            # Accumulate translation
            #
            # This is a RELATIVE trajectory only.
            # ------------------------------------------------

            position += (
                total_rotation @ translation
            )

            # ------------------------------------------------
            # Accumulate rotation
            # ------------------------------------------------

            total_rotation = (
                total_rotation @ R
            )

            inlier_count = len(points1)

        # ----------------------------------------------------
        # Rotation angles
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

        output = draw_feature_matches(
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
            f"POSE X: {position[0]:.2f}",
            (25, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE Y: {position[1]:.2f}",
            (25, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"POSE Z: {position[2]:.2f}",
            (25, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"YAW: {yaw:.1f} deg",
            (25, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"PITCH: {pitch:.1f} deg",
            (25, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (25, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            "MONOCULAR SCALE: ARBITRARY",
            (25, 345),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "NAVIGEN - Visual Odometry V1",
            output
        )

        # ----------------------------------------------------
        # Prepare next frame
        # ----------------------------------------------------

        previous_gray = gray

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
    print(" Visual odometry test stopped.")
    print("==============================================")

    print(
        f"Frames processed: {frame_count}"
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
