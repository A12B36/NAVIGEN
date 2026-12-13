import cv2
import numpy as np
import os
import time


# ============================================================
# NAVIGEN - LOCAL VISUAL MAPPING V1
# ============================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Approximate camera intrinsics.
# These are temporary until we obtain real calibration.
FX = 900.0
FY = 900.0
CX = FRAME_WIDTH / 2.0
CY = FRAME_HEIGHT / 2.0

K = np.array([
    [FX, 0, CX],
    [0, FY, CY],
    [0,  0,  1]
], dtype=np.float64)


# ============================================================
# ORB CONFIGURATION
# ============================================================

MAX_FEATURES = 1500

orb = cv2.ORB_create(
    nfeatures=MAX_FEATURES,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=31,
    patchSize=31,
    fastThreshold=20
)


# ============================================================
# MATCHER
# ============================================================

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)


# ============================================================
# TRAJECTORY
# ============================================================

trajectory = [
    np.array([0.0, 0.0, 0.0])
]

current_position = np.eye(4, dtype=np.float64)


# ============================================================
# LANDMARK STORAGE
# ============================================================

landmarks = []


# ============================================================
# MATCH FEATURES
# ============================================================

def match_features(desc1, desc2):

    if desc1 is None or desc2 is None:
        return []

    if len(desc1) < 10 or len(desc2) < 10:
        return []

    matches = matcher.knnMatch(
        desc1,
        desc2,
        k=2
    )

    good = []

    for pair in matches:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good.append(m)

    return good


# ============================================================
# ESTIMATE MOTION
# ============================================================

def estimate_motion(points1, points2):

    if len(points1) < 8:
        return None

    E, mask = cv2.findEssentialMat(
        points1,
        points2,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5
    )

    if E is None:
        return None

    # Sometimes OpenCV can return multiple essential matrices.
    # RecoverPose handles the normal case here.
    try:

        inliers, R, t, pose_mask = cv2.recoverPose(
            E,
            points1,
            points2,
            K,
            mask=mask
        )

    except Exception:
        return None

    if inliers < 8:
        return None

    return R, t.reshape(3), pose_mask


# ============================================================
# TRIANGULATE LANDMARKS
# ============================================================

def triangulate_landmarks(
    points1,
    points2,
    R,
    t,
    mask
):

    if len(points1) == 0:
        return []

    P1 = K @ np.hstack([
        np.eye(3),
        np.zeros((3, 1))
    ])

    P2 = K @ np.hstack([
        R,
        t.reshape(3, 1)
    ])

    valid = mask.ravel() > 0

    p1 = points1[valid]
    p2 = points2[valid]

    if len(p1) < 8:
        return []

    points4d = cv2.triangulatePoints(
        P1,
        P2,
        p1.T,
        p2.T
    )

    points3d = (
        points4d[:3] /
        points4d[3]
    ).T

    good_points = []

    for point in points3d:

        if not np.all(np.isfinite(point)):
            continue

        # Remove extremely large / unstable points
        if np.linalg.norm(point) > 50:
            continue

        # Keep points in front of first camera
        if point[2] <= 0:
            continue

        good_points.append(point)

    return good_points


# ============================================================
# DRAW TOP-DOWN MAP
# ============================================================

def create_map():

    size = 700

    canvas = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    center = size // 2

    # Grid
    for i in range(0, size, 50):

        cv2.line(
            canvas,
            (i, 0),
            (i, size),
            (40, 40, 40),
            1
        )

        cv2.line(
            canvas,
            (0, i),
            (size, i),
            (40, 40, 40),
            1
        )

    # Origin
    cv2.circle(
        canvas,
        (center, center),
        5,
        (255, 255, 255),
        -1
    )

    # --------------------------------------------------------
    # Draw landmarks
    # --------------------------------------------------------

    scale = 20.0

    for point in landmarks:

        x = int(
            center + point[0] * scale
        )

        z = int(
            center - point[2] * scale
        )

        if (
            0 <= x < size
            and
            0 <= z < size
        ):

            cv2.circle(
                canvas,
                (x, z),
                2,
                (180, 180, 180),
                -1
            )

    # --------------------------------------------------------
    # Draw trajectory
    # --------------------------------------------------------

    for i in range(
        1,
        len(trajectory)
    ):

        p1 = trajectory[i - 1]
        p2 = trajectory[i]

        x1 = int(
            center + p1[0] * scale
        )

        z1 = int(
            center - p1[2] * scale
        )

        x2 = int(
            center + p2[0] * scale
        )

        z2 = int(
            center - p2[2] * scale
        )

        if (
            0 <= x1 < size
            and 0 <= z1 < size
            and
            0 <= x2 < size
            and 0 <= z2 < size
        ):

            cv2.line(
                canvas,
                (x1, z1),
                (x2, z2),
                (255, 255, 255),
                2
            )

    # Current camera
    current = trajectory[-1]

    current_x = int(
        center + current[0] * scale
    )

    current_z = int(
        center - current[2] * scale
    )

    if (
        0 <= current_x < size
        and
        0 <= current_z < size
    ):

        cv2.circle(
            canvas,
            (current_x, current_z),
            7,
            (255, 255, 255),
            -1
        )

    return canvas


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
print(" NAVIGEN - LOCAL VISUAL MAPPING V1")
print("==============================================")
print()
print("Camera started.")
print()
print("Move the camera slowly.")
print("Try to keep textured objects in view.")
print()
print("Press Q to quit.")
print()


# ============================================================
# FIRST FRAME
# ============================================================

ret, previous_frame = cap.read()

if not ret:

    print("ERROR: Could not read first frame.")
    cap.release()
    exit()


previous_gray = cv2.cvtColor(
    previous_frame,
    cv2.COLOR_BGR2GRAY
)

previous_keypoints, previous_descriptors = (
    orb.detectAndCompute(
        previous_gray,
        None
    )
)


# ============================================================
# FPS
# ============================================================

frame_count = 0
start_time = time.time()

last_inliers = 0
last_matches = 0

state = "INITIALIZING"


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    # --------------------------------------------------------
    # Detect features
    # --------------------------------------------------------

    keypoints, descriptors = (
        orb.detectAndCompute(
            gray,
            None
        )
    )


    matches = match_features(
        previous_descriptors,
        descriptors
    )


    last_matches = len(matches)


    # --------------------------------------------------------
    # Estimate motion
    # --------------------------------------------------------

    if len(matches) >= 8:

        points1 = np.float32([
            previous_keypoints[m.queryIdx].pt
            for m in matches
        ])

        points2 = np.float32([
            keypoints[m.trainIdx].pt
            for m in matches
        ])


        motion = estimate_motion(
            points1,
            points2
        )


        if motion is not None:

            R, t, pose_mask = motion


            inlier_count = int(
                np.sum(
                    pose_mask > 0
                )
            )


            last_inliers = inlier_count


            if inlier_count >= 15:

                state = "TRACKING"


                # ------------------------------------------------
                # Update pose
                # ------------------------------------------------

                T = np.eye(
                    4,
                    dtype=np.float64
                )

                T[:3, :3] = R
                T[:3, 3] = t


                current_position = (
                    current_position @
                    np.linalg.inv(T)
                )


                position = (
                    current_position[:3, 3]
                    .copy()
                )


                trajectory.append(
                    position
                )


                # ------------------------------------------------
                # Triangulate landmarks
                # ------------------------------------------------

                new_landmarks = (
                    triangulate_landmarks(
                        points1,
                        points2,
                        R,
                        t,
                        pose_mask
                    )
                )


                # Transform new landmarks into
                # current map coordinate system.

                for point in new_landmarks:

                    homogeneous = np.append(
                        point,
                        1.0
                    )

                    world_point = (
                        current_position @
                        homogeneous
                    )[:3]

                    landmarks.append(
                        world_point
                    )


                # Limit memory
                if len(landmarks) > 10000:

                    landmarks = (
                        landmarks[-10000:]
                    )


            else:

                state = "LOW INLIERS"

        else:

            state = "MOTION LOST"

    else:

        state = "NOT ENOUGH MATCHES"


    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    frame_count += 1

    elapsed = (
        time.time() -
        start_time
    )

    fps = (
        frame_count /
        elapsed
        if elapsed > 0
        else 0
    )


    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    display = frame.copy()


    cv2.putText(
        display,
        f"FEATURES: {len(keypoints)}",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"MATCHES: {last_matches}",
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"INLIERS: {last_inliers}",
        (25, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"STATE: {state}",
        (25, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"POSE X: {current_position[0,3]:.2f}",
        (25, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"POSE Y: {current_position[1,3]:.2f}",
        (25, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"POSE Z: {current_position[2,3]:.2f}",
        (25, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"LANDMARKS: {len(landmarks)}",
        (25, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"FPS: {fps:.1f}",
        (25, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        "MONOCULAR SCALE: ARBITRARY",
        (25, 355),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # Create map
    # --------------------------------------------------------

    map_view = create_map()


    # Resize camera image
    # to fit beside map

    camera_small = cv2.resize(
        display,
        (640, 360)
    )

    map_small = cv2.resize(
        map_view,
        (640, 640)
    )


    # Add map title

    cv2.putText(
        map_small,
        "LOCAL VISUAL MAP",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    cv2.imshow(
        "NAVIGEN - Local Mapping V1",
        camera_small
    )

    cv2.imshow(
        "NAVIGEN - Local Map",
        map_small
    )


    # --------------------------------------------------------
    # Prepare next frame
    # --------------------------------------------------------

    previous_gray = gray

    previous_keypoints = keypoints

    previous_descriptors = descriptors


    # --------------------------------------------------------
    # Quit
    # --------------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()


# ============================================================
# SAVE TRAJECTORY
# ============================================================

os.makedirs(
    "mapping/results",
    exist_ok=True
)


trajectory_array = np.array(
    trajectory
)


np.save(
    "mapping/results/trajectory_v1.npy",
    trajectory_array
)


np.save(
    "mapping/results/landmarks_v1.npy",
    np.array(landmarks)
)


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("==============================================")
print(" LOCAL MAPPING TEST STOPPED")
print("==============================================")
print()

print(
    "Trajectory points:",
    len(trajectory)
)

print(
    "Map landmarks:",
    len(landmarks)
)

print(
    "Final state:",
    state
)

print()

print(
    "Trajectory saved to:"
)

print(
    "mapping/results/trajectory_v1.npy"
)

print()

print(
    "Landmarks saved to:"
)

print(
    "mapping/results/landmarks_v1.npy"
)

print()

print("MONOCULAR SCALE: ARBITRARY")
print()
