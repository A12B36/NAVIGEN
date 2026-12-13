import cv2
import numpy as np
import time

print("=" * 60)
print("NAVIGEN - VISUAL ODOMETRY V3")
print("=" * 60)

# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera started.")
print("Move the camera slowly.")
print("Keep textured objects in view.")
print("Press Q to quit.")

# ============================================================
# CAMERA INTRINSIC APPROXIMATION
# ============================================================
#
# Calibration has not yet been completed.
# Therefore we use an approximate focal length based on
# the 1280x720 camera image.
#
# This is ONLY for this VO prototype.
#
# ============================================================

width = 1280
height = 720

focal_length = 900.0

cx = width / 2.0
cy = height / 2.0

K = np.array([
    [focal_length, 0, cx],
    [0, focal_length, cy],
    [0, 0, 1]
], dtype=np.float64)

# ============================================================
# ORB
# ============================================================

orb = cv2.ORB_create(
    nfeatures=3000,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=15,
    fastThreshold=10
)

# ============================================================
# MATCHER
# ============================================================

bf = cv2.BFMatcher(cv2.NORM_HAMMING)

# ============================================================
# FIRST FRAME
# ============================================================

ret, prev_frame = cap.read()

if not ret:
    print("ERROR: Could not capture first frame.")
    cap.release()
    exit()

prev_gray = cv2.cvtColor(
    prev_frame,
    cv2.COLOR_BGR2GRAY
)

prev_kp, prev_des = orb.detectAndCompute(
    prev_gray,
    None
)

# ============================================================
# POSE
# ============================================================

R_total = np.eye(3, dtype=np.float64)

t_total = np.zeros(
    (3, 1),
    dtype=np.float64
)

trajectory = [(0.0, 0.0)]

frame_count = 0
tracking_failures = 0

previous_time = time.time()

# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame lost.")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    kp, des = orb.detectAndCompute(
        gray,
        None
    )

    display = frame.copy()

    good_matches = []

    # ========================================================
    # FEATURE MATCHING
    # ========================================================

    if (
        prev_des is not None
        and des is not None
        and len(prev_des) > 10
        and len(des) > 10
    ):

        try:

            raw_matches = bf.knnMatch(
                prev_des,
                des,
                k=2
            )

            for pair in raw_matches:

                if len(pair) < 2:
                    continue

                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        except cv2.error:

            good_matches = []

    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    inliers = 0
    pose_valid = False

    # ========================================================
    # ESSENTIAL MATRIX
    # ========================================================

    if len(good_matches) >= 8:

        pts_prev = np.float32([
            prev_kp[m.queryIdx].pt
            for m in good_matches
        ])

        pts_curr = np.float32([
            kp[m.trainIdx].pt
            for m in good_matches
        ])

        # ----------------------------------------------------
        # Estimate Essential Matrix
        # ----------------------------------------------------

        E, mask = cv2.findEssentialMat(
            pts_curr,
            pts_prev,
            K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.5
        )

        if E is not None:

            try:

                # ------------------------------------------------
                # Recover relative camera pose
                # ------------------------------------------------

                inliers_pose, R, t, pose_mask = cv2.recoverPose(
                    E,
                    pts_curr,
                    pts_prev,
                    K
                )

                inliers = int(inliers_pose)

                # ------------------------------------------------
                # Accept only sufficiently strong tracking
                # ------------------------------------------------

                if inliers >= 15:

                    pose_valid = True

                    # ------------------------------------------------
                    # Normalize translation
                    #
                    # Monocular camera cannot determine absolute
                    # translation scale.
                    # ------------------------------------------------

                    t_norm = np.linalg.norm(t)

                    if t_norm > 1e-6:

                        t = t / t_norm

                    # ------------------------------------------------
                    # Small arbitrary scale for visualization
                    # ------------------------------------------------

                    translation_scale = 0.03

                    t_scaled = (
                        R_total @
                        (t * translation_scale)
                    )

                    t_total = (
                        t_total +
                        t_scaled
                    )

                    R_total = (
                        R @
                        R_total
                    )

                else:

                    tracking_failures += 1

            except cv2.error:

                tracking_failures += 1

        else:

            tracking_failures += 1

    else:

        tracking_failures += 1

    # ========================================================
    # DRAW MATCHES
    # ========================================================

    for m in good_matches[:100]:

        p1 = tuple(
            np.int32(
                prev_kp[m.queryIdx].pt
            )
        )

        p2 = tuple(
            np.int32(
                kp[m.trainIdx].pt
            )
        )

        cv2.line(
            display,
            p1,
            p2,
            (0, 255, 0),
            1
        )

        cv2.circle(
            display,
            p2,
            3,
            (0, 0, 255),
            -1
        )

    # ========================================================
    # CURRENT POSITION
    # ========================================================

    x = float(t_total[0, 0])
    y = float(t_total[2, 0])

    trajectory.append(
        (x, y)
    )

    # ========================================================
    # HEADING
    # ========================================================

    heading = np.arctan2(
        R_total[0, 2],
        R_total[2, 2]
    )

    heading_deg = np.degrees(
        heading
    )

    # ========================================================
    # STATUS
    # ========================================================

    if pose_valid and inliers >= 40:

        status = "TRACKING GOOD"

    elif pose_valid and inliers >= 15:

        status = "TRACKING WEAK"

    else:

        status = "MOTION LOST"

    # ========================================================
    # FPS
    # ========================================================

    current_time = time.time()

    dt = current_time - previous_time

    if dt > 0:
        fps = 1.0 / dt
    else:
        fps = 0.0

    previous_time = current_time

    frame_count += 1

    # ========================================================
    # INFORMATION DISPLAY
    # ========================================================

    status_color = (
        (0, 255, 0)
        if pose_valid
        else
        (0, 0, 255)
    )

    cv2.putText(
        display,
        f"STATUS: {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    cv2.putText(
        display,
        f"Features: {len(kp)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Good matches: {len(good_matches)}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Pose inliers: {inliers}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Position X: {x:.3f}",
        (20, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Position Z: {y:.3f}",
        (20, 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Heading: {heading_deg:.1f} deg",
        (20, 225),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"FPS: {fps:.1f}",
        (20, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # ========================================================
    # TRAJECTORY MAP
    # ========================================================

    map_size = 400

    map_view = np.zeros(
        (map_size, map_size, 3),
        dtype=np.uint8
    )

    map_center = map_size // 2

    map_scale = 250.0

    for i in range(
        1,
        len(trajectory)
    ):

        p1 = trajectory[i - 1]
        p2 = trajectory[i]

        a = (
            int(
                map_center +
                p1[0] * map_scale
            ),
            int(
                map_center -
                p1[1] * map_scale
            )
        )

        b = (
            int(
                map_center +
                p2[0] * map_scale
            ),
            int(
                map_center -
                p2[1] * map_scale
            )
        )

        # Only draw points inside map
        if (
            0 <= a[0] < map_size
            and 0 <= a[1] < map_size
            and 0 <= b[0] < map_size
            and 0 <= b[1] < map_size
        ):

            cv2.line(
                map_view,
                a,
                b,
                (255, 255, 255),
                2
            )

    # Starting point
    cv2.circle(
        map_view,
        (map_center, map_center),
        5,
        (0, 255, 0),
        -1
    )

    current_point = (
        int(
            map_center +
            x * map_scale
        ),
        int(
            map_center -
            y * map_scale
        )
    )

    if (
        0 <= current_point[0] < map_size
        and
        0 <= current_point[1] < map_size
    ):

        cv2.circle(
            map_view,
            current_point,
            6,
            (0, 0, 255),
            -1
        )

    cv2.putText(
        map_view,
        "LOCAL VO TRAJECTORY",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "NAVIGEN - Visual Odometry V3",
        display
    )

    cv2.imshow(
        "NAVIGEN - VO Trajectory",
        map_view
    )

    # ========================================================
    # UPDATE PREVIOUS FRAME
    # ========================================================

    prev_gray = gray
    prev_kp = kp
    prev_des = des

    # ========================================================
    # EXIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print()
print("=" * 60)
print("VISUAL ODOMETRY V3 STOPPED")
print("=" * 60)
print(f"Frames processed : {frame_count}")
print(f"Trajectory points: {len(trajectory)}")
print(f"Final X          : {x:.3f}")
print(f"Final Z          : {y:.3f}")
print(f"Final heading    : {heading_deg:.2f} degrees")
print(f"Tracking failures: {tracking_failures}")
print()
print("Monocular scale is arbitrary.")
print("Camera calibration is not yet applied.")
print("IMU fusion is not yet included.")
print("=" * 60)
