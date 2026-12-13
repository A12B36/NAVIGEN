import cv2
import numpy as np
import time

print("=" * 60)
print("NAVIGEN - ROBUST VISUAL ODOMETRY V2")
print("=" * 60)

# ------------------------------------------------------------
# CAMERA
# ------------------------------------------------------------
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

# ------------------------------------------------------------
# ORB FEATURE DETECTOR
# ------------------------------------------------------------
orb = cv2.ORB_create(
    nfeatures=2500,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=15,
    fastThreshold=12
)

# ------------------------------------------------------------
# BF MATCHER
# ------------------------------------------------------------
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

# ------------------------------------------------------------
# FIRST FRAME
# ------------------------------------------------------------
ret, prev_frame = cap.read()

if not ret:
    print("ERROR: Could not read first frame.")
    cap.release()
    exit()

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

prev_kp, prev_des = orb.detectAndCompute(prev_gray, None)

# ------------------------------------------------------------
# INITIAL POSE
# ------------------------------------------------------------
x = 0.0
y = 0.0
theta = 0.0

trajectory = [(x, y)]

frame_count = 0
tracking_failures = 0

previous_time = time.time()

# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame lost.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    kp, des = orb.detectAndCompute(gray, None)

    display = frame.copy()

    matches = []
    good_matches = []

    # --------------------------------------------------------
    # FEATURE MATCHING
    # --------------------------------------------------------
    if (
        prev_des is not None
        and des is not None
        and len(prev_des) > 10
        and len(des) > 10
    ):

        try:

            matches = bf.knnMatch(prev_des, des, k=2)

            # Lowe ratio test
            for pair in matches:

                if len(pair) < 2:
                    continue

                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        except cv2.error:
            good_matches = []

    # --------------------------------------------------------
    # MOTION ESTIMATION
    # --------------------------------------------------------
    inliers = 0
    dx = 0.0
    dy = 0.0

    if len(good_matches) >= 8:

        pts_prev = np.float32(
            [prev_kp[m.queryIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        pts_curr = np.float32(
            [kp[m.trainIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        # Robust affine estimation
        M, mask = cv2.estimateAffinePartial2D(
            pts_prev,
            pts_curr,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.99
        )

        if M is not None and mask is not None:

            inliers = int(mask.sum())

            if inliers >= 8:

                # Translation in image coordinates
                tx = M[0, 2]
                ty = M[1, 2]

                # Rotation
                rotation = np.arctan2(M[1, 0], M[0, 0])

                # Convert image motion into approximate robot motion
                dx = -tx * 0.002
                dy = ty * 0.002

                theta += rotation

                # Limit abnormal jumps
                dx = np.clip(dx, -0.15, 0.15)
                dy = np.clip(dy, -0.15, 0.15)

                x += dx
                y += dy

                trajectory.append((x, y))

            else:
                tracking_failures += 1

        else:
            tracking_failures += 1

    else:
        tracking_failures += 1

    # --------------------------------------------------------
    # DRAW FEATURE MATCHES
    # --------------------------------------------------------
    for m in good_matches[:80]:

        p1 = tuple(
            np.int32(prev_kp[m.queryIdx].pt)
        )

        p2 = tuple(
            np.int32(kp[m.trainIdx].pt)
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

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------
    current_time = time.time()

    dt = current_time - previous_time

    fps = 1.0 / dt if dt > 0 else 0.0

    previous_time = current_time

    frame_count += 1

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------
    if inliers >= 30:
        status = "TRACKING GOOD"
    elif inliers >= 15:
        status = "TRACKING WEAK"
    else:
        status = "MOTION LOST"

    # --------------------------------------------------------
    # TEXT
    # --------------------------------------------------------
    cv2.putText(
        display,
        f"STATUS: {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if inliers >= 30 else (0, 0, 255),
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
        f"Inliers: {inliers}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Pose X: {x:.3f}",
        (20, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Pose Y: {y:.3f}",
        (20, 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Heading: {np.degrees(theta):.1f} deg",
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

    cv2.putText(
        display,
        f"Failures: {tracking_failures}",
        (20, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # TRAJECTORY VIEW
    # --------------------------------------------------------
    map_size = 300

    map_view = np.zeros(
        (map_size, map_size, 3),
        dtype=np.uint8
    )

    scale = 300

    center_x = map_size // 2
    center_y = map_size // 2

    for i in range(1, len(trajectory)):

        p1 = trajectory[i - 1]
        p2 = trajectory[i]

        a = (
            int(center_x + p1[0] * scale),
            int(center_y - p1[1] * scale)
        )

        b = (
            int(center_x + p2[0] * scale),
            int(center_y - p2[1] * scale)
        )

        cv2.line(
            map_view,
            a,
            b,
            (255, 255, 255),
            2
        )

    current_point = (
        int(center_x + x * scale),
        int(center_y - y * scale)
    )

    cv2.circle(
        map_view,
        current_point,
        6,
        (0, 0, 255),
        -1
    )

    cv2.circle(
        map_view,
        (center_x, center_y),
        4,
        (0, 255, 0),
        -1
    )

    cv2.putText(
        map_view,
        "LOCAL TRAJECTORY",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------
    cv2.imshow(
        "NAVIGEN - Visual Odometry V2",
        display
    )

    cv2.imshow(
        "NAVIGEN - VO Trajectory",
        map_view
    )

    # --------------------------------------------------------
    # UPDATE PREVIOUS FRAME
    # --------------------------------------------------------
    prev_gray = gray
    prev_kp = kp
    prev_des = des

    # --------------------------------------------------------
    # EXIT
    # --------------------------------------------------------
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ------------------------------------------------------------
# CLEANUP
# ------------------------------------------------------------
cap.release()
cv2.destroyAllWindows()

print()
print("=" * 60)
print("VISUAL ODOMETRY V2 STOPPED")
print("=" * 60)
print(f"Frames processed : {frame_count}")
print(f"Trajectory points: {len(trajectory)}")
print(f"Final X          : {x:.3f}")
print(f"Final Y          : {y:.3f}")
print(f"Final heading    : {np.degrees(theta):.2f} degrees")
print(f"Tracking failures: {tracking_failures}")
print()
print("IMPORTANT:")
print("This is still MONOCULAR visual odometry.")
print("Translation scale is arbitrary.")
print("IMU fusion and camera calibration are not yet included.")
