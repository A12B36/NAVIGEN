#!/usr/bin/env python3
"""
NAVIGEN — Monocular Visual Odometry (Laptop Camera)
===================================================

Purpose
-------
Estimate relative camera motion from a single camera stream using:
  1. Shi–Tomasi feature detection
  2. Pyramidal Lucas–Kanade optical flow
  3. Forward–backward flow consistency filtering
  4. Essential matrix + RANSAC
  5. recoverPose() for relative rotation and translation direction

This is a visual-odometry component, NOT a complete autonomous navigation stack.

Important limitations
---------------------
- A monocular camera cannot recover metric translation scale from these
  measurements alone. The displayed path is in arbitrary relative units.
- Camera intrinsics below are only a fallback approximation. Calibrate the
  actual camera for better geometry.
- Motion estimation can fail during pure rotation, low texture, motion blur,
  very small camera motion, or scenes dominated by independently moving objects.
- This script does not publish ROS 2 messages. It is a standalone diagnostic
  node prototype; ROS 2 publishing can be added once its coordinate convention
  and camera calibration are confirmed.

Controls
--------
Q or ESC : quit
R        : reset relative pose / trajectory
SPACE    : pause/resume processing display (camera capture continues)

Install
-------
sudo apt update
sudo apt install python3-opencv python3-numpy
or use the Python environment in which OpenCV and NumPy are installed.
"""

import argparse
import math
import time
from collections import deque

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

DEFAULT_CAMERA_INDEX = 0
DEFAULT_WIDTH = 960
DEFAULT_HEIGHT = 540
DEFAULT_FPS = 30

MAX_FEATURES = 900
MIN_TRACKED_FEATURES = 35
MIN_POSE_INLIERS = 20
REDETECT_BELOW = 220
MAX_DRAW_FEATURES = 180

# Fallback intrinsics are scaled to the actual frame size at runtime.
# These are NOT a substitute for calibrating the actual camera.
REFERENCE_WIDTH = 960.0
REFERENCE_HEIGHT = 540.0
REFERENCE_FX = 700.0
REFERENCE_FY = 700.0

# Optical-flow filtering.
FB_MAX_ERROR_PX = 1.5
LK_ERROR_MAX = 30.0
LK_WINDOW = (21, 21)
LK_PYRAMID_LEVELS = 3

# Essential-matrix RANSAC threshold is in pixels.
RANSAC_PROBABILITY = 0.999
RANSAC_THRESHOLD_PX = 1.2

# A normalized monocular translation direction is accumulated with unit scale.
# It is intentionally NOT called metres or physical distance.
RELATIVE_STEP_SCALE = 1.0

TRAJECTORY_LENGTH = 1200
DISPLAY_SCALE = 18.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="NAVIGEN monocular visual odometry using a laptop camera."
    )
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX,
                        help="Camera index (default: 0).")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH,
                        help="Requested camera width.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT,
                        help="Requested camera height.")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS,
                        help="Requested camera FPS.")
    parser.add_argument("--backend", choices=("auto", "v4l2", "any"),
                        default="auto",
                        help="Camera backend. 'auto' tries V4L2 then default.")
    parser.add_argument("--calibration", type=str, default=None,
                        help="Optional OpenCV FileStorage YAML with camera_matrix "
                             "and distortion_coefficients.")
    parser.add_argument("--no-display", action="store_true",
                        help="Run without GUI windows (useful for later ROS use).")
    return parser.parse_args()


def open_camera(index, width, height, fps, backend):
    """Open a camera, trying practical laptop-camera backends."""
    candidates = []
    if backend == "v4l2":
        candidates = [cv2.CAP_V4L2]
    elif backend == "any":
        candidates = [cv2.CAP_ANY]
    else:
        # V4L2 is generally appropriate on Linux; CAP_ANY is the fallback.
        candidates = [cv2.CAP_V4L2, cv2.CAP_ANY]

    cap = None
    for api in candidates:
        candidate = cv2.VideoCapture(index, api)
        if candidate.isOpened():
            cap = candidate
            break
        candidate.release()

    if cap is None or not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {index}. Try --camera 1 or --backend any."
        )

    # Prefer MJPG when supported, but do not assume the driver accepts it.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Reduce buffering where supported, so the display uses recent frames.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Read a few frames to allow auto-exposure/auto-white-balance to settle.
    frame = None
    for _ in range(10):
        ok, frame = cap.read()
        if ok and frame is not None:
            break

    if frame is None:
        cap.release()
        raise RuntimeError("Camera opened, but no valid frame could be read.")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[camera] index={index}, actual={actual_w}x{actual_h}, "
          f"reported_fps={actual_fps:.1f}")
    return cap, frame


def load_camera_model(calibration_path, width, height):
    """
    Load calibration from OpenCV YAML if supplied; otherwise use a rough
    focal-length approximation scaled to the current image size.

    Expected YAML keys:
      camera_matrix: 3x3
      distortion_coefficients: 1xN
    """
    if calibration_path:
        fs = cv2.FileStorage(calibration_path, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise RuntimeError(f"Cannot open calibration file: {calibration_path}")

        K = fs.getNode("camera_matrix").mat()
        dist = fs.getNode("distortion_coefficients").mat()
        fs.release()

        if K is None or K.shape != (3, 3):
            raise RuntimeError(
                "Calibration YAML must contain a 3x3 'camera_matrix' node."
            )
        if dist is None:
            dist = np.zeros((1, 5), dtype=np.float64)

        K = np.asarray(K, dtype=np.float64)
        dist = np.asarray(dist, dtype=np.float64)
        print("[camera] loaded supplied calibration.")
        return K, dist, True

    sx = width / REFERENCE_WIDTH
    sy = height / REFERENCE_HEIGHT
    fx = REFERENCE_FX * sx
    fy = REFERENCE_FY * sy
    cx = width / 2.0
    cy = height / 2.0
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((1, 5), dtype=np.float64)
    print("[camera] WARNING: using approximate intrinsics; calibrate for accuracy.")
    return K, dist, False


def undistort_gray(gray, K, dist):
    """Undistort image if distortion coefficients are non-zero."""
    if dist is None or not np.any(np.abs(dist) > 1e-12):
        return gray
    return cv2.undistort(gray, K, dist)


def detect_features(gray, max_features=MAX_FEATURES, mask=None):
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_features,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
        useHarrisDetector=False,
        mask=mask,
    )
    if pts is None:
        return np.empty((0, 1, 2), dtype=np.float32)
    return pts.astype(np.float32)


def track_features(previous_gray, current_gray, previous_points):
    """
    Track points forward and backward. Keep only points that:
      - pass LK status/error in the forward direction,
      - pass LK status/error in the backward direction,
      - return close to their original pixel location.
    """
    if previous_points is None or len(previous_points) == 0:
        empty = np.empty((0, 1, 2), dtype=np.float32)
        return empty, empty

    next_points, status_f, error_f = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        None,
        winSize=LK_WINDOW,
        maxLevel=LK_PYRAMID_LEVELS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    if next_points is None or status_f is None or error_f is None:
        empty = np.empty((0, 1, 2), dtype=np.float32)
        return empty, empty

    back_points, status_b, error_b = cv2.calcOpticalFlowPyrLK(
        current_gray,
        previous_gray,
        next_points,
        None,
        winSize=LK_WINDOW,
        maxLevel=LK_PYRAMID_LEVELS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    if back_points is None or status_b is None or error_b is None:
        empty = np.empty((0, 1, 2), dtype=np.float32)
        return empty, empty

    status_f = status_f.reshape(-1).astype(bool)
    status_b = status_b.reshape(-1).astype(bool)
    error_f = error_f.reshape(-1)
    error_b = error_b.reshape(-1)

    original = previous_points.reshape(-1, 2)
    forward = next_points.reshape(-1, 2)
    backward = back_points.reshape(-1, 2)

    fb_error = np.linalg.norm(original - backward, axis=1)

    valid = (
        status_f
        & status_b
        & np.isfinite(error_f)
        & np.isfinite(error_b)
        & (error_f < LK_ERROR_MAX)
        & (error_b < LK_ERROR_MAX)
        & (fb_error < FB_MAX_ERROR_PX)
        & np.isfinite(forward).all(axis=1)
    )

    return (
        original[valid].reshape(-1, 1, 2).astype(np.float32),
        forward[valid].reshape(-1, 1, 2).astype(np.float32),
    )


def estimate_motion(previous_points, current_points, K):
    """
    Estimate relative pose from two matched point sets.

    Returns:
      R: rotation mapping previous-camera coordinates to current-camera coords
      t: translation direction from recoverPose (unit-scale ambiguity remains)
      inlier_mask: mask of pose inliers, aligned with input point arrays
      inlier_count: number of pose inliers
    """
    if previous_points is None or current_points is None:
        return None, None, None, 0
    if len(previous_points) < MIN_TRACKED_FEATURES:
        return None, None, None, 0

    p0 = previous_points.reshape(-1, 2)
    p1 = current_points.reshape(-1, 2)

    try:
        E, ransac_mask = cv2.findEssentialMat(
            p0,
            p1,
            cameraMatrix=K,
            method=cv2.RANSAC,
            prob=RANSAC_PROBABILITY,
            threshold=RANSAC_THRESHOLD_PX,
        )
    except cv2.error:
        return None, None, None, 0

    if E is None or ransac_mask is None:
        return None, None, None, 0

    # OpenCV can occasionally return multiple 3x3 essential matrices stacked.
    if E.shape[0] > 3 and E.shape[1] == 3:
        E = E[:3, :]
    elif E.shape[1] > 3 and E.shape[0] == 3:
        E = E[:, :3]

    if E.shape != (3, 3):
        return None, None, None, 0

    try:
        # Use the RANSAC mask when recovering pose, so pose selection is
        # consistent with the essential-matrix inlier set.
        inlier_count, R, t, pose_mask = cv2.recoverPose(
            E, p0, p1, cameraMatrix=K, mask=ransac_mask
        )
    except cv2.error:
        return None, None, None, 0

    if pose_mask is None or R is None or t is None:
        return None, None, None, 0

    pose_mask = pose_mask.reshape(-1).astype(bool)
    inlier_count = int(np.count_nonzero(pose_mask))

    if inlier_count < MIN_POSE_INLIERS:
        return None, None, pose_mask, inlier_count

    return R.astype(np.float64), t.reshape(3).astype(np.float64), pose_mask, inlier_count


def rotation_to_euler_degrees(R):
    """Return roll, pitch, yaw for the current accumulated rotation matrix."""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0

    return np.degrees([roll, pitch, yaw])


def reset_pose():
    # R_world_from_camera: orientation of the current camera in the initial
    # camera/world coordinate frame.
    position = np.zeros(3, dtype=np.float64)
    R_world_from_camera = np.eye(3, dtype=np.float64)
    trajectory = deque([(0.0, 0.0)], maxlen=TRAJECTORY_LENGTH)
    return position, R_world_from_camera, trajectory


def integrate_relative_pose(position, R_world_from_camera, R_prev_to_curr, t_prev_to_curr):
    """
    Integrate pose with the OpenCV recoverPose convention:
        X_curr = R_prev_to_curr * X_prev + t_prev_to_curr

    Camera-center displacement expressed in previous-camera coordinates is:
        delta_C_prev = -R_prev_to_curr.T @ t_prev_to_curr

    Convert it into the initial/world frame using the previous camera rotation.
    Translation direction is normalized because monocular scale is unknown.
    """
    t = np.asarray(t_prev_to_curr, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(t)
    if not np.isfinite(norm) or norm < 1e-9:
        return position, R_world_from_camera

    t_direction = t / norm
    camera_delta_previous = -R_prev_to_curr.T @ t_direction

    position = position + (
        R_world_from_camera @ camera_delta_previous * RELATIVE_STEP_SCALE
    )

    # Since R maps previous-camera coordinates to current-camera coordinates,
    # the camera orientation in world coordinates updates with R transpose.
    R_world_from_camera = R_world_from_camera @ R_prev_to_curr.T

    # Numerical cleanup: project the accumulated rotation back to SO(3).
    U, _, Vt = np.linalg.svd(R_world_from_camera)
    R_world_from_camera = U @ Vt
    if np.linalg.det(R_world_from_camera) < 0:
        U[:, -1] *= -1
        R_world_from_camera = U @ Vt

    return position, R_world_from_camera


def draw_tracking(frame, previous_points, current_points, inlier_mask=None):
    output = frame.copy()
    if current_points is None or len(current_points) == 0:
        return output

    p0 = previous_points.reshape(-1, 2) if previous_points is not None else None
    p1 = current_points.reshape(-1, 2)

    if inlier_mask is None or len(inlier_mask) != len(p1):
        inlier_mask = np.ones(len(p1), dtype=bool)

    drawn = 0
    for i in range(len(p1)):
        if drawn >= MAX_DRAW_FEATURES:
            break
        x2, y2 = np.round(p1[i]).astype(int)
        if inlier_mask[i]:
            cv2.circle(output, (x2, y2), 3, (40, 230, 40), -1)
            if p0 is not None:
                x1, y1 = np.round(p0[i]).astype(int)
                cv2.line(output, (x1, y1), (x2, y2), (40, 200, 40), 1)
        else:
            cv2.circle(output, (x2, y2), 2, (0, 180, 255), -1)
        drawn += 1

    return output


def draw_trajectory(position, trajectory, state):
    width, height = 420, 420
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cx, cy = width // 2, height // 2

    points = list(trajectory)
    if len(points) > 1:
        pixel_points = [
            (int(cx + x * DISPLAY_SCALE), int(cy - z * DISPLAY_SCALE))
            for x, z in points
        ]
        for a, b in zip(pixel_points[:-1], pixel_points[1:]):
            cv2.line(canvas, a, b, (230, 230, 230), 2)

    current = (
        int(cx + position[0] * DISPLAY_SCALE),
        int(cy - position[2] * DISPLAY_SCALE),
    )
    cv2.circle(canvas, (cx, cy), 4, (0, 200, 0), -1)
    cv2.circle(canvas, current, 6, (0, 0, 255), -1)
    cv2.putText(canvas, "RELATIVE X-Z PATH", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(canvas, f"State: {state}", (10, height - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, "arbitrary units", (10, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1)
    return canvas


def put_status(frame, lines):
    y = 26
    for text, color in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, color, 2, cv2.LINE_AA)
        y += 25


def main():
    args = parse_args()
    print("=" * 68)
    print("NAVIGEN — MONOCULAR VISUAL ODOMETRY")
    print("=" * 68)
    print("Method: Shi-Tomasi + Lucas-Kanade + Essential Matrix/RANSAC")
    print("Q/ESC: quit | R: reset pose | SPACE: pause/resume processing")
    print("Translation is relative/arbitrary scale, NOT metres.")

    cap = None
    try:
        cap, first_frame = open_camera(
            args.camera, args.width, args.height, args.fps, args.backend
        )
        height, width = first_frame.shape[:2]
        K, dist, calibrated = load_camera_model(
            args.calibration, width, height
        )

        first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        previous_gray = undistort_gray(first_gray, K, dist)
        previous_points = detect_features(previous_gray)

        position, R_world_from_camera, trajectory = reset_pose()

        state = "INITIALIZING"
        successful_frames = 0
        rejected_frames = 0
        total_frames = 0
        last_inliers = 0
        last_tracks = len(previous_points)
        paused = False

        fps = 0.0
        last_time = time.perf_counter()
        fps_smoothing = 0.9

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[camera] frame read failed; stopping.")
                break

            total_frames += 1
            frame_h, frame_w = frame.shape[:2]
            if frame_w != width or frame_h != height:
                # Rebuild fallback intrinsics if the camera changes resolution.
                width, height = frame_w, frame_h
                K, dist, calibrated = load_camera_model(
                    args.calibration, width, height
                )

            gray_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = undistort_gray(gray_raw, K, dist)

            prev_for_draw = np.empty((0, 1, 2), dtype=np.float32)
            curr_for_draw = np.empty((0, 1, 2), dtype=np.float32)
            pose_mask = None
            last_inliers = 0

            if not paused:
                previous_tracked, current_tracked = track_features(
                    previous_gray, gray, previous_points
                )
                last_tracks = len(current_tracked)

                R_rel, t_rel, pose_mask, inlier_count = estimate_motion(
                    previous_tracked, current_tracked, K
                )
                last_inliers = inlier_count
                prev_for_draw = previous_tracked
                curr_for_draw = current_tracked

                if R_rel is not None and t_rel is not None:
                    position, R_world_from_camera = integrate_relative_pose(
                        position, R_world_from_camera, R_rel, t_rel
                    )
                    trajectory.append((float(position[0]), float(position[2])))
                    state = "TRACKING"
                    successful_frames += 1
                else:
                    state = "LOW CONFIDENCE / REACQUIRING"
                    rejected_frames += 1

                # Re-detect if tracking is too sparse; otherwise carry the
                # surviving points forward into the next frame.
                if len(current_tracked) < REDETECT_BELOW:
                    previous_points = detect_features(gray)
                else:
                    previous_points = current_tracked.copy()

                previous_gray = gray

            now = time.perf_counter()
            dt = now - last_time
            last_time = now
            instant_fps = 1.0 / dt if dt > 1e-6 else 0.0
            fps = instant_fps if fps == 0.0 else (
                fps_smoothing * fps + (1.0 - fps_smoothing) * instant_fps
            )

            display = draw_tracking(frame, prev_for_draw, curr_for_draw, pose_mask)
            roll, pitch, yaw = rotation_to_euler_degrees(R_world_from_camera)

            intrinsics_label = "CALIBRATED" if calibrated else "APPROX K"
            lines = [
                (f"NAVIGEN VO | {state}", (50, 230, 50) if state == "TRACKING"
                 else (0, 190, 255)),
                (f"FPS: {fps:.1f} | Tracks: {last_tracks} | Pose inliers: {last_inliers}",
                 (255, 255, 255)),
                (f"Relative XYZ: {position[0]:+.2f}, {position[1]:+.2f}, {position[2]:+.2f}",
                 (255, 255, 255)),
                (f"Roll: {roll:+.1f}  Pitch: {pitch:+.1f}  Yaw: {yaw:+.1f} deg",
                 (255, 255, 255)),
                (f"Success: {successful_frames} | Rejected: {rejected_frames} | {intrinsics_label}",
                 (180, 220, 255)),
                ("Translation scale is arbitrary; position is NOT in metres.",
                 (0, 190, 255)),
            ]
            put_status(display, lines)

            if not args.no_display:
                cv2.imshow("NAVIGEN - Visual Odometry", display)
                cv2.imshow(
                    "NAVIGEN - Relative Trajectory",
                    draw_trajectory(position, trajectory, state),
                )

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                if key in (ord("r"), ord("R")):
                    position, R_world_from_camera, trajectory = reset_pose()
                    successful_frames = 0
                    rejected_frames = 0
                    state = "RESET"
                    # Refresh reference frame/features after reset.
                    previous_gray = gray
                    previous_points = detect_features(gray)
            else:
                # Keep the headless loop interruptible with Ctrl+C.
                if total_frames % 60 == 0:
                    print(
                        f"[VO] state={state}, fps={fps:.1f}, tracks={last_tracks}, "
                        f"inliers={last_inliers}, relative_position={position.round(3)}"
                    )

    except KeyboardInterrupt:
        print("\n[system] interrupted by user.")
    except Exception as exc:
        print(f"[ERROR] {exc}")
        raise
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("\n" + "=" * 68)
        print("NAVIGEN VISUAL ODOMETRY STOPPED")
        print("=" * 68)


if __name__ == "__main__":
    main()
