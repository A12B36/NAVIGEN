#!/usr/bin/env python3
"""
NAVIGEN Local Costmap V3
------------------------
Laptop-camera local perception/planning prototype.

Features:
- Live BGR camera input
- Ground-focused ROI
- Heuristic traversability costmap (colored, not only black/white)
- Optional MiDaS relative-depth inference
- Seven candidate corridors and a weighted path cost
- Temporal smoothing of the selected corridor
- Debug windows and readable status overlay

Important:
This is a research/demo prototype, NOT a safety-certified obstacle detector.
It does not publish ROS 2 messages or command motors. Keep motors disconnected
while validating the output. Monocular depth is relative, not metric distance.
"""

import time
import argparse
from collections import deque

import cv2
import numpy as np

# --------------------------- Configuration ---------------------------

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
REQUESTED_FPS = 30

ROI_START_FRACTION = 0.42       # analyze the lower part of the image
PATH_POSITIONS = [-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75]
PATH_HALF_WIDTH_FRACTION = 0.075
MIN_TRAVERSABLE_RATIO = 0.48     # stricter than the previous 0.35
SMOOTHING_ALPHA = 0.35           # lower = smoother, but slower to react

# Cost weights. These are starting values to tune in your environment.
WEIGHT_BLOCKED = 3.0
WEIGHT_DEPTH_RISK = 1.0
WEIGHT_SIDE = 0.20
WEIGHT_DIRECTION_CHANGE = 0.35

# HSV-based appearance heuristic; not semantic ground segmentation.
MIN_VALUE = 35
MAX_VALUE = 248
MAX_SATURATION = 190
MORPH_KERNEL_SIZE = 5

# MiDaS is optional. Use --no-depth to disable it or if model loading fails.
ENABLE_DEPTH_BY_DEFAULT = True
DEPTH_EVERY_N_FRAMES = 2  # run depth every N frames on CPU, reuse recent map


def parse_args():
    parser = argparse.ArgumentParser(description="NAVIGEN Local Costmap V3")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX,
                        help="OpenCV camera index (default: 0)")
    parser.add_argument("--width", type=int, default=FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=FRAME_HEIGHT)
    parser.add_argument("--no-depth", action="store_true",
                        help="Disable MiDaS; use appearance-based costmap only")
    parser.add_argument("--depth-every", type=int, default=DEPTH_EVERY_N_FRAMES,
                        help="Run MiDaS once every N frames (default: 2)")
    return parser.parse_args()


def load_midas(enabled):
    """Load MiDaS if requested; return (model, transform, device), or Nones."""
    if not enabled:
        print("Depth estimation disabled. Using appearance-only costmap.")
        return None, None, None

    try:
        import torch
        print("Loading MiDaS_small depth model...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Depth device:", device)
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        model.to(device)
        model.eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        transform = transforms.small_transform
        print("MiDaS loaded.")
        if device.type == "cpu":
            print("NOTE: CPU depth inference can be slow. Use --no-depth if FPS is too low.")
        return (model, transform, device), torch
    except Exception as exc:
        print("\nWARNING: MiDaS could not be loaded:")
        print(" ", repr(exc))
        print("Continuing without depth. Install missing dependencies or run with --no-depth.")
        return None, None


def estimate_relative_depth(frame_bgr, model_bundle, torch_module):
    """Return normalized relative-depth map in [0,1], or None on inference error."""
    if model_bundle is None:
        return None
    model, transform, device = model_bundle
    try:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        batch = transform(rgb).to(device)
        with torch_module.no_grad():
            prediction = model(batch)
            prediction = torch_module.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame_bgr.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth = prediction.detach().float().cpu().numpy()
        if not np.isfinite(depth).all():
            return None
        lo, hi = np.percentile(depth, 2), np.percentile(depth, 98)
        if hi - lo < 1e-6:
            return np.zeros(frame_bgr.shape[:2], dtype=np.float32)
        depth = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
        return depth.astype(np.float32)
    except Exception as exc:
        print("Depth inference warning:", repr(exc))
        return None


def appearance_traversability(roi_bgr):
    """
    Make a soft heuristic traversability score in [0,1].
    This does not know object classes; it only uses color/brightness.
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)

    valid = (
        (value >= MIN_VALUE)
        & (value <= MAX_VALUE)
        & (saturation <= MAX_SATURATION)
    ).astype(np.uint8)

    k = max(3, MORPH_KERNEL_SIZE | 1)
    kernel = np.ones((k, k), np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, kernel)
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, kernel)

    # Soft confidence: valid pixels are 1, invalid pixels are 0.
    return valid.astype(np.float32)


def build_costmap(roi_bgr, relative_depth):
    """
    Build per-pixel risk in [0,1].
    Lower risk is preferred. Depth is used conservatively as a weak cue only:
    because MiDaS output direction can vary by model, this code does NOT infer
    'near' directly from normalized values. Instead it uses local depth contrast
    as a structure/uncertainty penalty. Validate/tune before any real robot use.
    """
    traversable = appearance_traversability(roi_bgr)
    risk = 1.0 - traversable

    if relative_depth is not None:
        depth_roi = relative_depth[int(relative_depth.shape[0] * ROI_START_FRACTION):, :]
        if depth_roi.shape[:2] != traversable.shape[:2]:
            depth_roi = cv2.resize(
                depth_roi, (traversable.shape[1], traversable.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )
        # Local depth gradients indicate boundaries/structure, not guaranteed obstacles.
        gx = cv2.Sobel(depth_roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(depth_roi, cv2.CV_32F, 0, 1, ksize=3)
        edge = cv2.magnitude(gx, gy)
        edge_scale = float(np.percentile(edge, 95))
        if edge_scale > 1e-6:
            edge = np.clip(edge / edge_scale, 0.0, 1.0)
            risk = np.clip(risk + 0.20 * edge, 0.0, 1.0)

    # Slightly blur to reduce isolated pixel noise while retaining boundaries.
    risk = cv2.GaussianBlur(risk, (5, 5), 0)
    traversable_soft = np.clip(1.0 - risk, 0.0, 1.0)
    return traversable_soft, risk


def score_corridor(traversability, risk_map, x_center, previous_position,
                   depth_roi=None):
    h, w = traversability.shape
    half = max(8, int(w * PATH_HALF_WIDTH_FRACTION))
    x1, x2 = max(0, x_center - half), min(w, x_center + half)
    if x2 <= x1:
        return 1e6, 0.0, 1.0

    trav = float(np.mean(traversability[:, x1:x2]))
    risk = float(np.mean(risk_map[:, x1:x2]))

    pos = ((x_center - (w / 2.0)) / (w / 2.0))
    side_penalty = abs(pos)
    change_penalty = abs(pos - previous_position) if previous_position is not None else 0.0

    cost = (
        WEIGHT_BLOCKED * (1.0 - trav)
        + WEIGHT_DEPTH_RISK * risk
        + WEIGHT_SIDE * side_penalty
        + WEIGHT_DIRECTION_CHANGE * change_penalty
    )
    return float(cost), trav, risk


def colorize_costmap(risk_map):
    """Return a color heatmap: green=lower heuristic risk, red=higher risk."""
    gray = np.uint8(np.clip(risk_map, 0.0, 1.0) * 255)
    heat = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    return heat


def draw_candidate(frame, x, y_top, y_bottom, cost, trav, selected):
    color = (0, 255, 0) if selected else (230, 230, 230)
    thickness = 4 if selected else 1
    cv2.line(frame, (x, y_bottom), (x, y_top), color, thickness, cv2.LINE_AA)
    label = f"C:{cost:.2f} T:{trav * 100:.0f}%"
    label_x = min(max(4, x - 65), frame.shape[1] - 155)
    cv2.putText(frame, label, (label_x, max(18, y_top - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def main():
    args = parse_args()
    print("\n==============================================")
    print(" NAVIGEN - LOCAL COSTMAP V3")
    print("==============================================")
    print("Camera:", args.camera, "| Resolution:", f"{args.width}x{args.height}")

    depth_result = load_midas(ENABLE_DEPTH_BY_DEFAULT and not args.no_depth)
    if depth_result[0] is None:
        model_bundle, torch_module = None, None
    else:
        model_bundle, torch_module = depth_result

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, REQUESTED_FPS)

    if not cap.isOpened():
        cap.release()
        raise SystemExit(
            f"ERROR: Could not open camera index {args.camera}. "
            "Try --camera 1 or close apps using the webcam."
        )

    print("Camera opened. Press Q or ESC to quit.")
    print("Windows: live planner, colored costmap, optional depth map.")
    print("Safety: this program only visualizes a recommendation; it does not control motors.\n")

    cached_depth = None
    frame_idx = 0
    start = time.time()
    fps_ema = 0.0
    last_tick = time.time()
    previous_position = 0.0
    smoothed_position = 0.0
    position_history = deque(maxlen=5)
    last_status = "INITIALIZING"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("ERROR: Camera frame read failed.")
                break

            frame_idx += 1
            frame = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            roi_y = int(h * ROI_START_FRACTION)
            roi = frame[roi_y:, :]

            if model_bundle is not None and (
                cached_depth is None or frame_idx % max(1, args.depth_every) == 0
            ):
                cached_depth = estimate_relative_depth(frame, model_bundle, torch_module)

            traversability, risk_map = build_costmap(roi, cached_depth)

            results = []
            roi_h, roi_w = traversability.shape
            for pos in PATH_POSITIONS:
                x = int((pos + 1.0) * 0.5 * roi_w)
                cost, trav, risk = score_corridor(
                    traversability, risk_map, x, previous_position
                )
                results.append({
                    "position": pos, "x": x, "cost": cost,
                    "trav": trav, "risk": risk
                })

            results.sort(key=lambda r: r["cost"])
            best = results[0]

            if best["trav"] < MIN_TRAVERSABLE_RATIO:
                status = "STOP - LOW CONFIDENCE"
                target_x = w // 2
                selected_pos = 0.0
            else:
                selected_pos = float(best["position"])
                position_history.append(selected_pos)
                stable_target = float(np.median(position_history))
                smoothed_position = (
                    SMOOTHING_ALPHA * stable_target
                    + (1.0 - SMOOTHING_ALPHA) * smoothed_position
                )
                target_x = int((smoothed_position + 1.0) * 0.5 * w)
                if smoothed_position < -0.15:
                    status = "LEFT BIAS"
                elif smoothed_position > 0.15:
                    status = "RIGHT BIAS"
                else:
                    status = "CENTER BIAS"
                previous_position = smoothed_position

            last_status = status
            y_top = roi_y + int((h - roi_y) * 0.08)
            y_bottom = h - 12
            for r in results:
                draw_candidate(
                    frame, r["x"], y_top, y_bottom, r["cost"], r["trav"],
                    selected=(abs(r["x"] - target_x) < max(10, int(w * 0.025))
                              and status != "STOP - LOW CONFIDENCE")
                )

            # ROI boundary and target marker
            cv2.line(frame, (0, roi_y), (w - 1, roi_y), (255, 255, 255), 2)
            marker_color = (0, 0, 255) if status.startswith("STOP") else (0, 255, 0)
            cv2.circle(frame, (target_x, h - 30), 11, marker_color, -1, cv2.LINE_AA)

            now = time.time()
            dt = max(1e-6, now - last_tick)
            instantaneous_fps = 1.0 / dt
            fps_ema = instantaneous_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * instantaneous_fps
            last_tick = now

            depth_label = "MiDaS: ON" if cached_depth is not None else "MiDaS: OFF"
            cv2.rectangle(frame, (10, 10), (470, 164), (20, 20, 20), -1)
            lines = [
                f"NAVIGATION: {status}",
                f"BEST COST: {best['cost']:.2f}   TRAV: {best['trav'] * 100:.1f}%",
                f"HEURISTIC RISK: {best['risk']:.2f}   {depth_label}",
                f"FPS: {fps_ema:.1f}   Candidate: {best['position']:+.2f}",
            ]
            for i, line in enumerate(lines):
                color = (0, 220, 255) if i == 0 and status.startswith("STOP") else (255, 255, 255)
                cv2.putText(frame, line, (22, 39 + i * 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

            # Color costmap visualization (not a black/white-only mask).
            costmap_display = colorize_costmap(risk_map)
            # Mark candidate corridors on the costmap for easier interpretation.
            for r in results:
                cv2.line(costmap_display, (r["x"], 0), (r["x"], roi_h - 1),
                         (0, 255, 0) if r["x"] == best["x"] else (255, 255, 255), 1)
            cv2.putText(costmap_display, "HEURISTIC RISK: blue/green lower, yellow/red higher",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("NAVIGEN V3 - Local Planner", frame)
            cv2.imshow("NAVIGEN V3 - Colored Costmap", costmap_display)

            if cached_depth is not None:
                depth_vis = np.uint8(np.clip(cached_depth, 0, 1) * 255)
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
                cv2.imshow("NAVIGEN V3 - Relative Depth (not meters)", depth_vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        elapsed = max(1e-6, time.time() - start)
        print("\n==============================================")
        print(" NAVIGEN - LOCAL COSTMAP V3 STOPPED")
        print("==============================================")
        print(f"Processed frames: {frame_idx}")
        print(f"Average FPS: {frame_idx / elapsed:.2f}")
        print("Last state:", last_status)
        print("No motor commands were sent.")


if __name__ == "__main__":
    main()
