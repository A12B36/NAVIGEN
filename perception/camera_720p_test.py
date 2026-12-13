import cv2
import time

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera")
    exit()

# Force MJPEG format
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

# Set resolution and FPS
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Read back the actual camera settings
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_setting = cap.get(cv2.CAP_PROP_FPS)

print(f"Resolution: {width}x{height}")
print(f"Camera FPS setting: {fps_setting}")

# Measure actual FPS
frames = 0
start = time.time()

while frames < 100:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame capture failed")
        break

    frames += 1

elapsed = time.time() - start

if elapsed > 0:
    actual_fps = frames / elapsed
else:
    actual_fps = 0

print(f"Frames captured: {frames}")
print(f"Actual FPS: {actual_fps:.2f}")

cap.release()
