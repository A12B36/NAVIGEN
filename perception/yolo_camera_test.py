import cv2
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera")
    exit()

# Force MJPEG
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Camera: {width}x{height}")
print("Starting YOLO performance test...")
print("Press Q to quit early.")

frame_count = 0
start_time = time.time()

while frame_count < 100:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read frame")
        break

    # YOLO inference
    results = model(frame, verbose=False)

    # Draw detections
    annotated_frame = results[0].plot()

    cv2.imshow("NAVIGEN - YOLO", annotated_frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

elapsed_time = time.time() - start_time

if elapsed_time > 0:
    actual_fps = frame_count / elapsed_time
else:
    actual_fps = 0

print()
print("===== NAVIGEN YOLO PERFORMANCE =====")
print(f"Frames processed: {frame_count}")
print(f"Total time: {elapsed_time:.2f} seconds")
print(f"End-to-end FPS: {actual_fps:.2f}")
print("=====================================")

cap.release()
cv2.destroyAllWindows()
