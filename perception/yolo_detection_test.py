from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not opened")
    exit()

ret, frame = cap.read()

if not ret:
    print("ERROR: Could not capture frame")
    exit()

results = model(frame, verbose=False)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        print(f"Detected: {class_name} | Confidence: {confidence:.2f}")

cap.release()
