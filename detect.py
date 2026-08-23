import cv2
from ultralytics import YOLO

# Open webcam
camera = cv2.VideoCapture("track_413.mp4")

# Filters class
target_class = [0, 2]

# Defining model
model = YOLO("yolov8s.pt")

while True:
    # Read frame
    ret, frame = camera.read()

    if not ret:
        break

    # Result with filtered class and confidence
    result = model(frame, classes = target_class, conf = 0.5)
    annotated = result[0].plot()

    # Display webcam
    cv2.imshow("Webcam", annotated)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
camera.release()
cv2.destroyAllWindows()