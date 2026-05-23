from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Webcam resolution
cap.set(3, 1280)
cap.set(4, 720)

while True:

    success, frame = cap.read()

    if not success:
        print("Camera not working")
        break

    # Run object detection
    results = model(frame)

    # Scene understanding logic
    detected_objects = []

    for box in results[0].boxes:

        cls = int(box.cls[0])
        label = model.names[cls]

        detected_objects.append(label)

        # Human detection
        if label == "person":
            print("Human detected in scene")

        # Workspace detection
        elif label == "laptop":
            print("Workspace environment detected")

        # Indoor environment
        elif label == "chair":
            print("Indoor environment detected")

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Display object count
    cv2.putText(
        annotated_frame,
        f"Objects Detected: {len(detected_objects)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show live webcam output
    cv2.imshow("DetectIQ - Object Detection & Scene Understanding", annotated_frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()