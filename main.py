import cv2
from ultralytics import YOLO

# Initialize people entered/exited counts
people_entered = 0
people_exited = 0

# Define horizontal count line y-coordinate
count_line_y = 300

# Open camera stream (change to your camera RTSP or device index)
cap = cv2.VideoCapture('rtsp://username:password@camera-ip/stream')

#EDIT URL LATER



# For USB camera, use cap = cv2.VideoCapture(0)

# Load YOLOv8 pretrained model
model = YOLO('yolov8n.pt')  # Nano model for speed, adjust if necessary

# Store tracked person IDs with last known centroid y-position
tracked_ids = {}
next_person_id = 0

def get_centroid(box):
    x1, y1, x2, y2 = map(int, box)
    return (x1 + x2) // 2, (y1 + y2) // 2

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    results = model(frame)

    current_centroids = []
    # Extract people bounding boxes and centroids
    for r in results:
        for box in r.boxes:
            if int(box.cls) == 0:  # Person class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = get_centroid((x1, y1, x2, y2))
                current_centroids.append((cx, cy, (x1, y1, x2, y2)))

    # Naive tracking: assign IDs based on proximity
    assigned_ids = {}
    for cx, cy, bbox in current_centroids:
        assigned = False
        for person_id, last_cy in list(tracked_ids.items()):
            if abs(cy - last_cy) < 50:  # Threshold for considering same person
                assigned_ids[person_id] = (cx, cy)
                tracked_ids.pop(person_id)
                assigned = True
                # Count logic
                if last_cy < count_line_y <= cy:
                    people_entered += 1
                    print(f"Person {person_id} entered. Total entered: {people_entered}")
                elif last_cy > count_line_y >= cy:
                    people_exited += 1
                    print(f"Person {person_id} exited. Total exited: {people_exited}")
                break
        if not assigned:
            assigned_ids[next_person_id] = (cx, cy)
            next_person_id += 1

    # Update tracked ids
    tracked_ids = assigned_ids

    # Draw bounding boxes and count line
    for person_id, (cx, cy) in tracked_ids.items():
        cv2.putText(frame, f"ID {person_id}", (cx - 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    cv2.line(frame, (0, count_line_y), (frame.shape[1], count_line_y), (0, 0, 255), 2)
    cv2.putText(frame, f"Entered: {people_entered}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Exited: {people_exited}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('People Counting', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
