import cv2
import os
import uuid
import mediapipe as mp

# Path to input video
VIDEO_PATH = r"C:\Users\Hp\Downloads\reidentify\persons.mp4"
OUTPUT_DIR = "extracted_faces"

# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize MediaPipe face detector
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(VIDEO_PATH)

face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6)

frame_count = 0
saved_count = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1
    # Skip every few frames to reduce redundancy
    if frame_count % 5 != 0:
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            # Crop face safely
            x1, y1 = max(0, x1), max(0, y1)
            face_img = frame[y1:y2, x1:x2]

            if face_img.size == 0:
                continue

            filename = os.path.join(OUTPUT_DIR, f"face_{uuid.uuid4().hex[:8]}.jpg")
            cv2.imwrite(filename, face_img)
            saved_count += 1

print(f"[INFO] Total faces saved: {saved_count}")
cap.release()
