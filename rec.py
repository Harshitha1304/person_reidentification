import cv2
import pickle
import numpy as np
from deepface import DeepFace
import mediapipe as mp
from scipy.spatial.distance import cosine

# CONFIG
VIDEO_PATH = r"C:\Users\Hp\Downloads\reidentify\persons.mp4"  # <-- Use your test video name
EMBEDDING_FILE = r"C:\Users\Hp\Downloads\reidentify\person_embeddings.pkl"
THRESHOLD = 0.6  # smaller = stricter matching

# Load known person embeddings
with open(EMBEDDING_FILE, "rb") as f:
    known_embeddings = pickle.load(f)

# Initialize Mediapipe face detector
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6)

# Start video
cap = cv2.VideoCapture(VIDEO_PATH)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            # Safely crop the face
            x1, y1 = max(0, x1), max(0, y1)
            face_img = frame[y1:y2, x1:x2]

            # Skip if face crop is invalid
            if face_img.size == 0:
                continue

            # Generate embedding for detected face
            try:
                embedding = DeepFace.represent(face_img, model_name='Facenet')[0]["embedding"]
            except Exception as e:
                continue

            # Compare with known persons
            name = "Unknown"
            min_dist = 1.0

            for person_name, person_embeds in known_embeddings.items():
                for ref_embed in person_embeds:
                    dist = cosine(embedding, ref_embed)
                    if dist < THRESHOLD and dist < min_dist:
                        name = person_name
                        min_dist = dist

            # Draw results
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
