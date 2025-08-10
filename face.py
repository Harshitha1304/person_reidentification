from deepface import DeepFace
import cv2
import os

# === Step 1: Setup ===
video_path = r"C:\Users\Hp\Downloads\reidentify\persons.mp4"  # path to the same or different video
database_path =  r"C:\Users\Hp\Downloads\reidentify\captured_faces"  # path where face folders were saved

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Open video
cap = cv2.VideoCapture(video_path)

print("🔍 Starting recognition...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale and detect faces
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        face_crop = frame[y:y+h, x:x+w]

        # DeepFace Recognition
        try:
            result = DeepFace.find(img_path=face_crop, db_path=database_path, enforce_detection=False, silent=True)

            if len(result) > 0 and not result[0].empty:
                matched_identity = result[0].iloc[0]['identity']
                label = os.path.basename(os.path.dirname(matched_identity))
            else:
                label = "Unknown"
        except:
            label = "Unknown"

        # Draw bounding box and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Face Recognition - Press 'q' to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
