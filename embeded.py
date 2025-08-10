import os
import pickle
from deepface import DeepFace
from tqdm import tqdm

CLUSTERED_DIR = r"C:\Users\Hp\Downloads\reidentify\clustered_faces"
OUTPUT_FILE = "person_embeddings.pkl"

person_embeddings = {}

print("[INFO] Generating and saving embeddings per person...")

# Go through each labeled folder
for person_name in os.listdir(CLUSTERED_DIR):
    person_path = os.path.join(CLUSTERED_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    embeddings = []
    for img_file in tqdm(os.listdir(person_path), desc=f"Processing {person_name}"):
        img_path = os.path.join(person_path, img_file)
        try:
            embedding = DeepFace.represent(img_path=img_path, model_name='Facenet')[0]["embedding"]
            embeddings.append(embedding)
        except Exception as e:
            print(f"Skipping {img_path}: {e}")

    if embeddings:
        person_embeddings[person_name] = embeddings

# Save to file
with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(person_embeddings, f)

print(f"[INFO] Saved embeddings for {len(person_embeddings)} persons to '{OUTPUT_FILE}'")
