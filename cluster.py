import os
from deepface import DeepFace
from sklearn.cluster import DBSCAN
import numpy as np
from PIL import Image
import shutil
from tqdm import tqdm

INPUT_DIR = r"C:\Users\Hp\Downloads\reidentify\extracted_faces"
CLUSTER_DIR = "clustered_faces"
os.makedirs(CLUSTER_DIR, exist_ok=True)

# 1. Get all face image paths
image_paths = [os.path.join(INPUT_DIR, img) for img in os.listdir(INPUT_DIR) if img.endswith(".jpg")]

# 2. Generate embeddings
embeddings = []
valid_images = []

print("[INFO] Generating embeddings for each face image...")
for img_path in tqdm(image_paths):
    try:
        embedding = DeepFace.represent(img_path=img_path, model_name='Facenet')[0]["embedding"]
        embeddings.append(embedding)
        valid_images.append(img_path)
    except Exception as e:
        print(f"Skipping {img_path}: {e}")

embeddings = np.array(embeddings)

# 3. Cluster using DBSCAN
print("[INFO] Clustering faces...")
clustering = DBSCAN(eps=10, min_samples=2, metric='euclidean')
labels = clustering.fit_predict(embeddings)

# 4. Group images by cluster
for label, img_path in zip(labels, valid_images):
    cluster_folder = os.path.join(CLUSTER_DIR, f"cluster_{label}")
    os.makedirs(cluster_folder, exist_ok=True)
    shutil.copy(img_path, os.path.join(cluster_folder, os.path.basename(img_path)))

print(f"[INFO] Done! Faces grouped into folders in '{CLUSTER_DIR}'")
