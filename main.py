from image_search import create_face_database,search_faces



'''
import os
import cv2
import numpy as np
from deepface import DeepFace

# Path to local images
IMAGE_DIR = "images"

# Dictionary to store embeddings
face_db = {}

# Process all images
for filename in os.listdir(IMAGE_DIR):
    if filename.endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(IMAGE_DIR, filename)
        try:
            embedding = DeepFace.represent(img_path, model_name="Facenet")
            face_db[filename] = embedding[0]['embedding']
        except:
            print(f"Skipping {filename}, no face detected.")

# Save database
np.savez("face_db.npz", **face_db)
'''
 