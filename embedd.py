import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine

# Load saved embeddings
data = np.load("face_db.npz")
face_db = {k: data[k] for k in data.files}

query_image_path = "./images/image_1.jpg"

try:
    # Step 1: Extract all faces from the query image
    faces = DeepFace.extract_faces(img_path=query_image_path, detector_backend='opencv')  
    # detector_backend can be "opencv", "ssd", "mtcnn", "dlib", etc.

    print(f"Detected {len(faces)} face(s) in query image.")

    matches = []

    # Step 2: For each detected face, get embedding and compare with DB
    for i, face_dict in enumerate(faces):
        face_img = face_dict['face']  # Cropped face image as numpy array
        
        # Get embedding of this face
        embedding = DeepFace.represent(face_img, model_name="Facenet",enforce_detection=False
)[0]['embedding']

        # Compare with each stored embedding in DB
        for filename, stored_embedding in face_db.items():
            score = cosine(embedding, stored_embedding)
            if score < 0.4:  # threshold for match
                matches.append((filename, score, i))

    # Sort matches by score (best first)
    matches.sort(key=lambda x: x[1])

    if matches:
        print("\nMatches found:")
        for filename, score, face_index in matches:
            confidence = 1 - score
            print(f"Face {face_index} matches {filename} (cosine distance: {score:.4f}, confidence: {confidence:.2f})")
    else:
        print("No matches found.")

except Exception as e:
    print("Error:", e)
