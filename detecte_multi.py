import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine

# Load saved embeddings from face_db.npz
data = np.load("face_db.npz")
face_db = {k: data[k] for k in data.files}

# Path to the query image
query_image_path = "./images/image_1.jpg"

try:
    # Get embedding of the query image
    query_embedding = DeepFace.represent(query_image_path, model_name="Facenet")[0]['embedding']

    # List to hold all matches within threshold
    matches = []

    # Compare query embedding with each stored one
    for filename, stored_embedding in face_db.items():
        score = cosine(query_embedding, stored_embedding)
        if score < 0.4:  # Threshold for "same person" match
            matches.append((filename, score))

    # Sort matches by similarity (lower score = more similar)
    matches.sort(key=lambda x: x[1])

    # Output results
    if matches:
        print("\n✅ Matches found:")
        for fname, score in matches:
            confidence = 1 - score
            print(f"- {fname} (cosine distance: {score:.4f}, confidence: {confidence:.2f})")
    else:
        print("\n❌ No matches found.")

except Exception as e:
    print("Error processing query image:", e)
