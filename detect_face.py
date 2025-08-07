import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine

# Load the saved face database
data = np.load("face_db.npz")
face_db = {k: data[k] for k in data.files}

# Path to the query image
query_image_path = "./images/image_19.jpg"

try:
    # Get embedding of the query image
    query_embedding = DeepFace.represent(query_image_path, model_name="Facenet")[0]['embedding']

    # Initialize best match
    best_match = None
    best_score = float("inf")  # Lower cosine distance = more similar

    # Compare with stored embeddings
    for filename, stored_embedding in face_db.items():
        score = cosine(query_embedding, stored_embedding)
        print(f"Compared with {filename}, cosine distance: {score:.4f}")
        if score < best_score:
            best_score = score
            best_match = filename

    # Set a threshold for matching (typical threshold: 0.4 for cosine with FaceNet)
    if best_score < 0.4:
        print(f"\n✅ Match found: {best_match} (cosine distance: {best_score:.4f})")
        confidence = 1 - best_score
        print(f"Match: {best_match}, Confidence: {confidence:.2f}")
    else:
        print(f"\n❌ No good match found (best cosine distance: {best_score:.4f})")

except Exception as e:
    print("Error processing query image:", e)
