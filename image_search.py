import os
import cv2
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
IMAGE_DIR = "images"
DB_PATH = "face_db.npz"
MODEL_NAME = "Facenet"
SIMILARITY_THRESHOLD = 0.4  # Cosine distance threshold for matching

def create_face_database(image_dir: str, db_path: str) -> dict:
    """Create and save face embeddings from images in the specified directory."""
    face_db = {}
    Path(image_dir).mkdir(exist_ok=True)
    
    if not os.listdir(image_dir):
        logger.error(f"No images found in {image_dir}")
        return face_db
    
    for filename in os.listdir(image_dir):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(image_dir, filename)
            try:
                # Get all face embeddings from the image
                embeddings = DeepFace.represent(
                    img_path=img_path,
                    model_name=MODEL_NAME,
                    detector_backend='opencv',
                    enforce_detection=False
                )
                
                if embeddings:
                    for idx, embedding in enumerate(embeddings):
                        # Store each face embedding with a unique key
                        face_key = f"{filename}_face{idx}"
                        face_db[face_key] = {
                            'embedding': embedding['embedding'],
                            'facial_area': embedding.get('facial_area', {}),
                            'filename': filename
                        }
                    logger.info(f"Processed {filename}: {len(embeddings)} face(s) detected")
                else:
                    logger.warning(f"No faces detected in {filename}")
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
    
    # Save database
    if face_db:
        try:
            np.savez(db_path, **{k: v['embedding'] for k, v in face_db.items()})
            # Save metadata separately
            np.savez(db_path + '_meta', **{k: v for k, v in face_db.items()})
            logger.info(f"Face database saved to {db_path}")
        except Exception as e:
            logger.error(f"Error saving database: {str(e)}")
    else:
        logger.warning("No embeddings to save. Database creation skipped.")
    
    return face_db

def search_faces(query_image_path: str, db_path: str, threshold: float = SIMILARITY_THRESHOLD) -> list:
    """Search for faces in the query image against the face database."""
    # Check if database files exist
    if not (os.path.exists(db_path) and os.path.exists(db_path + '_meta.npz')):
        logger.error(f"Database files {db_path} or {db_path}_meta not found. Please run create_face_database first.")
        return []
    
    # Check if query image exists
    if not os.path.exists(query_image_path):
        logger.error(f"Query image {query_image_path} not found.")
        return []
    
    try:
        # Load saved embeddings and metadata
        data = np.load(db_path)
        meta = np.load(db_path + '_meta.npz', allow_pickle=True)
        face_db = {k: {'embedding': data[k], 'metadata': meta[k].item()} for k in data.files}
        
        # Get embeddings for all faces in the query image
        query_embeddings = DeepFace.represent(
            img_path=query_image_path,
            model_name=MODEL_NAME,
            detector_backend='opencv',
            enforce_detection=False
        )
        
        if not query_embeddings:
            logger.warning("No faces detected in query image")
            return []
        
        matches = []
        for q_idx, query_embedding in enumerate(query_embeddings):
            query_vec = query_embedding['embedding']
            for db_key, db_data in face_db.items():
                stored_vec = db_data['embedding']
                score = cosine(query_vec, stored_vec)
                if score < threshold:
                    matches.append({
                        'query_face': q_idx,
                        'db_key': db_key,
                        'filename': db_data['metadata']['filename'],
                        'score': score,
                        'confidence': 1 - score,
                        'facial_area': db_data['metadata'].get('facial_area', {})
                    })
        
        # Sort matches by similarity (lower score = more similar)
        matches.sort(key=lambda x: x['score'])
        
        return matches
    
    except Exception as e:
        logger.error(f"Error processing query image {query_image_path}: {str(e)}")
        return []

def main():
    """Main function to create database and perform search."""
    # Create or update face database if it doesn't exist
    if not (os.path.exists(DB_PATH) and os.path.exists(DB_PATH + '_meta.npz')):
        logger.info("Creating face database...")
        face_db = create_face_database(IMAGE_DIR, DB_PATH)
        if not face_db:
            logger.error("Failed to create face database. Exiting.")
            return
    
    # Example query
    query_image_path = "./images/image_4.jpg"
    logger.info(f"Searching for faces in {query_image_path}")
    
    matches = search_faces(query_image_path, DB_PATH)
    
    if matches:
        logger.info("\n✅ Matches found:")
        for match in matches:
            logger.info(f"- {match['filename']} (face {match['db_key']}) "
                       f"(cosine distance: {match['score']:.4f}, "
                       f"confidence: {match['confidence']:.2f})")
    else:
        logger.info("\n❌ No matches found.")

if __name__ == "__main__":
    main()