import os
import cv2
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine, euclidean
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import dlib

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
IMAGE_DIR = "images"
DB_PATH = "face_db.npz"
MODEL_NAME = "ArcFace"  # Use ArcFace for better accuracy
SIMILARITY_THRESHOLD = 0.35  # Adjusted for ArcFace
MIN_FACE_SIZE = 50  # Minimum face width/height in pixels
MIN_CONFIDENCE = 0.9  # Minimum detection confidence

# Initialize dlib for face alignment
predictor_path = "shape_predictor_68_face_landmarks.dat"  # Download from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path) if os.path.exists(predictor_path) else None

def align_face(image: np.ndarray, facial_area: dict) -> np.ndarray:
    """Align face based on facial landmarks using dlib."""
    if predictor is None:
        logger.warning("dlib predictor not available, skipping alignment")
        return image

    try:
        x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
        rect = dlib.rectangle(x, y, x + w, y + h)
        shape = predictor(image, rect)
        # Simple alignment: rotate based on eye positions
        left_eye = np.mean([(shape.part(i).x, shape.part(i).y) for i in range(36, 42)], axis=0)
        right_eye = np.mean([(shape.part(i).x, shape.part(i).y) for i in range(42, 48)], axis=0)
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX)) - 180
        center = (x + w // 2, y + h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
        return aligned
    except Exception as e:
        logger.error(f"Error aligning face: {str(e)}")
        return image

def preprocess_image(img_path: str) -> np.ndarray:
    """Preprocess image for better face detection."""
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError("Failed to load image")
        # Convert to grayscale for detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Normalize contrast
        gray = cv2.equalizeHist(gray)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Resize to standard size
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        return img
    except Exception as e:
        logger.error(f"Error preprocessing {img_path}: {str(e)}")
        return None

def process_image_for_db(filename: str, image_dir: str) -> tuple:
    """Process a single image for database creation (used in parallel)."""
    if not filename.lower().endswith(('.jpg', '.png', '.jpeg')):
        return None
    img_path = os.path.join(image_dir, filename)
    try:
        img = preprocess_image(img_path)
        if img is None:
            return None
        embeddings = DeepFace.represent(
            img_path=img,
            model_name=MODEL_NAME,
            detector_backend='retinaface',  # More accurate detector
            enforce_detection=False
        )
        results = []
        for idx, embedding in enumerate(embeddings):
            if embedding.get('confidence', 0) < MIN_CONFIDENCE:
                logger.warning(f"Low confidence face in {filename}, skipping")
                continue
            if embedding['facial_area']['w'] < MIN_FACE_SIZE or embedding['facial_area']['h'] < MIN_FACE_SIZE:
                logger.warning(f"Face too small in {filename}, skipping")
                continue
            aligned_img = align_face(img, embedding['facial_area'])
            # Recompute embedding on aligned image
            aligned_embedding = DeepFace.represent(
                img_path=aligned_img,
                model_name=MODEL_NAME,
                detector_backend='retinaface',
                enforce_detection=False
            )
            if aligned_embedding:
                results.append((f"{filename}_face{idx}", {
                    'embedding': aligned_embedding[0]['embedding'],
                    'facial_area': embedding['facial_area'],
                    'filename': filename
                }))
        return results
    except Exception as e:
        logger.error(f"Error processing {filename}: {str(e)}")
        return None

def create_face_database(image_dir: str, db_path: str) -> dict:
    """Create and save face embeddings from images in the specified directory."""
    face_db = {}
    Path(image_dir).mkdir(exist_ok=True)
    
    if not os.listdir(image_dir):
        logger.error(f"No images found in {image_dir}")
        return face_db
    
    # Parallel processing for faster database creation
    with ProcessPoolExecutor() as executor:
        results = executor.map(lambda f: process_image_for_db(f, image_dir), os.listdir(image_dir))
    
    for result in results:
        if result:
            for face_key, data in result:
                face_db[face_key] = data
                logger.info(f"Processed {data['filename']}: face {face_key} added")
    
    # Save database
    if face_db:
        try:
            np.savez(db_path, **{k: v['embedding'] for k, v in face_db.items()})
            np.savez(db_path + '_meta', **{k: v for k, v in face_db.items()})
            logger.info(f"Face database saved to {db_path}")
        except Exception as e:
            logger.error(f"Error saving database: {str(e)}")
    else:
        logger.warning("No embeddings to save. Database creation skipped.")
    
    return face_db

def search_faces(query_image_path: str, db_path: str, threshold: float = SIMILARITY_THRESHOLD) -> list:
    """Search for faces in the query image against the face database."""
    if not (os.path.exists(db_path) and os.path.exists(db_path + '_meta')):
        logger.error(f"Database files {db_path} or {db_path}_meta not found. Please run create_face_database first.")
        return []
    
    if not os.path.exists(query_image_path):
        logger.error(f"Query image {query_image_path} not found.")
        return []
    
    try:
        # Load database
        data = np.load(db_path)
        meta = np.load(db_path + '_meta.npz', allow_pickle=True)
        face_db = {k: {'embedding': data[k], 'metadata': meta[k].item()} for k in data.files}
        
        # Preprocess and align query image
        query_img = preprocess_image(query_image_path)
        if query_img is None:
            return []
        
        query_embeddings = DeepFace.represent(
            img_path=query_img,
            model_name=MODEL_NAME,
            detector_backend='retinaface',
            enforce_detection=False
        )
        
        if not query_embeddings:
            logger.warning("No faces detected in query image")
            return []
        
        matches = []
        for q_idx, query_embedding in enumerate(query_embeddings):
            if query_embedding.get('confidence', 0) < MIN_CONFIDENCE:
                continue
            if query_embedding['facial_area']['w'] < MIN_FACE_SIZE or query_embedding['facial_area']['h'] < MIN_FACE_SIZE:
                continue
            aligned_query = align_face(query_img, query_embedding['facial_area'])
            aligned_embedding = DeepFace.represent(
                img_path=aligned_query,
                model_name=MODEL_NAME,
                detector_backend='retinaface',
                enforce_detection=False
            )
            if not aligned_embedding:
                continue
            query_vec = aligned_embedding[0]['embedding']
            
            for db_key, db_data in face_db.items():
                stored_vec = db_data['embedding']
                cos_score = cosine(query_vec, stored_vec)
                euc_score = euclidean(query_vec, stored_vec) / np.linalg.norm(query_vec)  # Normalized Euclidean
                # Combine metrics (weighted average)
                score = 0.7 * cos_score + 0.3 * euc_score
                if score < threshold:
                    matches.append({
                        'query_face': q_idx,
                        'db_key': db_key,
                        'filename': db_data['metadata']['filename'],
                        'score': score,
                        'confidence': 1 - score,
                        'facial_area': db_data['metadata'].get('facial_area', {})
                    })
        
        matches.sort(key=lambda x: x['score'])
        return matches
    
    except Exception as e:
        logger.error(f"Error processing query image {query_image_path}: {str(e)}")
        return []

def main():
    """Main function to create database and perform search."""
    if not (os.path.exists(DB_PATH) and os.path.exists(DB_PATH + '_meta')):
        logger.info("Creating face database...")
        face_db = create_face_database(IMAGE_DIR, DB_PATH)
        if not face_db:
            logger.error("Failed to create face database. Exiting.")
            return
    
    query_image_path = "./images/image_2.jpg"
    logger.info(f"Searching for faces in {query_image_path}")
    
    matches = search_faces(query_image_path, DB_PATH)
    
    if matches:
        logger.info("\n✅ Matches found:")
        for match in matches:
            logger.info(f"- {match['filename']} (face {match['db_key']}) "
                       f"(combined score: {match['score']:.4f}, "
                       f"confidence: {match['confidence']:.2f})")
    else:
        logger.info("\n❌ No matches found.")

if __name__ == "__main__":
    main()