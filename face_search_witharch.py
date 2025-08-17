import os
import cv2
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine, euclidean
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import dlib
from functools import partial # <-- Import partial

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
IMAGE_DIR = "general_images"
DB_PATH = "face_db.npz"
MODEL_NAME = "ArcFace"
SIMILARITY_THRESHOLD = 0.4 # Thresholds are model-dependent, tuning may be needed
MIN_FACE_SIZE = 50
MIN_CONFIDENCE = 0.5

# Initialize dlib for face alignment
predictor_path = "shape_predictor_68_face_landmarks.dat"
if not os.path.exists(predictor_path):
    logger.warning(f"{predictor_path} not found. Face alignment will be skipped.")
    logger.warning("Download it from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
    detector = None
    predictor = None
else:
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)

def align_face(image: np.ndarray, facial_area: dict) -> np.ndarray:
    """Align face based on facial landmarks using dlib."""
    if predictor is None:
        return image # Return original image if dlib is not available

    try:
        x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
        rect = dlib.rectangle(x, y, x + w, y + h)
        
        # Predictor works on grayscale images
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        shape = predictor(gray_image, rect)
        
        left_eye = np.mean([(shape.part(i).x, shape.part(i).y) for i in range(36, 42)], axis=0)
        right_eye = np.mean([(shape.part(i).x, shape.part(i).y) for i in range(42, 48)], axis=0)
        
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX)) # Get angle to rotate
        
        eyes_center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)
        
        # Get rotation matrix and warp the image
        M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        aligned = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC)
        return aligned
    except Exception as e:
        # dlib can sometimes fail to detect landmarks in a given rectangle
        logger.error(f"Error aligning face, likely landmarks not found: {str(e)}")
        return image

def process_image_for_db(filename: str, image_dir: str) -> list:
    """Process a single image for database creation. This function is picklable."""
    if not filename.lower().endswith(('.jpg', '.png', '.jpeg')):
        return [] # Return empty list for consistency

    img_path = os.path.join(image_dir, filename)
    try:
        # Let DeepFace handle the initial image loading and detection
        # This is often more robust than pre-processing manually
        embedding_objs = DeepFace.represent(
            img_path=img_path,
            model_name=MODEL_NAME,
            detector_backend='retinaface',
            enforce_detection=True # Set to True to filter out images with no faces
        )

        img_bgr = cv2.imread(img_path) # Load the image for alignment
        if img_bgr is None:
            return []

        results = []
        for idx, embedding_info in enumerate(embedding_objs):
            facial_area = embedding_info['facial_area']
            if embedding_info.get('confidence', 0) < MIN_CONFIDENCE:
                logger.warning(f"Low confidence face in {filename}, skipping.")
                continue
            if facial_area['w'] < MIN_FACE_SIZE or facial_area['h'] < MIN_FACE_SIZE:
                logger.warning(f"Face too small in {filename}, skipping.")
                continue

            # Align the detected face
            aligned_img = align_face(img_bgr, facial_area)

            # Re-compute the embedding on the aligned face for better accuracy
            aligned_embedding_objs = DeepFace.represent(
                img_path=aligned_img,
                model_name=MODEL_NAME,
                detector_backend='retinaface',
                enforce_detection=True
            )

            if aligned_embedding_objs:
                # Use the embedding from the aligned face
                final_embedding = aligned_embedding_objs[0]['embedding']
                face_key = f"{Path(filename).stem}_face{idx}"
                results.append((face_key, {
                    'embedding': final_embedding,
                    'facial_area': facial_area, # Store original area
                    'filename': filename
                }))
        return results
    except ValueError:
        # This is expected from DeepFace with enforce_detection=True if no face is found
        logger.info(f"No faces found in {filename}.")
        return []
    except Exception as e:
        logger.error(f"Error processing {filename}: {str(e)}")
        return []


def create_face_database(image_dir: str, db_path: str) -> dict:
    """Create and save face embeddings from images in the specified directory."""
    face_db = {}
    Path(image_dir).mkdir(exist_ok=True)
    
    files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not files:
        logger.error(f"No images found in {image_dir}")
        return face_db

    # *** THE FIX IS HERE ***
    # Use functools.partial to create a picklable function object
    process_func = partial(process_image_for_db, image_dir=image_dir)

    try:
        with ProcessPoolExecutor() as executor:
            # Map the picklable 'process_func' over the list of filenames
            results = list(executor.map(process_func, files))
    except Exception as e:
        logger.warning(f"Parallel processing failed: {e}. Falling back to serial processing.")
        results = [process_image_for_db(f, image_dir) for f in files]

    for result_list in results:
        if result_list: # result_list is the list of tuples from process_image_for_db
            for face_key, data in result_list:
                face_db[face_key] = data
                logger.info(f"Processed {data['filename']}: face {face_key} added")
    
    if face_db:
        try:
            # Save embeddings and metadata into separate files for clarity and safety
            embeddings_dict = {k: v['embedding'] for k, v in face_db.items()}
            metadata_dict = {k: {'filename': v['filename'], 'facial_area': v['facial_area']} for k, v in face_db.items()}
            
            np.savez_compressed(db_path, **embeddings_dict)
            np.savez_compressed(db_path + '_meta.npz', **metadata_dict)
            logger.info(f"Face database saved to {db_path} and {db_path}_meta.npz")
        except Exception as e:
            logger.error(f"Error saving database: {str(e)}")
    else:
        logger.warning("No embeddings to save. Database creation skipped.")
    
    return face_db


def search_faces(query_image_path: str, db_path: str, threshold: float = SIMILARITY_THRESHOLD) -> list:
    """Search for faces in the query image against the face database."""
    db_meta_path = db_path + '_meta.npz'
    if not (os.path.exists(db_path) and os.path.exists(db_meta_path)):
        logger.error(f"Database files not found. Please run database creation first.")
        return []
    
    if not os.path.exists(query_image_path):
        logger.error(f"Query image {query_image_path} not found.")
        return []
    
    try:
        data = np.load(db_path)
        meta = np.load(db_meta_path, allow_pickle=True)
        face_db = {k: {'embedding': data[k], 'metadata': meta[k].item()} for k in data.files}
        
        # Reuse the same processing logic for the query image to ensure consistency
        query_faces = process_image_for_db(os.path.basename(query_image_path), os.path.dirname(query_image_path))
        
        if not query_faces:
            logger.warning("No valid faces detected in the query image.")
            return []
        
        all_matches = []
        for q_idx, (face_key, query_data) in enumerate(query_faces):
            query_vec = query_data['embedding']
            
            for db_key, db_data in face_db.items():
                stored_vec = db_data['embedding']
                
                cos_score = cosine(query_vec, stored_vec)
                euc_score = euclidean(query_vec, stored_vec)
                
                # A combined score can be useful, but ensure normalization makes sense
                # For ArcFace, cosine distance is usually sufficient and more standard.
                # score = cos_score 
                score = 0.7 * cos_score + 0.3 * (euc_score / 20) # Heuristic normalization for euclidean

                if score < threshold:
                    all_matches.append({
                        'query_face_index': q_idx,
                        'db_key': db_key,
                        'filename': db_data['metadata']['filename'],
                        'score': score,
                        'confidence': 1 - score,
                        'facial_area': db_data['metadata'].get('facial_area', {})
                    })
        
        all_matches.sort(key=lambda x: x['score'])
        return all_matches
    
    except Exception as e:
        logger.error(f"An error occurred during search: {str(e)}", exc_info=True)
        return []

def main():
    """Main function to create database and perform search."""
    # Ensure the image directory exists
    Path(IMAGE_DIR).mkdir(exist_ok=True)
    
    # Check if the database needs to be created
    if not (os.path.exists(DB_PATH) and os.path.exists(DB_PATH + '_meta.npz')):
        logger.info("Database not found. Creating face database...")
        # You should add some images to the 'images' directory before running this
        if not os.listdir(IMAGE_DIR):
            logger.error(f"The '{IMAGE_DIR}' directory is empty. Please add images to create a database.")
            return
        face_db = create_face_database(IMAGE_DIR, DB_PATH)
        if not face_db:
            logger.error("Failed to create face database. Exiting.")
            return
    
    # Select a query image (e.g., the first one in the directory)
    query_image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not query_image_files:
        logger.error(f"No images found in '{IMAGE_DIR}' to use as a query.")
        return
        
    query_image_path = os.path.join(IMAGE_DIR, 'image_101.jpg')
    logger.info(f"Searching for faces from '{query_image_path}' in the database...")
    
    matches = search_faces(query_image_path, DB_PATH)
    
    if matches:
        logger.info("\n✅ Matches found:")
        for match in matches:
            logger.info(f"- Found match in: {match['filename']} (face id: {match['db_key']}) "
                       f"with confidence: {match['confidence']:.2%} "
                       f"(Score: {match['score']:.4f})")
    else:
        logger.info("\n❌ No matches found.")

if __name__ == "__main__":
    main()