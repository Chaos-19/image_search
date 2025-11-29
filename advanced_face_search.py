import os
import cv2
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine
import logging
from pathlib import Path

# --- Configuration ---
# Use pathlib for robust path handling
BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "general_images"
OUTPUT_DIR = BASE_DIR / "output"
DB_PATH = BASE_DIR / "face_database.npz"
MODEL_NAME = "ArcFace" #"Facenet512"  # Facenet512 is a strong alternative to the original Facenet
SIMILARITY_THRESHOLD = 0.4  # Cosine distance; lower is more similar. Default for Facenet is 0.40

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_face_database(image_dir: Path, db_path: Path) -> bool:
    """
    Analyzes all images in a directory, extracts face embeddings for all faces found,
    and saves them into a single database file.
    """
    # Create directories if they don't exist
    image_dir.mkdir(exist_ok=True)
    
    # Check if there are images to process - FIXED GLOB PATTERN
    image_files = [f for f in image_dir.iterdir() 
                   if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
    if not image_files:
        logger.error(f"No images found in the directory: {image_dir}")
        return False

    all_embeddings = []
    all_metadata = []

    logger.info(f"Starting database creation from {len(image_files)} images...")
    for img_path in image_files:
        try:
            # DeepFace.represent returns a list of dictionaries, one for each detected face
            embedding_objs = DeepFace.represent(
                img_path=str(img_path),
                model_name=MODEL_NAME,
                enforce_detection=False, # Don't crash if no face is found
                detector_backend='retinaface' # A more modern and accurate detector
            )

            if not embedding_objs:
                logger.warning(f"No faces detected in {img_path.name}. Skipping.")
                continue

            # Store embedding and metadata for each detected face
            for idx, obj in enumerate(embedding_objs):
                all_embeddings.append(obj['embedding'])
                all_metadata.append({
                    'filename': img_path.name,
                    'face_index': idx, # Index of the face within the image
                    'facial_area': obj['facial_area']
                })
            
            logger.info(f"Processed {img_path.name}: Found {len(embedding_objs)} face(s).")

        except Exception as e:
            logger.error(f"An error occurred while processing {img_path.name}: {e}")

    if not all_embeddings:
        logger.error("Could not extract any face embeddings. Database not created.")
        return False

    # Save all embeddings and metadata into a single compressed file
    try:
        np.savez_compressed(
            db_path,
            embeddings=np.array(all_embeddings),
            metadata=np.array(all_metadata, dtype=object) # Use dtype=object for list of dicts
        )
        logger.info(f"Successfully created face database with {len(all_embeddings)} embeddings at: {db_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save the database file: {e}")
        return False


def search_faces(query_image_path: Path, db_path: Path, threshold: float) -> (dict, list):
    """
    Finds all faces in a query image and searches for matches in the face database.
    """
    if not db_path.exists():
        logger.error(f"Database file not found at {db_path}. Please create it first.")
        return None, []
        
    if not query_image_path.exists():
        logger.error(f"Query image not found at {query_image_path}.")
        return None, []

    try:
        # Load the database
        db_data = np.load(db_path, allow_pickle=True)
        db_embeddings = db_data['embeddings']
        db_metadata = db_data['metadata']

        # Extract faces from the query image
        query_embedding_objs = DeepFace.represent(
            img_path=str(query_image_path),
            model_name=MODEL_NAME,
            enforce_detection=False,
            detector_backend='retinaface'
        )

        if not query_embedding_objs:
            logger.warning(f"No faces detected in the query image: {query_image_path.name}")
            return None, []

        logger.info(f"Found {len(query_embedding_objs)} face(s) in query image. Starting search...")
        
        all_matches = {}
        # Iterate through each face found in the query image
        for q_idx, query_obj in enumerate(query_embedding_objs):
            query_embedding = query_obj['embedding']
            query_facial_area = query_obj['facial_area']
            
            # Find matches for this specific query face
            found_matches_for_face = []
            for db_idx, db_embedding in enumerate(db_embeddings):
                distance = cosine(query_embedding, db_embedding)
                
                if distance < threshold:
                    match_metadata = db_metadata[db_idx]
                    found_matches_for_face.append({
                        'distance': distance,
                        'confidence': 1 - distance,
                        'db_filename': match_metadata['filename'],
                        'db_face_index': match_metadata['face_index']
                    })
            
            if found_matches_for_face:
                # Sort matches by distance (best match first)
                found_matches_for_face.sort(key=lambda x: x['distance'])
                all_matches[q_idx] = found_matches_for_face
        
        return all_matches, query_embedding_objs

    except Exception as e:
        logger.error(f"An error occurred during the search: {e}")
        return None, []


def draw_matches(query_image_path: Path, output_path: Path, search_results: dict, query_objs: list):
    """
    Draws bounding boxes and labels on the query image to visualize the matches.
    """
    if not search_results:
        return

    img = cv2.imread(str(query_image_path))
    if img is None:
        logger.error("Could not read image for drawing.")
        return
        
    for q_idx, matches in search_results.items():
        if not matches:
            continue
            
        # Get facial area for the query face
        q_obj = query_objs[q_idx]
        facial_area = q_obj['facial_area']
        x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
        
        # Best match is the first in the sorted list
        best_match = matches[0]
        
        # Draw bounding box
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Create label text
        label = f"Match: {best_match['db_filename']} ({best_match['confidence']:.2f})"
        
        # Put label text above the bounding box
        label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = max(y, label_size[1])
        cv2.rectangle(img, (x, label_y - label_size[1]), (x + label_size[0], label_y + base_line), (0, 0, 0), cv2.FILLED)
        cv2.putText(img, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Save the result
    output_path.parent.mkdir(exist_ok=True, parents=True)
    cv2.imwrite(str(output_path), img)
    logger.info(f"Saved visualization to {output_path}")


def main():
    """
    Main function to orchestrate the face recognition process.
    """
    # Step 1: Create the database if it doesn't exist
    if not DB_PATH.exists():
        logger.info("Face database not found. Starting creation process...")
        create_face_database(IMAGE_DIR, DB_PATH)
    else:
        logger.info("Face database already exists.")
        
    # Step 2: Define a query image and perform the search
    query_image = IMAGE_DIR / "image_test.jpg"  # <-- CHANGE THIS TO YOUR QUERY IMAGE
    
    logger.info(f"\n--- Starting search for faces in: {query_image.name} ---")
    matches, query_objs = search_faces(query_image, DB_PATH, SIMILARITY_THRESHOLD)

    # Step 3: Process and display results
    if matches is None:
        logger.error("Search could not be completed.")
        return
        
    if not matches:
        logger.info("❌ No matches found for any face in the query image.")
    else:
        logger.info(f"✅ Found matches for {len(matches)} face(s) in the query image.")
        for q_idx, match_list in matches.items():
            print("\n" + "="*30)
            logger.info(f"Results for Query Face #{q_idx}:")
            for match in match_list:
                logger.info(
                    f"  - Match in: {match['db_filename']} (Face #{match['db_face_index']}) | "
                    f"Confidence: {match['confidence']:.2%}"
                )
        
        # Step 4: Visualize the results
        output_image_path = OUTPUT_DIR / f"result_{query_image.name}"
        draw_matches(query_image, output_image_path, matches, query_objs)

if __name__ == "__main__":
    main()