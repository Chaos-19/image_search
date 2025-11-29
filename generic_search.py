import os
import numpy as np
from PIL import Image # Pillow is used to open images
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
import logging
from pathlib import Path

# --- Configuration ---
BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "general_images" # A new directory for your general images
OUTPUT_DIR = BASE_DIR / "output_general"
DB_PATH = BASE_DIR / "generic_image_database.npz"
# Load a powerful, general-purpose CLIP model
MODEL = SentenceTransformer('clip-ViT-L-14')
SIMILARITY_THRESHOLD = 0.5 # For CLIP, the distance metric is different. 0.5 is a reasonable starting point.

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_generic_image_database(image_dir: Path, db_path: Path):
    """
    Creates embeddings for all images in a directory using a generic CLIP model.
    """
    image_dir.mkdir(exist_ok=True)
    # FIXED GLOB PATTERN
    image_files = [f for f in image_dir.iterdir() 
                   if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
    if not image_files:
        logger.error(f"No images found in {image_dir}")
        return

    all_embeddings = []
    all_filenames = []

    logger.info("Starting generic image database creation...")
    for img_path in image_files:
        try:
            # The core change is here!
            # We open the image with Pillow and encode it with our CLIP model.
            image = Image.open(img_path)
            embedding = MODEL.encode(image)
            
            all_embeddings.append(embedding)
            all_filenames.append(img_path.name)
            logger.info(f"Processed {img_path.name}")
        except Exception as e:
            logger.error(f"Error processing {img_path.name}: {e}")

    if not all_embeddings:
        logger.error("Could not create any embeddings. Database not created.")
        return

    np.savez_compressed(
        db_path,
        embeddings=np.array(all_embeddings),
        filenames=np.array(all_filenames)
    )
    logger.info(f"Successfully created generic image database at {db_path}")

def search_generic_images(query_image_path: Path, db_path: Path, threshold: float):
    """
    Searches for visually similar images in the database.
    """
    if not db_path.exists():
        logger.error(f"Database not found at {db_path}.")
        return []

    db_data = np.load(db_path)
    db_embeddings = db_data['embeddings']
    db_filenames = db_data['filenames']

    try:
        # Core change: Use Pillow and the CLIP model for the query image.
        query_image = Image.open(query_image_path)
        query_embedding = MODEL.encode(query_image)

        matches = []
        for i, db_embedding in enumerate(db_embeddings):
            distance = cosine(query_embedding, db_embedding)
            if distance < threshold:
                matches.append({
                    'filename': db_filenames[i],
                    'distance': distance,
                    'confidence': 1 - distance
                })
        
        matches.sort(key=lambda x: x['distance'])
        return matches

    except Exception as e:
        logger.error(f"Error during search: {e}")
        return []

# --- Main execution would follow a similar pattern ---
if __name__ == "__main__":
    create_generic_image_database(IMAGE_DIR, DB_PATH)
    query_image = IMAGE_DIR / "image_4.jpg"
    results = search_generic_images(query_image, DB_PATH, SIMILARITY_THRESHOLD)
#     # Print results...