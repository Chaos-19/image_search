import numpy as np
from pathlib import Path
from deepface import DeepFace
from scipy.spatial.distance import cosine
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages face embeddings extraction and storage"""
    
    def __init__(self, model_name: str = "ArcFace", detector_backend: str = "retinaface"):
        self.model_name = model_name
        self.detector_backend = detector_backend
    
    def extract_face_embeddings(self, image_path: Path) -> Tuple[List[np.ndarray], List[Dict]]:
        """
        Extract face embeddings from an image.
        
        Returns:
            Tuple of (embeddings_list, metadata_list)
        """
        try:
            embedding_objs = DeepFace.represent(
                img_path=str(image_path),
                model_name=self.model_name,
                enforce_detection=False,
                detector_backend=self.detector_backend
            )
            
            if not embedding_objs:
                return [], []
            
            embeddings = []
            metadata = []
            
            for idx, obj in enumerate(embedding_objs):
                embeddings.append(obj['embedding'])
                metadata.append({
                    'face_index': idx,
                    'facial_area': obj.get('facial_area', {})
                })
            
            logger.info(f"Extracted {len(embeddings)} face(s) from {image_path.name}")
            return embeddings, metadata
            
        except Exception as e:
            logger.error(f"Error extracting embeddings from {image_path}: {e}")
            return [], []
    
    def save_embeddings_database(self, db_path: Path, embeddings: List[np.ndarray], 
                                 metadata: List[Dict]):
        """Save embeddings and metadata to NPZ file"""
        try:
            np.savez_compressed(
                db_path,
                embeddings=np.array(embeddings),
                metadata=np.array(metadata, dtype=object)
            )
            logger.info(f"Saved {len(embeddings)} embeddings to {db_path}")
        except Exception as e:
            logger.error(f"Error saving embeddings database: {e}")
            raise
    
    def load_embeddings_database(self, db_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load embeddings and metadata from NPZ file"""
        try:
            data = np.load(db_path, allow_pickle=True)
            return data['embeddings'], data['metadata']
        except Exception as e:
            logger.error(f"Error loading embeddings database: {e}")
            raise
    
    def append_to_database(self, db_path: Path, new_embeddings: List[np.ndarray], 
                          new_metadata: List[Dict]):
        """Append new embeddings to existing database"""
        if db_path.exists():
            existing_embeddings, existing_metadata = self.load_embeddings_database(db_path)
            all_embeddings = np.vstack([existing_embeddings, new_embeddings])
            all_metadata = np.concatenate([existing_metadata, new_metadata])
        else:
            all_embeddings = np.array(new_embeddings)
            all_metadata = np.array(new_metadata, dtype=object)
        
        self.save_embeddings_database(db_path, all_embeddings, all_metadata)
    
    def search_faces(self, query_image_path: Path, db_path: Path, 
                    threshold: float = 0.4, top_k: int = 5) -> List[Dict]:
        """
        Search for matching faces in the database.
        
        Returns:
            List of dictionaries with match information
        """
        if not db_path.exists():
            logger.warning(f"Database not found: {db_path}")
            return []
        
        try:
            # Extract query embeddings
            query_embeddings, _ = self.extract_face_embeddings(query_image_path)
            
            if not query_embeddings:
                logger.warning("No faces detected in query image")
                return []
            
            # Load database
            db_embeddings, db_metadata = self.load_embeddings_database(db_path)
            
            all_matches = []
            
            # For each face in query image
            for q_idx, query_embedding in enumerate(query_embeddings):
                matches_for_face = []
                
                # Compare with each face in database
                for db_idx, db_embedding in enumerate(db_embeddings):
                    distance = cosine(query_embedding, db_embedding)
                    
                    if distance < threshold:
                        metadata = db_metadata[db_idx]
                        matches_for_face.append({
                            'query_face_index': q_idx,
                            'distance': float(distance),
                            'confidence': float(1 - distance),
                            'db_index': int(db_idx),
                            'filename': metadata.get('filename', 'unknown'),
                            'face_index': metadata.get('face_index', 0),
                            'message_id': metadata.get('message_id', 0)
                        })
                
                # Sort by distance and take top_k
                matches_for_face.sort(key=lambda x: x['distance'])
                all_matches.extend(matches_for_face[:top_k])
            
            # Remove duplicates and sort
            unique_matches = {}
            for match in all_matches:
                key = (match['filename'], match['face_index'])
                if key not in unique_matches or match['confidence'] > unique_matches[key]['confidence']:
                    unique_matches[key] = match
            
            result = list(unique_matches.values())
            result.sort(key=lambda x: x['confidence'], reverse=True)
            
            return result[:top_k]
            
        except Exception as e:
            logger.error(f"Error during face search: {e}")
            return []
