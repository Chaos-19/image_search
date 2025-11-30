import numpy as np
from pathlib import Path
from deepface import DeepFace
import asyncio
import logging
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages face embeddings extraction and storage"""
    
    def __init__(self, chat_id: int, model_name: str = "ArcFace", detector_backend: str = "retinaface"):
        self.chat_id = chat_id
        self.model_name = model_name
        self.detector_backend = detector_backend
        # Initialize Vector DB adapter
        from .vector_db import get_vector_db_adapter
        self.vector_db = get_vector_db_adapter(chat_id)
    
    async def initialize_db(self):
        """Initialize the vector database"""
        # Vector size depends on the model. ArcFace is 512, Facenet512 is 512, VGG-Face is 4096.
        await self.vector_db.initialize(vector_size=512) 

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
                embeddings.append(np.array(obj['embedding']))
                metadata.append({
                    'face_index': idx,
                    'facial_area': obj.get('facial_area', {})
                })
            
            logger.info(f"Extracted {len(embeddings)} face(s) from {image_path.name}")
            return embeddings, metadata
            
        except Exception as e:
            logger.error(f"Error extracting embeddings from {image_path}: {e}")
            return [], []
    
    async def append_to_database(self, embeddings: List[np.ndarray], metadata: List[Dict]):
        """Append new embeddings to vector database"""
        await self.vector_db.upsert_vectors(embeddings, metadata)
    
    async def search_faces(self, query_image_path: Path, threshold: float = 0.4, top_k: int = 5) -> List[Dict]:
        """
        Search for matching faces in the database.
        
        Returns:
            List of dictionaries with match information
        """
        try:
            # Extract query embeddings
            # Offload CPU-bound extraction to thread
            loop = asyncio.get_running_loop()
            query_embeddings, _ = await loop.run_in_executor(
                None, self.extract_face_embeddings, query_image_path
            )
            
            if not query_embeddings:
                logger.warning("No faces detected in query image")
                return []
            
            all_matches = []
            
            # For each face in query image
            for q_idx, query_embedding in enumerate(query_embeddings):
                # Search in Vector DB
                matches = await self.vector_db.search(
                    query_vector=query_embedding,
                    limit=top_k,
                    threshold=threshold
                )
                
                # Add query info
                for match in matches:
                    match['query_face_index'] = q_idx
                    all_matches.append(match)
            
            # Remove duplicates and sort
            unique_matches = {}
            for match in all_matches:
                # Key by filename + face_index (assuming these exist in metadata)
                key = (match.get('filename'), match.get('face_index'))
                if key not in unique_matches or match['confidence'] > unique_matches[key]['confidence']:
                    unique_matches[key] = match
            
            result = list(unique_matches.values())
            result.sort(key=lambda x: x['confidence'], reverse=True)
            
            return result[:top_k]
            
        except Exception as e:
            logger.error(f"Error during face search: {e}")
            return []
