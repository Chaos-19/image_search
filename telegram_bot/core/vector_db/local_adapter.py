import logging
import numpy as np
import config
from pathlib import Path
from typing import List, Dict, Any
from scipy.spatial.distance import cosine
from .base import VectorDBAdapter

logger = logging.getLogger(__name__)

class LocalVectorDBAdapter(VectorDBAdapter):
    """
    Adapter for local file-based vector storage (.npz).
    Replicates the original behavior of storing embeddings in a chat-specific file.
    """
    
    def __init__(self, chat_id: int):
        self.chat_id = chat_id
        self.chat_dir = config.DATA_DIR / f"chat_{chat_id}"
        self.db_path = self.chat_dir / "embeddings.npz"
        
    async def initialize(self, vector_size: int = 512):
        """Ensure directory exists"""
        self.chat_dir.mkdir(parents=True, exist_ok=True)
        # We don't need to create the file here, it will be created on first save
        
    def _load_db(self):
        """Load embeddings and metadata from NPZ file (Sync)"""
        try:
            if not self.db_path.exists():
                return np.array([]), np.array([])
                
            data = np.load(self.db_path, allow_pickle=True)
            return data['embeddings'], data['metadata']
        except Exception as e:
            logger.error(f"Error loading local embeddings: {e}")
            return np.array([]), np.array([])

    def _save_db(self, embeddings: np.ndarray, metadata: np.ndarray):
        """Save embeddings and metadata to NPZ file (Sync)"""
        try:
            np.savez_compressed(
                self.db_path,
                embeddings=embeddings,
                metadata=metadata
            )
            logger.info(f"Saved {len(embeddings)} embeddings to {self.db_path}")
        except Exception as e:
            logger.error(f"Error saving local embeddings: {e}")
            raise

    async def upsert_vectors(self, vectors: List[np.ndarray], metadata: List[Dict[str, Any]]):
        """Batch insert or update vectors"""
        if not vectors:
            return

        # Load existing
        existing_embeddings, existing_metadata = self._load_db()
        
        new_embeddings = np.array(vectors)
        new_metadata = np.array(metadata, dtype=object)
        
        if existing_embeddings.size > 0:
            all_embeddings = np.vstack([existing_embeddings, new_embeddings])
            all_metadata = np.concatenate([existing_metadata, new_metadata])
        else:
            all_embeddings = new_embeddings
            all_metadata = new_metadata
            
        # Save (Sync operation, could be offloaded if heavy, but np.savez is usually fast enough for this scale)
        self._save_db(all_embeddings, all_metadata)

    async def search(self, query_vector: np.ndarray, limit: int = 5, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Search for similar vectors using Cosine Similarity"""
        if not self.db_path.exists():
            return []
            
        # Load DB
        db_embeddings, db_metadata = self._load_db()
        
        if db_embeddings.size == 0:
            return []
            
        matches = []
        
        # Calculate distances
        # Optimization: Matrix multiplication for batch cosine similarity could be faster
        # but loop is simpler to port from original code for now.
        # Original code used loop with scipy.spatial.distance.cosine
        
        for i, db_vector in enumerate(db_embeddings):
            distance = cosine(query_vector, db_vector)
            
            if distance < threshold:
                meta = db_metadata[i]
                # Ensure meta is a dict (it might be wrapped in numpy array object)
                if isinstance(meta, np.ndarray):
                    meta = meta.item()
                    
                result = dict(meta)
                result['distance'] = float(distance)
                result['confidence'] = float(1 - distance)
                matches.append(result)
                
        # Sort by confidence
        matches.sort(key=lambda x: x['confidence'], reverse=True)
        
        return matches[:limit]
