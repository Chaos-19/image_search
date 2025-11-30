import logging
from typing import List, Dict, Any, Optional, Tuple
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams
import numpy as np
import config

logger = logging.getLogger(__name__)

class VectorDBManager:
    def __init__(self, collection_name: str = "face_embeddings"):
        self.collection_name = collection_name
        # Initialize client - uses local memory/disk by default if no URL provided
        # For production, you might want to run a Qdrant Docker container
        self.client = QdrantClient(path=str(config.DATA_DIR / "qdrant_db"))
        
    async def initialize(self, vector_size: int = 4096):
        """Initialize the collection if it doesn't exist"""
        try:
            collections = self.client.get_collections()
            exists = any(c.name == self.collection_name for c in collections.collections)
            
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                logger.info(f"Created Qdrant collection: {self.collection_name}")
            else:
                logger.info(f"Qdrant collection {self.collection_name} already exists")
                
        except Exception as e:
            logger.error(f"Error initializing Qdrant: {e}")
            raise

    async def upsert_vectors(self, vectors: List[np.ndarray], metadata: List[Dict[str, Any]]):
        """Batch insert or update vectors"""
        if not vectors:
            return
            
        try:
            points = []
            for i, (vector, meta) in enumerate(zip(vectors, metadata)):
                # Create a deterministic ID based on file_id or message_id if possible
                # For now we'll use a UUID or hash
                # Using message_id + filename hash might be good for deduplication
                import hashlib
                unique_str = f"{meta.get('message_id')}_{meta.get('filename')}"
                point_id = hashlib.md5(unique_str.encode()).hexdigest()
                
                points.append(models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=meta
                ))
                
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            logger.info(f"Upserted {len(points)} vectors to Qdrant")
            
        except Exception as e:
            logger.error(f"Error upserting vectors: {e}")
            raise

    async def search(self, query_vector: np.ndarray, limit: int = 5, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Search for similar vectors"""
        try:
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector.tolist(),
                limit=limit,
                score_threshold=threshold
            )
            
            results = []
            for hit in search_result:
                result = hit.payload
                result['confidence'] = hit.score
                results.append(result)
                
            return results
            
        except Exception as e:
            logger.error(f"Error searching vectors: {e}")
            return []
