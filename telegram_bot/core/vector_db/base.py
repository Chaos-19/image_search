from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np

class VectorDBAdapter(ABC):
    """Abstract base class for Vector DB adapters"""
    
    @abstractmethod
    async def initialize(self, vector_size: int):
        """Initialize the database/collection"""
        pass

    @abstractmethod
    async def upsert_vectors(self, vectors: List[np.ndarray], metadata: List[Dict[str, Any]]):
        """Batch insert or update vectors with metadata"""
        pass

    @abstractmethod
    async def search(self, query_vector: np.ndarray, limit: int = 5, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Search for similar vectors"""
        pass
