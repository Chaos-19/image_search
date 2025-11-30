from .base import VectorDBAdapter
from .qdrant_adapter import QdrantAdapter
from .local_adapter import LocalVectorDBAdapter
import config

def get_vector_db_adapter(chat_id: int) -> VectorDBAdapter:
    """Factory method to get the configured Vector DB adapter"""
    db_type = config.VECTOR_DB_TYPE.lower()
    
    if db_type == "local":
        return LocalVectorDBAdapter(chat_id=chat_id)
    elif db_type == "qdrant":
        return QdrantAdapter(chat_id=chat_id)
    else:
        # Default to Qdrant if unknown, or raise error
        # For now, default to Qdrant as per plan
        return QdrantAdapter(chat_id=chat_id)
