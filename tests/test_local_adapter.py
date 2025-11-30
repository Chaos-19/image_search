import asyncio
import numpy as np
import logging
import sys
import shutil
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from telegram_bot.core.vector_db.local_adapter import LocalVectorDBAdapter
import telegram_bot.config as config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_local_adapter():
    logger.info("Starting LocalVectorDBAdapter test...")

    chat_id = 12345
    # Clean up previous test data
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    if chat_dir.exists():
        shutil.rmtree(chat_dir)

    # Initialize adapter
    adapter = LocalVectorDBAdapter(chat_id=chat_id)
    await adapter.initialize(vector_size=4)

    # Create dummy vectors
    vectors = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([0.5, 0.5, 0.0, 0.0]),
    ]

    metadata = [
        {"id": 1, "name": "vec1", "message_id": 100, "filename": "img1.jpg"},
        {"id": 2, "name": "vec2", "message_id": 101, "filename": "img2.jpg"},
        {"id": 3, "name": "vec3", "message_id": 102, "filename": "img3.jpg"},
    ]

    # Upsert
    logger.info("Upserting vectors...")
    await adapter.upsert_vectors(vectors, metadata)

    # Verify file creation
    assert adapter.db_path.exists()
    logger.info(f"Database file created at {adapter.db_path}")

    # Search
    logger.info("Searching...")
    query = np.array([1.0, 0.1, 0.0, 0.0])
    results = await adapter.search(query, limit=2)

    logger.info(f"Search results: {results}")

    assert len(results) > 0
    assert results[0]["name"] == "vec1"

    logger.info("Test passed!")


if __name__ == "__main__":
    asyncio.run(test_local_adapter())
