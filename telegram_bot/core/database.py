import sqlite3
import aiosqlite
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite database for image metadata"""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
    
    async def initialize(self):
        """Create database tables if they don't exist"""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id BIGINT NOT NULL,
                    message_id BIGINT NOT NULL,
                    file_id TEXT NOT NULL UNIQUE,
                    file_path TEXT NOT NULL,
                    file_size INTEGER,
                    download_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    has_faces BOOLEAN DEFAULT 0,
                    face_count INTEGER DEFAULT 0,
                    indexed BOOLEAN DEFAULT 0
                )
            """)
            
            await db.execute("""
                CREATE TABLE IF NOT EXISTS chat_settings (
                    chat_id BIGINT PRIMARY KEY,
                    auto_index BOOLEAN DEFAULT 0,
                    last_indexed_message_id BIGINT,
                    total_images INTEGER DEFAULT 0,
                    total_faces INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_index_date TIMESTAMP
                )
            """)
            
            # Create indexes
            await db.execute("CREATE INDEX IF NOT EXISTS idx_chat_id ON images(chat_id)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_file_id ON images(file_id)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_indexed ON images(indexed)")
            
            await db.commit()
            logger.info(f"Database initialized at {self.db_path}")
    
    async def add_image(self, chat_id: int, message_id: int, file_id: str, 
                       file_path: str, file_size: int, has_faces: bool = False, 
                       face_count: int = 0) -> bool:
        """Add an image to the database"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    INSERT OR REPLACE INTO images 
                    (chat_id, message_id, file_id, file_path, file_size, has_faces, face_count, indexed)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (chat_id, message_id, file_id, file_path, file_size, has_faces, face_count, True))
                await db.commit()
            return True
        except Exception as e:
            logger.error(f"Error adding image to database: {e}")
            return False
    
    async def get_images_by_chat(self, chat_id: int, indexed_only: bool = True) -> List[Dict]:
        """Get all images for a specific chat"""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if indexed_only:
                cursor = await db.execute(
                    "SELECT * FROM images WHERE chat_id = ? AND indexed = 1",
                    (chat_id,)
                )
            else:
                cursor = await db.execute(
                    "SELECT * FROM images WHERE chat_id = ?",
                    (chat_id,)
                )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    
    async def update_chat_settings(self, chat_id: int, **kwargs):
        """Update or create chat settings"""
        async with aiosqlite.connect(self.db_path) as db:
            # Check if settings exist
            cursor = await db.execute(
                "SELECT chat_id FROM chat_settings WHERE chat_id = ?",
                (chat_id,)
            )
            exists = await cursor.fetchone()
            
            if not exists:
                # Insert new settings
                await db.execute(
                    "INSERT INTO chat_settings (chat_id) VALUES (?)",
                    (chat_id,)
                )
            
            # Update settings
            for key, value in kwargs.items():
                await db.execute(
                    f"UPDATE chat_settings SET {key} = ? WHERE chat_id = ?",
                    (value, chat_id)
                )
            
            await db.commit()
    
    async def get_chat_stats(self, chat_id: int) -> Optional[Dict]:
        """Get statistics for a chat"""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM chat_settings WHERE chat_id = ?",
                (chat_id,)
            )
            row = await cursor.fetchone()
            return dict(row) if row else None
    
    async def get_image_count(self, chat_id: int) -> int:
        """Get total count of images for a specific chat"""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT COUNT(*) FROM images WHERE chat_id = ?",
                (chat_id,)
            )
            row = await cursor.fetchone()
            return row[0] if row else 0
    
    async def mark_images_indexed(self, file_ids: List[str]):
        """Mark multiple images as indexed"""
        async with aiosqlite.connect(self.db_path) as db:
            placeholders = ','.join(['?' for _ in file_ids])
            await db.execute(
                f"UPDATE images SET indexed = 1 WHERE file_id IN ({placeholders})",
                file_ids
            )
            await db.commit()
