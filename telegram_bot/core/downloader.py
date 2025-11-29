from pathlib import Path
from typing import List, Dict
from telegram import File, PhotoSize
import aiofiles
import logging

logger = logging.getLogger(__name__)


class ImageDownloader:
    """Handles downloading images from Telegram"""
    
    def __init__(self, data_dir: Path, max_file_size_mb: int = 20):
        self.data_dir = data_dir
        self.max_file_size_bytes = max_file_size_mb *1024 * 1024
        self.data_dir.mkdir(exist_ok=True, parents=True)
    
    def get_chat_image_dir(self, chat_id: int) -> Path:
        """Get or create image directory for a specific chat"""
        chat_dir = self.data_dir / f"chat_{chat_id}" / "images"
        chat_dir.mkdir(parents=True, exist_ok=True)
        return chat_dir
    
    async def download_photo(self, file: File, chat_id: int, file_id: str) -> Path:
        """
        Download a photo from Telegram.
        
        Args:
            file: Telegram File object
            chat_id: Chat ID where photo was sent
            file_id: Unique file ID from Telegram
        
        Returns:
            Path to downloaded file
        """
        try:
            # Check file size
            if file.file_size > self.max_file_size_bytes:
                logger.warning(f"File {file_id} exceeds max size ({file.file_size} bytes)")
                raise ValueError(f"File too large: {file.file_size / 1024 / 1024:.1f}MB")
            
            # Determine file extension
            file_path = file.file_path
            ext = '.jpg'  # Default
            if file_path:
                ext = Path(file_path).suffix or '.jpg'
            
            # Create destination path
            chat_dir = self.get_chat_image_dir(chat_id)
            dest_path = chat_dir / f"{file_id}{ext}"
            
            # Download file
            await file.download_to_drive(dest_path)
            
            logger.info(f"Downloaded image to {dest_path}")
            return dest_path
            
        except Exception as e:
            logger.error(f"Error downloading photo: {e}")
            raise
    
    async def download_best_photo(self, photos: List[PhotoSize], chat_id: int) -> Path:
        """
        Download the highest quality photo from a list of photo sizes.
        
        Args:
            photos: List of PhotoSize objects (different resolutions)
            chat_id: Chat ID
        
        Returns:
            Path to downloaded file
        """
        # Get the largest photo
        best_photo = max(photos, key=lambda p: p.file_size)
        file = await best_photo.get_file()
        return await self.download_photo(file, chat_id, best_photo.file_id)
