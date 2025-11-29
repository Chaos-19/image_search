import logging
from pathlib import Path
from typing import List, Optional, AsyncGenerator
from telethon import TelegramClient
from telethon.tl.types import Message, Photo
from telethon.sessions import StringSession
import config

logger = logging.getLogger(__name__)

class HistoryFetcher:
    """
    Fetches chat history using Telethon (Userbot).
    Required because Bot API cannot fetch history.
    """
    
    def __init__(self):
        if not config.API_ID or not config.API_HASH:
            raise ValueError("API_ID and API_HASH are required for history fetching")
            
        self.client = TelegramClient(
            StringSession(config.SESSION_STRING),
            config.API_ID,
            config.API_HASH
        )
        self.is_connected = False

    async def start(self):
        """Start the client"""
        if not self.is_connected:
            await self.client.connect()
            if not await self.client.is_user_authorized():
                logger.error("User not authorized. Session string missing or invalid.")
                raise ConnectionError(
                    "Telethon client not authorized. Please run 'test_history_fetch.py' "
                    "to generate a valid SESSION_STRING and add it to .env"
                )
            self.is_connected = True
            logger.info("Telethon client connected")

    async def stop(self):
        """Stop the client"""
        if self.is_connected:
            await self.client.disconnect()
            self.is_connected = False
            logger.info("Telethon client disconnected")

    async def iter_messages(
        self, 
        chat_id: int, 
        limit: int = 100, 
        offset_id: int = 0
    ) -> AsyncGenerator[Message, None]:
        """
        Iterate over messages in a chat.
        
        Args:
            chat_id: The chat ID (can be negative for groups)
            limit: Max messages to fetch
            offset_id: Message ID to start fetching from (older than this)
        """
        if not self.is_connected:
            await self.start()
            
        # Telethon handles chat_id resolution usually, but for private groups/channels 
        # it might need the entity. We'll pass the ID directly first.
        # Note: Bot API chat_ids are usually negative for groups. 
        # Telethon might expect the -100 prefix or just the ID depending on type.
        # We'll try passing it as is.
        
        try:
            async for message in self.client.iter_messages(
                chat_id, 
                limit=limit, 
                offset_id=offset_id,
                reverse=False # Newest first
            ):
                yield message
        except Exception as e:
            logger.error(f"Error fetching history for {chat_id}: {e}")
            raise

    async def download_media(self, message: Message, output_path: Path) -> Optional[Path]:
        """Download media from a message"""
        if not self.is_connected:
            await self.start()
            
        try:
            path = await self.client.download_media(
                message, 
                file=output_path
            )
            return Path(path) if path else None
        except Exception as e:
            logger.error(f"Error downloading media: {e}")
            return None
