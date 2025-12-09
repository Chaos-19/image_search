#!/usr/bin/env python3
"""
Telegram Image Search Bot
==========================

A Telegram bot that can index images from group chats and search for
similar faces using deep learning face recognition.

Usage:
    1. Set TELEGRAM_BOT_TOKEN in .env file
    2. Run: python bot.py
    3. Add bot to a Telegram group/channel
    4. Use /index to index images (admin only)
    5. Use /search to find similar faces

Author: Created for image search project
"""

import logging
import asyncio
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from telegram.request import HTTPXRequest

# Import handlers
from handlers.commands import start_command, help_command, stats_command, error_handler
from handlers.indexing import index_command, handle_new_photo
from handlers.search import search_command

# Import config
import config

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=getattr(logging, config.LOG_LEVEL),
)
logger = logging.getLogger(__name__)


def main():
    """Start the bot"""
    logger.info("Starting Telegram Image Search Bot...")

    # Validate config
    if not config.BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN not set! Please set it in .env file")
        return

    # Create custom request with longer timeouts to prevent timeout errors
    request = HTTPXRequest(
        connection_pool_size=8,
        read_timeout=60.0,      # 60 seconds for reading responses
        write_timeout=60.0,     # 60 seconds for sending requests  
        connect_timeout=30.0,   # 30 seconds for connection
        pool_timeout=30.0       # 30 seconds for getting connection from pool
    )

    # Create the Application with custom request
    application = Application.builder().token(config.BOT_TOKEN).request(request).build()

    # Register command handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("index", index_command))
    application.add_handler(CommandHandler("search", search_command))

    # Register message handlers
    if config.AUTO_INDEX_NEW_PHOTOS:
        application.add_handler(
            MessageHandler(filters.PHOTO & ~filters.COMMAND, handle_new_photo)
        )
        logger.info("Auto-indexing of new photos is ENABLED")
    else:
        logger.info("Auto-indexing of new photos is DISABLED")

    # Register error handler
    application.add_error_handler(error_handler)

    # Log startup info
    logger.info(f"Bot started successfully!")
    logger.info(f"Model: {config.MODEL_NAME}")
    logger.info(f"Detector: {config.DETECTOR_BACKEND}")
    logger.info(f"Similarity Threshold: {config.SIMILARITY_THRESHOLD}")
    logger.info(f"Data directory: {config.DATA_DIR}")
    logger.info(f"Vector DB Type: {config.VECTOR_DB_TYPE}")

    if config.ALLOWED_CHAT_IDS:
        logger.info(f"Allowed chats: {config.ALLOWED_CHAT_IDS}")
    else:
        logger.info("No chat restrictions (bot works in all chats)")

    # Start the bot
    logger.info("Bot is now polling for updates...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
