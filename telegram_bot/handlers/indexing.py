from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode, ChatMemberStatus
from pathlib import Path
import logging
import asyncio
from datetime import datetime

from core.database import DatabaseManager
from core.embeddings import EmbeddingManager
from core.downloader import ImageDownloader
from core.history import HistoryFetcher
import config

logger = logging.getLogger(__name__)


async def is_admin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Check if user is admin in the chat"""
    user_id = update.effective_user.id
    chat_id = update.effective_chat.id
    
    try:
        member = await context.bot.get_chat_member(chat_id, user_id)
        return member.status in [ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.OWNER]
    except Exception as e:
        logger.error(f"Error checking admin status: {e}")
        return False


async def index_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /index command - index all images in the chat"""
    
    # Check if user is admin
    if not await is_admin(update, context):
        await update.message.reply_text(
            "❌ Only administrators can use this command."
        )
        return
    
    chat_id = update.effective_chat.id
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    db_path = chat_dir / "metadata.db"
    embeddings_path = chat_dir / "embeddings.npz"
    
    # Initialize managers
    db_manager = DatabaseManager(db_path)
    await db_manager.initialize()
    
    embedding_manager = EmbeddingManager(
        model_name=config.MODEL_NAME,
        detector_backend=config.DETECTOR_BACKEND
    )
    
    downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)
    
    # Send initial message
    status_message = await update.message.reply_text(
        "🔄 Starting indexing process...\nThis may take a while depending on the number of images.",
        parse_mode=ParseMode.MARKDOWN
    )
    
    try:
        # Get chat settings to track last indexed message
        settings = await db_manager.get_chat_stats(chat_id)
        last_message_id = (settings.get('last_indexed_message_id') or 0) if settings else 0
        
        all_embeddings = []
        all_metadata = []
        processed_count = 0
        face_count = 0
        error_count = 0
        
        # Get recent messages with photos
        # Note: This requires the bot to have access to message history
        logger.info(f"Starting to index photos for chat {chat_id}")
        
        # We'll process in batches
        batch_size = config.BATCH_SIZE
        message_counter = 0
        
        # Initialize history fetcher
        history_fetcher = HistoryFetcher()
        try:
            await history_fetcher.start()
        except Exception as e:
            await status_message.edit_text(
                f"❌ Failed to connect to Telegram Client: {e}\n"
                f"Please check API credentials in .env",
                parse_mode=ParseMode.MARKDOWN
            )
            return

        await status_message.edit_text(
            f"🔄 Connected to Telegram. Fetching history...\n"
            f"This might take a while.",
            parse_mode=ParseMode.MARKDOWN
        )

        # Iterate through recent messages
        async for message in history_fetcher.iter_messages(chat_id, limit=config.MAX_IMAGES_PER_INDEX):
            # Skip messages we've already seen if we want incremental updates
            # But for now, let's just process everything and let the DB handle duplicates (via file_id unique constraint)
            # Or better, check if message_id is > last_indexed_message_id
            
            # Note: Telethon message IDs match Bot API message IDs for the same chat
            if message.id <= last_message_id:
                # We reached the point where we last left off
                # But if we want to re-index, we might want to continue.
                # For now, let's assume we want to index everything new.
                # Uncomment the break to stop at last indexed message
                # break 
                pass

            if message.photo:
                try:
                    # Download photo using Telethon
                    # We use a temporary path or the final path structure
                    # ImageDownloader expects a File object, but here we have Telethon Message.
                    # We can use HistoryFetcher's download_media directly.
                    
                    # Construct a file ID (Telethon doesn't give the same file_id as Bot API easily)
                    # We'll use message_id as a proxy for uniqueness in this chat
                    file_id = f"msg_{message.id}_{message.date.timestamp()}"
                    
                    # Determine path
                    chat_image_dir = downloader.get_chat_image_dir(chat_id)
                    file_path = chat_image_dir / f"{file_id}.jpg"
                    
                    # Download
                    downloaded_path = await history_fetcher.download_media(message, file_path)
                    
                    if downloaded_path:
                        # Extract embeddings
                        embeddings, metadata = embedding_manager.extract_face_embeddings(downloaded_path)
                        
                        if embeddings:
                            # Add filename and message_id to metadata
                            for meta in metadata:
                                meta['filename'] = downloaded_path.name
                                meta['message_id'] = message.id
                            
                            all_embeddings.extend(embeddings)
                            all_metadata.extend(metadata)
                            
                            # Add to database
                            await db_manager.add_image(
                                chat_id=chat_id,
                                message_id=message.id,
                                file_id=file_id, # Using our constructed ID
                                file_path=str(downloaded_path),
                                file_size=downloaded_path.stat().st_size,
                                has_faces=True,
                                face_count=len(embeddings)
                            )
                            
                            face_count += len(embeddings)
                        else:
                             # Add to database even if no faces, to avoid re-downloading?
                             # Or just skip. Let's skip for now to save space.
                             pass
                        
                        processed_count += 1
                        
                        # Update status every 10 images
                        if processed_count % 10 == 0:
                            await status_message.edit_text(
                                f"🔄 Indexing in progress...\n"
                                f"Processed: {processed_count} images\n"
                                f"Faces found: {face_count}",
                                parse_mode=ParseMode.MARKDOWN
                            )
                            
                except Exception as e:
                    logger.error(f"Error processing message {message.id}: {e}")
                    error_count += 1

        await history_fetcher.stop()
        
        # Update database settings
        await db_manager.update_chat_settings(
            chat_id,
            last_index_date=datetime.now().isoformat(),
            total_images=processed_count,
            total_faces=face_count
        )
        
        # Save embeddings if any
        if all_embeddings:
            embedding_manager.save_embeddings_database(
                embeddings_path,
                all_embeddings,
                all_metadata
            )
        
        completion_message = f"""
✅ **Indexing Complete!**

**Results:**
• Images Processed: {processed_count}
• Faces Detected: {face_count}
• Errors: {error_count}

You can now use `/search` to find similar faces!

**Tip:** Reply to any photo with `/search` to find matches.
        """
        
        await status_message.edit_text(
            completion_message,
            parse_mode=ParseMode.MARKDOWN
        )
        
    except Exception as e:
        logger.error(f"Error during indexing: {e}")
        await status_message.edit_text(
            f"❌ An error occurred during indexing: {str(e)}\n\n"
            f"Please try again or contact the administrator.",
            parse_mode=ParseMode.MARKDOWN
        )


async def handle_new_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle new photos sent to the chat"""
    
    # Check if auto-indexing is enabled
    if not config.AUTO_INDEX_NEW_PHOTOS:
        return
    
    chat_id = update.effective_chat.id
    message_id = update.message.message_id
    
    if not update.message.photo:
        return
    
    try:
        # Download and index the photo
        chat_dir = config.DATA_DIR / f"chat_{chat_id}"
        db_path = chat_dir / "metadata.db"
        embeddings_path = chat_dir / "embeddings.npz"
        
        db_manager = DatabaseManager(db_path)
        await db_manager.initialize()
        
        embedding_manager = EmbeddingManager(
            model_name=config.MODEL_NAME,
            detector_backend=config.DETECTOR_BACKEND
        )
        
        downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)
        
        # Download photo
        photo = update.message.photo[-1]  # Get largest size
        file_path = await downloader.download_best_photo(
            update.message.photo,
            chat_id
        )
        
        # Extract embeddings
        embeddings, metadata = embedding_manager.extract_face_embeddings(file_path)
        
        if embeddings:
            # Add filename and message_id to metadata
            for meta in metadata:
                meta['filename'] = file_path.name
                meta['message_id'] = message_id
            
            # Append to database
            embedding_manager.append_to_database(
                embeddings_path,
                embeddings,
                metadata
            )
            
            # Add to metadata database
            await db_manager.add_image(
                chat_id=chat_id,
                message_id=message_id,
                file_id=photo.file_id,
                file_path=str(file_path),
                file_size=photo.file_size,
                has_faces=True,
                face_count=len(embeddings)
            )
            
            logger.info(f"Auto-indexed new photo with {len(embeddings)} faces")
        
    except Exception as e:
        logger.error(f"Error auto-indexing photo: {e}")
