from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode, ChatMemberStatus
import logging
from datetime import datetime
import asyncio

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

    if not await is_admin(update, context):
        await update.effective_message.reply_text("Only administrators can use this command.")
        return

    chat_id = update.effective_chat.id
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    db_path = chat_dir / "metadata.db"

    # Initialize managers
    db_manager = DatabaseManager(db_path)
    await db_manager.initialize()

    embedding_manager = EmbeddingManager(
        chat_id=chat_id,
        model_name=config.MODEL_NAME, 
        detector_backend=config.DETECTOR_BACKEND
    )
    await embedding_manager.initialize_db()

    downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)

    # Send initial status message
    status_message = await update.effective_message.reply_text(
        "Starting indexing process...\nThis may take a while depending on the number of images.",
        parse_mode=ParseMode.MARKDOWN,
    )

    processed_count = 0
    face_count = 0
    error_count = 0

    history_fetcher = None

    try:
        await status_message.edit_text(
            "Connected to Telegram. Fetching history...\nThis might take a while.",
            parse_mode=ParseMode.MARKDOWN,
        )

        # Initialize history fetcher
        history_fetcher = HistoryFetcher()
        await history_fetcher.start()

        # Get last indexed message ID for incremental indexing
        settings = await db_manager.get_chat_stats(chat_id)
        last_message_id = (
            (settings.get("last_indexed_message_id") or 0) if settings else 0
        )

        async for message in history_fetcher.iter_messages(
            chat_id, limit=config.MAX_IMAGES_PER_INDEX
        ):
            if message.id <= last_message_id:
                continue  # Skip already indexed messages

            if not message.photo:
                continue

            try:
                file_id = f"msg_{message.id}_{message.date.timestamp()}"
                chat_image_dir = downloader.get_chat_image_dir(chat_id)
                file_path = chat_image_dir / f"{file_id}.jpg"

                # Download image using Telethon client
                downloaded_path = await history_fetcher.download_media(
                    message, file_path
                )

                if not downloaded_path or not downloaded_path.exists():
                    error_count += 1
                    continue

                # Extract face embeddings (CPU-heavy → run in thread)
                embeddings, metadata = await asyncio.to_thread(
                    embedding_manager.extract_face_embeddings, downloaded_path
                )

                if embeddings:
                    for meta in metadata:
                        meta["filename"] = downloaded_path.name
                        meta["message_id"] = message.id

                    # Save to Vector DB
                    await embedding_manager.append_to_database(embeddings, metadata)

                    # Save to SQLite DB
                    await db_manager.add_image(
                        chat_id=chat_id,
                        message_id=message.id,
                        file_id=file_id,
                        file_path=str(downloaded_path),
                        file_size=downloaded_path.stat().st_size,
                        has_faces=True,
                        face_count=len(embeddings),
                    )

                    face_count += len(embeddings)

                processed_count += 1

                # Update status every 10 images
                if processed_count % 10 == 0:
                    try:
                        await status_message.edit_text(
                            f"Indexing in progress...\n"
                            f"Processed: {processed_count} images\n"
                            f"Faces found: {face_count}\n"
                            f"Errors: {error_count}",
                            parse_mode=ParseMode.MARKDOWN,
                        )
                    except Exception as e:
                        # Status update failed, but continue indexing
                        logger.warning(f"Status update failed: {e}, continuing indexing...")

            except Exception as e:
                logger.error(f"Error processing message {message.id}: {e}")
                error_count += 1

        # Update chat settings
        await db_manager.update_chat_settings(
            chat_id,
            last_indexed_message_id=max(message.id, last_message_id),
            last_index_date=datetime.now().isoformat(),
            total_images=await db_manager.get_image_count(chat_id),
            total_faces=face_count,
        )

        completion_message = f"""
        **Indexing Complete!**

        **Results:**
        • Images Processed: {processed_count}
        • Faces Detected: {face_count}
        • Errors: {error_count}

        You can now use `/search` to find similar faces!

        **Tip:** Reply to any photo with `/search` to find matches.
        """.strip()

        await status_message.edit_text(
            completion_message, parse_mode=ParseMode.MARKDOWN
        )

    except Exception as e:
        logger.error(f"Error during indexing: {e}")
        error_text = (
            f"An error occurred during indexing: {str(e)}\n\nPlease try again later."
        )
        try:
            await status_message.edit_text(error_text, parse_mode=ParseMode.MARKDOWN)
        except Exception:
            pass

    finally:
        # Always clean up
        if history_fetcher:
            try:
                await history_fetcher.stop()
            except Exception:
                pass


async def handle_new_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle new photos sent to the chat (auto-indexing)"""

    if not config.AUTO_INDEX_NEW_PHOTOS or not update.effective_message.photo:
        return

    chat_id = update.effective_chat.id
    message_id = update.effective_message.message_id
    photo = update.effective_message.photo[-1]  # Largest resolution

    try:
        chat_dir = config.DATA_DIR / f"chat_{chat_id}"
        db_path = chat_dir / "metadata.db"

        db_manager = DatabaseManager(db_path)
        await db_manager.initialize()

        embedding_manager = EmbeddingManager(
            chat_id=chat_id,
            model_name=config.MODEL_NAME, 
            detector_backend=config.DETECTOR_BACKEND
        )
        await embedding_manager.initialize_db()

        downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)

        # Download photo
        file_path = await downloader.download_best_photo(update.effective_message.photo, chat_id)
        if not file_path:
            return

        # Extract embeddings in thread
        embeddings, metadata = await asyncio.to_thread(
            embedding_manager.extract_face_embeddings, file_path
        )

        if embeddings:
            for meta in metadata:
                meta["filename"] = file_path.name
                meta["message_id"] = message_id

            # Append to embeddings database (async)
            await embedding_manager.append_to_database(
                embeddings,
                metadata,
            )

        # Save to metadata DB
        await db_manager.add_image(
            chat_id=chat_id,
            message_id=message_id,
            file_id=photo.file_id,
            file_path=str(file_path),
            file_size=getattr(photo, "file_size", 0),
            has_faces=bool(embeddings),
            face_count=len(embeddings or []),
        )

        logger.info(
            f"Auto-indexed photo {message_id} with {len(embeddings or [])} face(s)"
        )

    except Exception as e:
        logger.error(f"Error auto-indexing photo {message_id}: {e}")
