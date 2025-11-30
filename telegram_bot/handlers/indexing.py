from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode, ChatMemberStatus
from pathlib import Path
import logging
from datetime import datetime
import asyncio

from core.queue_manager import QueueManager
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
        await update.message.reply_text("Only administrators can use this command.")
        return

    chat_id = update.effective_chat.id
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    db_path = chat_dir / "metadata.db"
    embeddings_path = chat_dir / "embeddings.npz"

    # Initialize managers
    db_manager = DatabaseManager(db_path)
    await db_manager.initialize()

    embedding_manager = EmbeddingManager(
        model_name=config.MODEL_NAME, detector_backend=config.DETECTOR_BACKEND
    )

    downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)

    # Send initial status message
    status_message = await update.message.reply_text(
        "Starting indexing process...\nThis may take a while depending on the number of images.",
        parse_mode=ParseMode.MARKDOWN,
    )

    all_embeddings = []
    all_metadata = []
    processed_count = 0
    face_count = 0
    error_count = 0

    history_fetcher = None
    user_id = update.effective_user.id

    try:
        # Get or create queue manager
        queue_manager: QueueManager = context.bot_data.get("queue_manager")
        if not queue_manager:
            queue_manager = QueueManager()
            context.bot_data["queue_manager"] = queue_manager

        # Acquire position in queue
        position, est_wait = await queue_manager.acquire(user_id)

        if position > 0:
            await status_message.edit_text(
                f"System is busy.\n"
                f"**You are #{position} in queue.**\n"
                f"Est. wait time: ~{int(est_wait)}s",
                parse_mode=ParseMode.MARKDOWN,
            )

        # Wait for our turn
        await queue_manager.wait_for_turn(user_id)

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
                continue  # Skip already indexed messages (optional: remove for full re-index)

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

                    all_embeddings.extend(embeddings)
                    all_metadata.extend(metadata)

                    # Save to Vector DB
                    # Note: append_to_database is now async wrapper around vector_db.upsert
                    # We can call it directly or via to_thread if it was sync, but it's async now.
                    # However, to_thread expects a sync function.
                    # Since append_to_database is async, we should await it directly.
                    # But wait, extract_face_embeddings is sync (CPU bound), so we keep that in to_thread.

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
                    await status_message.edit_text(
                        f"Indexing in progress...\n"
                        f"Processed: {processed_count} images\n"
                        f"Faces found: {face_count}\n"
                        f"Errors: {error_count}",
                        parse_mode=ParseMode.MARKDOWN,
                    )

            except Exception as e:
                logger.error(f"Error processing message {message.id}: {e}")
                error_count += 1

        # No need to save embeddings to .npz file anymore

        # Update chat settings
        await db_manager.update_chat_settings(
            chat_id,
            last_indexed_message_id=max(message.id, last_message_id),  # update progress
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
        except:
            pass

    finally:
        # Always clean up
        if history_fetcher:
            try:
                await history_fetcher.stop()
            except:
                pass

        # Release queue slot
        queue_manager = context.bot_data.get("queue_manager")
        if queue_manager:
            queue_manager.release()  # Sync method, no await needed


async def handle_new_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle new photos sent to the chat (auto-indexing)"""

    if not config.AUTO_INDEX_NEW_PHOTOS or not update.message.photo:
        return

    chat_id = update.effective_chat.id
    message_id = update.message.message_id
    photo = update.message.photo[-1]  # Largest resolution

    try:
        chat_dir = config.DATA_DIR / f"chat_{chat_id}"
        db_path = chat_dir / "metadata.db"
        # embeddings_path = chat_dir / "embeddings.npz" # No longer needed

        db_manager = DatabaseManager(db_path)
        await db_manager.initialize()

        embedding_manager = EmbeddingManager(
            chat_id=chat_id,
            model_name=config.MODEL_NAME,
            detector_backend=config.DETECTOR_BACKEND,
        )
        await embedding_manager.initialize_db()

        downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)

        # Download photo
        file_path = await downloader.download_best_photo(update.message.photo, chat_id)
        if not file_path:
            return

        # Queue management
        queue_manager: QueueManager = context.bot_data.get("queue_manager")
        if not queue_manager:
            queue_manager = QueueManager()
            context.bot_data["queue_manager"] = queue_manager

        user_id = update.effective_user.id
        await queue_manager.acquire(user_id)
        await queue_manager.wait_for_turn(user_id)

        try:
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

        finally:
            queue_manager.release()

    except Exception as e:
        logger.error(f"Error auto-indexing photo {message_id}: {e}")
