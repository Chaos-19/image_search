from telegram import Update, InputMediaPhoto
from telegram.error import BadRequest
from telegram.ext import ContextTypes
from telegram.constants import ParseMode
from pathlib import Path
from core.database import DatabaseManager
from core.embeddings import EmbeddingManager
from core.downloader import ImageDownloader
from core.queue_manager import QueueManager
import logging
import asyncio

import config
import logging

logger = logging.getLogger(__name__)


async def search_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /search command - search for similar faces"""

    # Check if this is a reply to a photo
    if not update.message.reply_to_message or not update.message.reply_to_message.photo:
        await update.message.reply_text(
            "❌ Please reply to a photo with `/search` to find similar faces.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    chat_id = update.effective_chat.id
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    db_path = chat_dir / "metadata.db"
    embeddings_path = chat_dir / "embeddings.npz"

    # Check if database exists
    if not embeddings_path.exists():
        await update.message.reply_text(
            "❌ No image database found for this chat.\n\n"
            "An admin needs to run `/index` first to create the database.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    # Send processing message
    status_message = await update.message.reply_text(
        "🔍 Searching for similar faces...", parse_mode=ParseMode.MARKDOWN
    )

    try:
        # Initialize managers
        db_manager = DatabaseManager(db_path)
        await db_manager.initialize()

        embedding_manager = EmbeddingManager(
            model_name=config.MODEL_NAME, detector_backend=config.DETECTOR_BACKEND
        )

        downloader = ImageDownloader(config.DATA_DIR, config.MAX_FILE_SIZE_MB)

        # Download query photo
        query_photo = update.message.reply_to_message.photo[-1]
        temp_dir = config.TEMP_DIR
        temp_dir.mkdir(exist_ok=True, parents=True)

        query_path = temp_dir / f"query_{query_photo.file_id}.jpg"
        file = await query_photo.get_file()
        await file.download_to_drive(query_path)

        # Get queue manager
        queue_manager: QueueManager = context.bot_data.get("queue_manager")
        if not queue_manager:
            # Fallback
            queue_manager = QueueManager()
            context.bot_data["queue_manager"] = queue_manager

        user_id = update.effective_user.id

        # Acquire position in queue
        position, est_wait = await queue_manager.acquire(user_id)

        if position > 0:
            await status_message.edit_text(
                f"⚠️ System is busy.\n"
                f"**You are #{position} in queue.**\n"
                f"Est. wait time: ~{int(est_wait)}s",
                parse_mode=ParseMode.MARKDOWN,
            )

        # Wait for turn
        await queue_manager.wait_for_turn(user_id)

        try:
            # Update status when processing starts
            try:
                await status_message.edit_text(
                    "🔍 Searching for similar faces...", parse_mode=ParseMode.MARKDOWN
                )
            except BadRequest as e:
                if "Message is not modified" not in str(e):
                    raise e

            # Search for matches
            matches = await asyncio.to_thread(
                embedding_manager.search_faces,
                query_image_path=query_path,
                db_path=embeddings_path,
                threshold=config.SIMILARITY_THRESHOLD,
                top_k=config.MAX_SEARCH_RESULTS,
            )
        finally:
            queue_manager.release()

        # Clean up temp file
        if config.DELETE_TEMP_FILES and query_path.exists():
            query_path.unlink()

        if not matches:
            await status_message.edit_text(
                "❌ No matching faces found in the database.\n\n"
                "Try:\n"
                "• Using a clearer photo\n"
                "• Adjusting the search threshold\n"
                "• Making sure the person is in the indexed images",
                parse_mode=ParseMode.MARKDOWN,
            )
            return

        # Filter by minimum confidence
        high_confidence_matches = [
            m for m in matches if m["confidence"] >= config.MIN_CONFIDENCE
        ]

        if not high_confidence_matches:
            await status_message.edit_text(
                f"⚠️ Found {len(matches)} potential matches, but none with high confidence (>{config.MIN_CONFIDENCE:.0%}).\n\n"
                "The face might not be in the database, or the photo quality might be too different.",
                parse_mode=ParseMode.MARKDOWN,
            )
            return

        # Get all images from database to map filenames to message_ids
        all_images = await db_manager.get_images_by_chat(chat_id)
        filename_to_message = {
            Path(img["file_path"]).name: img["message_id"] for img in all_images
        }

        # Format results
        results_text = f"✅ **Found {len(high_confidence_matches)} match(es)!**\n\n"

        media_group = []
        for idx, match in enumerate(
            high_confidence_matches[: config.MAX_SEARCH_RESULTS], 1
        ):
            confidence_pct = match["confidence"] * 100
            filename = match["filename"]
            message_id = filename_to_message.get(filename, 0)

            results_text += f"{idx}. Confidence: **{confidence_pct:.1f}%**"
            if message_id:
                results_text += (
                    f" - [View Message](https://t.me/c/{abs(chat_id)}/{message_id})"
                )
            results_text += "\n"

            # Try to add to media group for preview
            image_path = chat_dir / "images" / filename
            if image_path.exists() and len(media_group) < 5:  #
                try:
                    media_group.append(
                        InputMediaPhoto(
                            media=open(image_path, "rb"),
                            caption=f"Match #{idx} - {confidence_pct:.1f}% confidence",
                        )
                    )
                except Exception as e:
                    logger.error(f"Error adding image to media group: {e}")

        # Send results
        await status_message.edit_text(
            results_text, parse_mode=ParseMode.MARKDOWN, disable_web_page_preview=True
        )

        # Send media group if we have images
        if media_group:
            try:
                await update.message.reply_media_group(media_group)
            except Exception as e:
                logger.error(f"Error sending media group: {e}")
                await update.message.reply_text(
                    "❌ Found matches but couldn't send preview images. "
                    "Use the message links above to view them."
                )

        logger.info(f"Search completed: found {len(high_confidence_matches)} matches")

    except Exception as e:
        logger.error(f"Error during search: {e}")
        await status_message.edit_text(
            f"❌ An error occurred during search: {str(e)}\n\n"
            f"Please try again or contact the administrator.",
            parse_mode=ParseMode.MARKDOWN,
        )
