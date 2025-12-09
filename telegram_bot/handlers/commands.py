from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode
from core.database import DatabaseManager
from handlers.search import execute_search, PENDING_SEARCHES
import asyncio

import logging


logger = logging.getLogger(__name__)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command"""

    # Check if user came from search deep link
    if context.args and context.args[0].startswith("search"):
        # User clicked the "Start Chat with Bot" button from a group search

        # Try to parse payload: search_{token}
        payload_parts = context.args[0].split("_")
        if len(payload_parts) >= 2:
            token = payload_parts[1]

            # Check if we have pending search data for this token
            if token in PENDING_SEARCHES:
                search_data = PENDING_SEARCHES.pop(token)
                origin_chat_id = search_data["chat_id"]
                origin_message_id = search_data["origin_message_id"]

                # Delete the prompt message in the group
                try:
                    await context.bot.delete_message(
                        chat_id=origin_chat_id, message_id=origin_message_id
                    )
                    logger.info(
                        f"Deleted prompt message {origin_message_id} in chat {origin_chat_id}"
                    )
                except Exception as e:
                    logger.warning(f"Failed to delete prompt message: {e}")

                # Send "Processing..." message to the group
                status_message = await context.bot.send_message(
                    chat_id=origin_chat_id,
                    text="🔍 **Processing your search request...**",
                    reply_to_message_id=search_data.get("reply_to_message_id"),
                    parse_mode=ParseMode.MARKDOWN,
                )

                # Execute the search
                asyncio.create_task(
                    execute_search(
                        context=context,
                        chat_id=origin_chat_id,
                        user_id=search_data["user_id"],
                        photo_file_id=search_data["photo_file_id"],
                        status_message=status_message,
                        reply_to_message_id=search_data.get("reply_to_message_id"),
                    )
                )

                await update.effective_message.reply_text(
                    "✅ **Connected!**\n\n"
                    "I'm processing your search now. You'll receive the results here shortly.",
                    parse_mode=ParseMode.MARKDOWN,
                )
                return

        await update.effective_message.reply_text(
            "✅ **Great! You're all set!**\n\n"
            "Now go back to the group and try `/search` again.\n"
            "I'll send the image previews here privately.",
            parse_mode=ParseMode.MARKDOWN,
        )
        logger.info(
            f"User {update.effective_user.id} started bot from search deep link"
        )
        return

    welcome_message = """
🔍 **Welcome to Image Search Bot!**

    I can help you search for faces and images within this chat's media.

    **How it works:**
    1. First, an admin must index the chat images using `/index`
    2. Then, send me a photo and use `/search` to find similar faces

    **Admin Commands:**
    • `/index` - Index all images in this chat
    • `/stats` - Show database statistics

    **Search Commands:**
    • `/search` - Reply to a photo to find similar faces
    • `/help` - Show this message

    **Note:** I need to be added to the chat and have permission to read messages and access media.

    Let's get started! An admin can run `/index` to begin.
    """

    await update.effective_message.reply_text(welcome_message, parse_mode=ParseMode.MARKDOWN)
    logger.info(f"Start command received from user {update.effective_user.id}")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command"""
    help_text = """
📖 **Image Search Bot - Help**

**Available Commands:**

**For Admins:**
• `/index` - Start indexing all images in the chat
  This will download and process all photos to create a searchable database.
  
• `/reindex` - Re-index all images (clears existing database)

• `/stats` - Show statistics about indexed images

**For Everyone:**
• `/search` - Reply to a photo to search for similar faces
  Example: Reply to any photo with `/search`
  
• `/help` - Show this help message

**How Face Search Works:**
1. Send a photo or forward one to the chat
2. Reply to that photo with `/search`
3. I'll find all matching faces in the chat's image database
4. You'll receive the top 5 matches with confidence scores

**Privacy Note:**
Images are stored locally and only accessible within this chat. Only admins can trigger indexing operations.

Need more help? Contact the bot administrator.
    """

    await update.effective_message.reply_text(help_text, parse_mode=ParseMode.MARKDOWN)


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /stats command - show database statistics"""
    from core.database import DatabaseManager
    from pathlib import Path
    import config

    chat_id = update.effective_chat.id
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    db_path = chat_dir / "metadata.db"

    if not db_path.exists():
        await update.effective_message.reply_text(
            "❌ No database found for this chat. Run `/index` first to create one.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    # Get stats from database
    db_manager = DatabaseManager(db_path)
    await db_manager.initialize()

    stats = await db_manager.get_chat_stats(chat_id)
    images = await db_manager.get_images_by_chat(chat_id, indexed_only=True)

    total_images = len(images)
    total_faces = sum(img.get("face_count", 0) for img in images)

    # Check if embeddings database exists
    embeddings_path = chat_dir / "embeddings.npz"
    embeddings_size = (
        embeddings_path.stat().st_size / 1024 / 1024 if embeddings_path.exists() else 0
    )

    stats_message = f"""
📊 **Chat Statistics**

**Images Indexed:** {total_images}
**Faces Detected:** {total_faces}
**Database Size:** {embeddings_size:.2f} MB

**Last Index:** {stats.get("last_index_date", "Never") if stats else "Never"}

Database is ready for searching! Use `/search` by replying to any photo.
    """

    await update.effective_message.reply_text(stats_message, parse_mode=ParseMode.MARKDOWN)


async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle errors"""
    logger.error(f"Update {update} caused error {context.error}")

    if update and update.effective_message:
        await update.effective_message.reply_text(
            "❌ An error occurred while processing your request. Please try again later."
        )
