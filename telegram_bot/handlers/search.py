from telegram import Update, InputMediaPhoto, InlineKeyboardButton, InlineKeyboardMarkup, Message
import uuid
from telegram.error import BadRequest
from telegram.ext import ContextTypes
from telegram.constants import ParseMode
from pathlib import Path
from core.database import DatabaseManager
from core.embeddings import EmbeddingManager
import logging
import asyncio

import config


logger = logging.getLogger(__name__)

# Store pending searches for users who haven't started the bot
# Token -> {chat_id, user_id, photo_file_id, origin_message_id, reply_to_message_id}
PENDING_SEARCHES = {}


async def execute_search(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    user_id: int,
    photo_file_id: str,
    status_message: Message,
    reply_to_message_id: int = None
):
    """Background task to perform the actual search"""
    chat_dir = config.DATA_DIR / f"chat_{chat_id}"
    db_path = chat_dir / "metadata.db"

    try:
        # Initialize managers
        db_manager = DatabaseManager(db_path)
        await db_manager.initialize()

        embedding_manager = EmbeddingManager(
            chat_id=chat_id,
            model_name=config.MODEL_NAME, 
            detector_backend=config.DETECTOR_BACKEND
        )
        await embedding_manager.initialize_db()

        # Download query photo
        temp_dir = config.TEMP_DIR
        temp_dir.mkdir(exist_ok=True, parents=True)

        query_path = temp_dir / f"query_{photo_file_id}.jpg"
        file = await context.bot.get_file(photo_file_id)
        await file.download_to_drive(query_path)

        # Update status
        try:
            await status_message.edit_text(
                "🔍 Analyzing image and searching...", parse_mode=ParseMode.MARKDOWN
            )
        except Exception as e:
            # Status update failed (timeout/network), but continue processing
            logger.warning(f"Status update failed: {e}, continuing search...")

        # Search for matches (search_faces is async and handles threading internally)
        matches = await embedding_manager.search_faces(
            query_image_path=query_path,
            threshold=config.SIMILARITY_THRESHOLD,
            top_k=config.MAX_SEARCH_RESULTS,
        )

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

        # Helper function to fix chat_id for message links
        def get_message_link(chat_id: int, message_id: int) -> str:
            """Generate proper Telegram message link"""
            # For supergroups/channels, remove -100 prefix
            if str(chat_id).startswith('-100'):
                link_chat_id = str(chat_id)[4:]  # Remove -100 prefix
            else:
                link_chat_id = str(abs(chat_id))
            return f"https://t.me/c/{link_chat_id}/{message_id}"

        # Group matches by query face if multiple faces detected
        query_face_count = high_confidence_matches[0].get('query_face_count', 1) if high_confidence_matches else 1
        
        # Telegram message limit
        MAX_MESSAGE_LENGTH = 4000  # Leave some buffer
        
        if query_face_count > 1:
            # Multiple faces in query - group results by face
            results_text = f"✅ **Found {len(high_confidence_matches)} match(es) for {query_face_count} faces!**\n\n"
            
            # Group matches by query_face_index
            from collections import defaultdict
            matches_by_face = defaultdict(list)
            for match in high_confidence_matches:
                face_idx = match.get('query_face_index', 0)
                matches_by_face[face_idx].append(match)
            
            # Format results grouped by face
            media_group = []
            messages_to_send = [results_text]
            current_message = ""
            
            for face_idx in sorted(matches_by_face.keys()):
                face_matches = matches_by_face[face_idx]
                face_header = f"**🔍 Results for Face #{face_idx + 1}:** ({len(face_matches)} matches)\n"
                
                # Check if adding header would exceed limit
                if len(messages_to_send[-1] + current_message + face_header) > MAX_MESSAGE_LENGTH:
                    messages_to_send.append(current_message)
                    current_message = face_header
                else:
                    current_message += face_header
                
                for idx, match in enumerate(face_matches[:config.MAX_SEARCH_RESULTS], 1):
                    confidence_pct = match["confidence"] * 100
                    filename = match["filename"]
                    message_id = filename_to_message.get(filename, 0)
                    
                    # Build result line
                    line = f"  {idx}. Confidence: **{confidence_pct:.1f}%**"
                    if message_id:
                        link = get_message_link(chat_id, message_id)
                        line += f" - [View]({link})"
                    line += "\n"
                    
                    # Check if adding line would exceed limit
                    if len(messages_to_send[-1] + current_message + line) > MAX_MESSAGE_LENGTH:
                        messages_to_send.append(current_message)
                        current_message = line
                    else:
                        current_message += line
                    
                    # Add to media group
                    image_path = chat_dir / "images" / filename
                    if image_path.exists():
                        try:
                            media_group.append(
                                InputMediaPhoto(
                                    media=open(image_path, "rb"),
                                    caption=f"Face #{face_idx + 1} - Match #{idx} ({confidence_pct:.1f}%)",
                                )
                            )
                        except Exception as e:
                            logger.error(f"Error adding image: {e}")
                
                current_message += "\n"  # Blank line between face groups
            
            # Add remaining text
            if current_message.strip():
                messages_to_send.append(current_message)
                
        else:
            # Single face in query - use original format
            results_text = f"✅ **Found {len(high_confidence_matches)} match(es)!**\n\n"
            
            media_group = []
            messages_to_send = [results_text]
            current_message = ""
            
            for idx, match in enumerate(
                high_confidence_matches[: config.MAX_SEARCH_RESULTS], 1
            ):
                confidence_pct = match["confidence"] * 100
                filename = match["filename"]
                message_id = filename_to_message.get(filename, 0)

                # Build result line
                line = f"{idx}. Confidence: **{confidence_pct:.1f}%**"
                if message_id:
                    link = get_message_link(chat_id, message_id)
                    line += f" - [View Message]({link})"
                line += "\n"
                
                # Check if adding line would exceed limit
                if len(messages_to_send[-1] + current_message + line) > MAX_MESSAGE_LENGTH:
                    messages_to_send.append(current_message)
                    current_message = line
                else:
                    current_message += line

                # Send original matched images (no bounding boxes on results)
                image_path = chat_dir / "images" / filename
                if image_path.exists():
                    try:
                        media_group.append(
                            InputMediaPhoto(
                                media=open(image_path, "rb"),
                                caption=f"Match #{idx} - {confidence_pct:.1f}% confidence",
                            )
                        )
                    except Exception as e:
                        logger.error(f"Error adding image to media group: {e}")
            
            # Add remaining text
            if current_message.strip():
                messages_to_send.append(current_message)

        # Send all text messages
        for msg_idx, msg_text in enumerate(messages_to_send):
            if msg_idx == 0:
                # Edit the status message with first part
                await status_message.edit_text(
                    msg_text, parse_mode=ParseMode.MARKDOWN, disable_web_page_preview=True
                )
            else:
                # Send additional messages
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=msg_text,
                    parse_mode=ParseMode.MARKDOWN,
                    disable_web_page_preview=True,
                    reply_to_message_id=reply_to_message_id
                )

        # Send media groups privately to the user (not in group to avoid duplicates)
        if media_group:
            # user_id is already passed in
            chunk_size = 10
            sent_privately = False
            
            for i in range(0, len(media_group), chunk_size):
                chunk = media_group[i:i + chunk_size]
                try:
                    await context.bot.send_media_group(chat_id=user_id, media=chunk)
                    sent_privately = True
                except (BadRequest, Exception) as e:
                    error_msg = str(e).lower()
                    if "chat not found" in error_msg or "bot was blocked" in error_msg or "can't initiate conversation" in error_msg or "forbidden" in error_msg:
                        # User hasn't started chat with bot - show inline button
                        bot_info = await context.bot.get_me()
                        start_button = InlineKeyboardMarkup([
                            [InlineKeyboardButton(
                                "▶️ Start Chat with Bot",
                                url=f"https://t.me/{bot_info.username}?start=search"
                            )]
                        ])
                        await context.bot.send_message(
                            chat_id=chat_id,
                            text="💡 To receive image previews privately, please start a chat with me first!",
                            reply_markup=start_button,
                            reply_to_message_id=reply_to_message_id
                        )
                        break
                    else:
                        logger.error(f"Error sending private media group chunk {i//chunk_size + 1}: {e}")
            
            # Notify in group that previews were sent privately
            if sent_privately:
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=f"📬 Sent {len(media_group)} image preview(s) to your private chat!",
                    parse_mode=ParseMode.MARKDOWN,
                    reply_to_message_id=reply_to_message_id
                )

        logger.info(f"Search completed: found {len(high_confidence_matches)} matches")

    except Exception as e:
        logger.error(f"Error during search: {e}")
        try:
            await status_message.edit_text(
                f"❌ An error occurred during search: {str(e)}\n\n"
                f"This might be a temporary issue. Please try again.\n"
                f"If the problem persists, contact the administrator.",
                parse_mode=ParseMode.MARKDOWN,
            )
        except Exception:
            # If we can't even send error message, log it
            logger.error("Failed to send error message to user")


async def search_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /search command - search for similar faces"""

    # Check if this is a reply to a photo
    if not update.effective_message.reply_to_message or not update.effective_message.reply_to_message.photo:
        await update.effective_message.reply_text(
            "❌ Please reply to a photo with `/search` to find similar faces.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    user_id = update.effective_user.id
    chat_id = update.effective_chat.id
    photo_file_id = update.effective_message.reply_to_message.photo[-1].file_id
    reply_to_message_id = update.effective_message.message_id
    
    # Pre-check: Can we DM this user?
    try:
        # Try to send a chat action (typing) to the user privately
        # This is a lightweight check that doesn't send an actual message
        await context.bot.send_chat_action(chat_id=user_id, action="typing")
    except Exception as e:
        error_msg = str(e).lower()
        if "forbidden" in error_msg or "can't initiate" in error_msg or "chat not found" in error_msg:
            # User hasn't started chat with bot - show inline button
            # We need to send message first to get its ID, then update button with deep link containing the ID
            
            # Send initial message
            prompt_msg = await update.effective_message.reply_text(
                "💡 To receive image previews privately, please start a chat with me first!\n\n"
                "After clicking the button and pressing START, I will automatically send you the results.",
                parse_mode=ParseMode.MARKDOWN,
            )
            
            # Create deep link with token to allow auto-run
            token = str(uuid.uuid4())
            PENDING_SEARCHES[token] = {
                'chat_id': chat_id,
                'user_id': user_id,
                'photo_file_id': photo_file_id,
                'origin_message_id': prompt_msg.message_id,
                'reply_to_message_id': reply_to_message_id
            }
            
            payload = f"search_{token}"
            
            bot_info = await context.bot.get_me()
            start_button = InlineKeyboardMarkup([
                [InlineKeyboardButton(
                    "▶️ Start Chat with Bot",
                    url=f"https://t.me/{bot_info.username}?start={payload}"
                )]
            ])
            
            # Update message with the button
            await prompt_msg.edit_reply_markup(reply_markup=start_button)
            return
        # Other errors - continue with search anyway
        logger.warning(f"Pre-check DM failed with unexpected error: {e}")

    # Send immediate processing message
    status_message = await update.effective_message.reply_text(
        "🔍 Processing your search request...", parse_mode=ParseMode.MARKDOWN
    )

    # Run search in background task (non-blocking)
    asyncio.create_task(execute_search(
        context=context,
        chat_id=chat_id,
        user_id=user_id,
        photo_file_id=photo_file_id,
        status_message=status_message,
        reply_to_message_id=reply_to_message_id
    ))
