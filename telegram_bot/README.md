# Telegram Image Search Bot

A Telegram bot that indexes images from group chats/channels and allows users to search for similar faces using advanced face recognition.

## Features

- 🔍 **Face Recognition Search**: Find matching faces across all indexed images
- 📸 **Automatic Indexing**: Index all images from a Telegram chat
- 🎯 **High Accuracy**: Uses ArcFace model with RetinaFace detection
- 👥 **Multi-Face Support**: Detects and matches multiple faces per image
- 📊 **Statistics**: View database stats and indexing progress
- 🔒 **Admin Controls**: Only admins can trigger indexing operations

## Quick Start

### 1. Prerequisites

- Python 3.8+
- Telegram Bot Token (get from [@BotFather](https://t.me/BotFather))

### 2. Installation

```bash
# Install bot-specific dependencies
cd telegram_bot
pip install -r requirements_bot.txt

# Also install main project dependencies if not already installed
cd ..
pip install -r requirements.txt
```

### 3. Configuration

Create a `.env` file in the `telegram_bot` directory:

```bash
cp .env.example .env
```

Edit `.env` and add your bot token:

```
TELEGRAM_BOT_TOKEN=your_bot_token_here
```

### 4. Run the Bot

```bash
cd telegram_bot
python bot.py
```

## Usage

### Setup in a Group/Channel

1. Add the bot to your Telegram group or channel
2. Grant admin permissions (to read messages and access media)
3. Send `/start` to see the welcome message

### Commands

#### For Admins:
- `/index` - Index all images in the chat (creates searchable database)
- `/stats` - Show database statistics

#### For Everyone:
- `/search` - Reply to a photo to find similar faces
- `/help` - Show help message

### Example Workflow

1. **Index images** (Admin only):
   ```
   /index
   ```
   The bot will process all images and extract face embeddings.

2. **Search for a face**:
   - Upload or forward a photo to the chat
   - Reply to that photo with `/search`
   - Bot will return top 5 matches with confidence scores

## Configuration Options

Edit `config.py` to customize:

```python
# Face Recognition Settings
MODEL_NAME = "ArcFace"  # Or "Facenet512" for faster processing
DETECTOR_BACKEND = "retinaface"  # Or "opencv" for speed
SIMILARITY_THRESHOLD = 0.4  # Lower = stricter matching

# Indexing Settings
MAX_IMAGES_PER_INDEX = 2000
BATCH_SIZE = 25
MAX_FILE_SIZE_MB = 20

# Search Settings
MAX_SEARCH_RESULTS = 5
MIN_CONFIDENCE = 0.6
```

## Project Structure

```
telegram_bot/
├── bot.py                 # Main bot application
├── config.py              # Configuration settings
├── requirements_bot.txt   # Bot dependencies
├── .env.example           # Environment template
├── handlers/
│   ├── commands.py        # Basic commands (/start, /help, /stats)
│   ├── indexing.py        # Image indexing handler
│   └── search.py          # Face search handler
├── core/
│   ├── database.py        # SQLite metadata management
│   ├── embeddings.py      # Face embedding extraction and search
│   └── downloader.py      # Telegram image downloader
└── data/                  # Bot data (auto-created)
    └── chat_<id>/         # Per-chat storage
        ├── images/        # Downloaded images
        ├── metadata.db    # SQLite database
        └── embeddings.npz # Face embeddings
```

## How It Works

1. **Indexing Phase**:
   - Bot downloads all images from chat history
   - Extracts face embeddings using DeepFace + ArcFace
   - Stores embeddings in NumPy compressed format
   - Saves metadata (message IDs, file paths) in SQLite

2. **Search Phase**:
   - User uploads a query image
   - Bot extracts face embeddings from query
   - Compares against database using cosine similarity
   - Returns top matches with confidence scores

## Technical Details

- **Face Recognition Model**: ArcFace (512-dimensional embeddings)
- **Face Detection**: RetinaFace (high accuracy)
- **Similarity Metric**: Cosine distance
- **Database**: SQLite (metadata) + NPZ (embeddings)
- **Framework**: python-telegram-bot v20+

## Limitations

⚠️ **Important**: Due to Telegram API limitations, the bot can only access messages sent AFTER it was added to the group.

**Workarounds**:
- Forward old images to the chat to index them
- Use Telegram's export feature for historical data

## Privacy & Security

- Images are stored locally on your server
- Only chat admins can trigger indexing
- Each chat's data is isolated
- No data is shared between chats

## Troubleshooting

### Bot doesn't respond
- Check if bot token is correct in `.env`
- Verify bot is added to the group
- Ensure bot has admin permissions

### No images indexed
- Bot needs to be in the chat when images are sent
- Check file size limits in `config.py`
- Review logs for error messages

### Poor search results
- Adjust `SIMILARITY_THRESHOLD` in `config.py`
- Try using clearer photos
- Ensure faces are visible in both query and indexed images

## Performance

- **Indexing**: ~2-3 seconds per image (with RetinaFace)
- **Search**: ~0.1-0.5 seconds for 100-1000 images
- **Storage**: ~500KB per 1000 face embeddings

## Future Enhancements

- [ ] FAISS integration for faster search (large datasets)
- [ ] Video frame extraction and indexing
- [ ] Face clustering (group similar faces)
- [ ] OCR for text in images
- [ ] Web dashboard for management
- [ ] Cloud storage integration

## License

This project uses existing face recognition code and extends it for Telegram bot functionality.

## Support

For issues or questions, please check the logs or open an issue on the project repository.
