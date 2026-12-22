# Image Search

Face-recognition image search in Python. Build a face-embedding database from a folder of photos, then find matching faces in new images using cosine similarity. Ships with a Telegram bot front end.

## What it does

- Extracts face embeddings with DeepFace (Facenet) and OpenCV
- Stores embeddings in a compact `.npz` database
- Matches faces by cosine distance with a configurable threshold
- Handles multiple faces per image and groups results per detected face
- Normalizes embeddings and filters low-quality faces before indexing
- Discards small, blurry or partial faces so they do not pollute the index

## Telegram bot

`telegram_bot/` is a full bot client:

- Index photos sent to the bot and search by sending an image
- Search history and per-user database
- Background queue for long indexing jobs
- Pluggable vector database: local NumPy adapter or Qdrant adapter (`core/vector_db/`)
- Unit tests for the adapters and vector DB layer

## Tech stack

Python, DeepFace, TensorFlow/Keras, OpenCV, NumPy, SciPy, python-telegram-bot 21, Qdrant (optional).

## Project layout

```
image_search.py            # core: create_face_database, search_faces
main.py                    # small entry script
advanced_face_search.py    # experiments with alignment and quality filters
face_search_witharch.py    # variant with an architecture focus
generic_search.py          # generic image search helper
detect_face.py             # single-face detection demo
detecte_multi.py           # multi-face detection demo
embedd.py                  # embedding utilities
face_database.npz          # prebuilt sample database
EXPRESSION_MATCHING_GUIDE.md
FACE_MATCHING_IMPROVEMENTS.md
telegram_bot/
  bot.py                   # bot entry point
  core/                    # embeddings, downloader, history, queue, vector_db
  handlers/                # commands, indexing, search
  tests/                   # adapter and vector db tests
tests/
```

## Getting started

Requirements: Python 3.10+, a webcam or image folder.

```bash
git clone https://github.com/Chaos-19/image_search.git
cd image_search
python -m venv venv
# Windows
venv\Scripts\activate
# Linux or macOS
source venv/bin/activate
pip install -r requirements.txt
```

Build a database and search:

```bash
mkdir images            # put your photos here
python main.py
```

Telegram bot:

```bash
cd telegram_bot
cp .env.example .env    # then set BOT_TOKEN
pip install -r requirements_bot.txt
python bot.py           # or run setup.sh / setup.bat
```

The optional Qdrant adapter needs a running Qdrant instance. The local adapter needs nothing.

## Notes

- TensorFlow is a heavy dependency. On a CPU-only machine, indexing is slow but works.
- Matching accuracy improves with aligned faces and normalized embeddings. See the two guide documents.

## Author

Kalkidan Getachew, [GitHub](https://github.com/Chaos-19)
