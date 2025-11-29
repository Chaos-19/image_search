import asyncio
import os
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.sessions import StringSession

# Load environment variables
load_dotenv()

API_ID = os.getenv("TELEGRAM_API_ID")
API_HASH = os.getenv("TELEGRAM_API_HASH")
SESSION_STRING = os.getenv("TELEGRAM_SESSION_STRING")

async def main():
    print("Checking credentials...")
    if not API_ID or not API_HASH:
        print("❌ Error: TELEGRAM_API_ID or TELEGRAM_API_HASH not found in .env")
        return

    print(f"API_ID: {API_ID}")
    print(f"API_HASH: {API_HASH[:5]}...")
    
    if not SESSION_STRING:
        print("⚠️ No SESSION_STRING found. You might need to log in interactively.")
        client = TelegramClient('anon', API_ID, API_HASH)
    else:
        print("✅ SESSION_STRING found. Using stored session.")
        client = TelegramClient(StringSession(SESSION_STRING), API_ID, API_HASH)

    try:
        print("Connecting to Telegram...")
        await client.connect()
        
        if not await client.is_user_authorized():
            print("⚠️ User not authorized. Interactive login required.")
            # This will trigger interactive login if running in a terminal
            await client.start()
            
            # After login, print the session string so user can save it
            print("\n✅ Login successful!")
            print("Save this SESSION_STRING to your .env file to avoid logging in again:")
            print(StringSession.save(client.session))
        else:
            print("✅ User authorized!")
            me = await client.get_me()
            print(f"Logged in as: {me.first_name} (@{me.username})")

    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        await client.disconnect()

if __name__ == "__main__":
    asyncio.run(main())
