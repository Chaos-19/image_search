#!/bin/bash

# Telegram Image Search Bot - Setup Script

echo "🤖 Telegram Image Search Bot - Setup"
echo "====================================="
echo""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Check if virtualenv exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install main project dependencies
echo "📥 Installing main dependencies..."
cd ..
pip install -q -r requirements.txt
echo "✓ Main dependencies installed"

# Install bot dependencies  
echo "📥 Installing bot dependencies..."
cd telegram_bot
pip install -q -r requirements_bot.txt
echo "✓ Bot dependencies installed"

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your TELEGRAM_BOT_TOKEN"
else
    echo "✓ .env file already exists"
fi

# Create data directories
echo "📁 Creating data directories..."
mkdir -p data/temp
echo "✓ Data directories created"

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your Telegram bot token"
echo "2. Run the bot: python bot.py"
echo "3. Add bot to a Telegram group/channel"
echo "4. Use /index to start indexing images"
echo ""
