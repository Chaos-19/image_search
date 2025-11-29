@echo off
REM Telegram Image Search Bot - Setup Script (Windows)

echo ================================
echo Telegram Image Search Bot - Setup
echo ================================
echo.

REM Check Python
python --version
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found! Please install Python 3.8+
    pause
    exit /b 1
)

REM Create virtual environment
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install main dependencies
echo Installing main dependencies...
cd ..
pip install -q -r requirements.txt
echo Main dependencies installed

REM Install bot dependencies
echo Installing bot dependencies...
cd telegram_bot
pip install -q -r requirements_bot.txt
echo Bot dependencies installed

REM Create .env file
if not exist ".env" (
    echo Creating .env file...
    copy .env.example .env
    echo.
    echo WARNING: Please edit .env and add your TELEGRAM_BOT_TOKEN
) else (
    echo .env file already exists
)

REM Create data directories
echo Creating data directories...
mkdir data 2>nul
mkdir data\temp 2>nul
echo Data directories created

echo.
echo ================================
echo Setup complete!
echo ================================
echo.
echo Next steps:
echo 1. Edit .env and add your Telegram bot token
echo 2. Run the bot: python bot.py
echo 3. Add bot to a Telegram group/channel
echo 4. Use /index to start indexing images
echo.
pause
