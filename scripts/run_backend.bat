@echo off
cd /d "%~dp0.."

if not exist .venv\Scripts\python.exe (
    echo Python virtual environment not found.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

python -m uvicorn backend.main:app --reload

pause
