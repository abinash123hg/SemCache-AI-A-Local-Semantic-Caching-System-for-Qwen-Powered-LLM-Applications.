@echo off
cd /d "%~dp0"
if not exist venv python -m venv venv
call venv\Scripts\activate.bat
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
start http://127.0.0.1:8000
python -m uvicorn backend.main:app --port 8000
pause
