@echo off
cd /d "%~dp0"
set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Ollama"

rem --- 1. Start Ollama if it is not running ---
curl -s -o nul http://127.0.0.1:11434
if errorlevel 1 start "Ollama" /min cmd /c ollama serve
:wait_ollama
timeout /t 2 >nul
curl -s -o nul http://127.0.0.1:11434
if errorlevel 1 goto wait_ollama

rem --- 2. Python packages and models ---
if not exist venv python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull nomic-embed-text

rem --- 3. Start the server in its own window ---
rem --reload: a file saved in VS Code restarts the server by itself
start "SemCache Backend" cmd /k venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000 --reload --reload-dir backend
:wait_server
timeout /t 2 >nul
curl -s -o nul http://127.0.0.1:8000/stats
if errorlevel 1 goto wait_server

rem --- 4. Open the website and the database ---
start http://127.0.0.1:8000

set "DBB=%ProgramFiles%\DB Browser for SQLite\DB Browser for SQLite.exe"
if not exist "%DBB%" set "DBB=%ProgramFiles(x86)%\DB Browser for SQLite\DB Browser for SQLite.exe"
if not exist "%DBB%" set "DBB=%LOCALAPPDATA%\Programs\DB Browser for SQLite\DB Browser for SQLite.exe"
if exist "%DBB%" (
    start "" "%DBB%" "%~dp0data\semcache.db"
) else (
    echo DB Browser for SQLite not found. Install it from https://sqlitebrowser.org
)
pause
