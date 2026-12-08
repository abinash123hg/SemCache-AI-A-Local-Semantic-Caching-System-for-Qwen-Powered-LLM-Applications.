@echo off
cd /d "%~dp0"
set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Ollama"

if not exist venv python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull nomic-embed-text

rem --reload: edits saved in VS Code restart the server by themselves
start "SemCache Backend" cmd /k venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000 --reload --reload-dir backend

:wait
timeout /t 2 >nul
curl -s -o nul http://127.0.0.1:8000/stats
if errorlevel 1 goto wait

start http://127.0.0.1:8000

set "DBB=%ProgramFiles%\DB Browser for SQLite\DB Browser for SQLite.exe"
if exist "%DBB%" (start "" "%DBB%" "%~dp0data\semcache.db") else echo DB Browser for SQLite not found
pause
