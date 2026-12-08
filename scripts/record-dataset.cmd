@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo VoiceAgent Python environment is missing. Set it up using README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m evaluation.end_to_end.record_dataset %*
if errorlevel 1 pause
