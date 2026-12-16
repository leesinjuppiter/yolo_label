@echo off
setlocal
cd /d "%~dp0"
echo Rod segmentation review: http://127.0.0.1:5198/
echo Press Ctrl+C in this window to stop the review server.
"..\..\..\.venv\Scripts\python.exe" -B -X utf8 serve.py
if errorlevel 1 pause
endlocal
