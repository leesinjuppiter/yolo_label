@echo off
setlocal
cd /d "%~dp0"
"..\..\..\.venv\Scripts\python.exe" -B -X utf8 export_review.py
pause
endlocal
