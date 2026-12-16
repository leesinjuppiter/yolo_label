@echo off
setlocal
cd /d "%~dp0"
"%USERPROFILE%\miniconda3\envs\yolo26obb\python.exe" -B -X utf8 review_replay.py
pause
endlocal
