@echo off
setlocal
cd /d "%~dp0sam3"
"%USERPROFILE%\miniconda3\envs\yolo26obb\python.exe" -B -X utf8 start.py
if errorlevel 1 pause
endlocal
