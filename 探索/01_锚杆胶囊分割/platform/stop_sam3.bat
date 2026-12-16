@echo off
setlocal
cd /d "%~dp0sam3"
"%USERPROFILE%\miniconda3\envs\yolo26obb\python.exe" -B -X utf8 -c "from pathlib import Path; import uuid; Path('stop-5199.signal').write_bytes(uuid.uuid4().bytes)"
echo Stop requested only for the SAM3 editor on port 5199.
endlocal
