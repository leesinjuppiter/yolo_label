@echo off
setlocal
cd /d "%~dp0"
"..\..\..\.venv\Scripts\python.exe" -B -c "from pathlib import Path; import uuid; Path('stop-5198.signal').write_bytes(uuid.uuid4().bytes)"
echo Stop requested for the isolated port 5198 review server.
endlocal
