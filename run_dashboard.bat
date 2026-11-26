@echo off
REM Starts the PahiroWatch dashboard and opens it in the default browser.
REM Close this window (or press Ctrl+C) to stop the dashboard.
cd /d "%~dp0"
echo Starting PahiroWatch dashboard... the browser opens when it is ready.
REM open the browser only once the server is listening (up to 3 minutes)
start "" /b powershell -NoProfile -Command "for ($i=0; $i -lt 90; $i++) { if (Get-NetTCPConnection -LocalPort 8050 -State Listen -ErrorAction SilentlyContinue) { Start-Process 'http://127.0.0.1:8050'; break }; Start-Sleep 2 }"
".venv\Scripts\python.exe" -X utf8 14_dashboard.py %*
echo.
echo The dashboard has stopped. If you see an error above, send a screenshot of this window.
pause
