@echo off
REM Daily live update (IMERG rain, SMAP soil moisture, BIPAD -> data\live\).
REM Started by the Windows scheduled task "PahiroWatch live update" at 6:00 AM.
REM Log: data\live\live_update.log
cd /d D:\PahiroWatch
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe live_update.py
