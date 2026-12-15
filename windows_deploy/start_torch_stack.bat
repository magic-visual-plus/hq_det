@echo off
REM start_torch_stack.bat - detached V183 torch backend (18996) + capture proxy (18900)
set BACKEND=D:\magic_fox_ai_10_31\resources\backend
set LOGDIR=C:\workspace\hq_det\windows_deploy
start "TORCH_18996" /min cmd /c "%BACKEND%\python.exe %LOGDIR%\torch_main_18996.py > %LOGDIR%\torch_service_18996.log 2>&1"
ping -n 2 127.0.0.1 >nul
start "PROXY_18900" /min cmd /c "%BACKEND%\python.exe %LOGDIR%\capture_proxy_18900.py > %LOGDIR%\capture_proxy_18900.log 2>&1"
echo [start_torch_stack] launched torch backend 18996 + capture proxy 18900 (detached)
