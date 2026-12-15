@echo off
REM ============================================================
REM  switch_service.bat  —  quick swap between TRT fp16 and torch
REM  services on port 18900 (magic_fox DET0308 detector host).
REM
REM  Usage:
REM    switch_service.bat trt      stop current, start TRT fp16 DET0308 (concurrency 4)
REM    switch_service.bat v183     stop current, start TRT fp16 V183 DET0307 Swin-L (13 cls)
REM    switch_service.bat torch    stop TRT, start torch fp32 (ml_main.py)
REM    switch_service.bat status   show who owns 18900 + health
REM    switch_service.bat stop     stop whatever is on 18900
REM
REM  Config:
REM    TRT_MAX_CONCURRENCY — default 4 (measured best on 4080: 28 img/s)
REM
REM  NOTE: on this Windows build netstat may not list LISTENING sockets
REM  of these services, so the owner is also found by process cmdline
REM  match (ml_main.py / trt_service_det0308_mt.py).
REM ============================================================
setlocal enabledelayedexpansion
set PORT=18900
set BACKEND=D:\magic_fox_ai_10_31\resources\backend
set TRT_SCRIPT=C:\workspace\hq_det\windows_deploy\trt_service_det0308_mt.py
set LOGDIR=C:\workspace\hq_det\windows_deploy
if "%TRT_MAX_CONCURRENCY%"=="" set TRT_MAX_CONCURRENCY=4

if "%~1"=="" (set ARG=status) else (set ARG=%~1)

if /i "%ARG%"=="status" goto status
if /i "%ARG%"=="stop"   goto stop
if /i "%ARG%"=="trt"    goto swap
if /i "%ARG%"=="torch"  goto swap
if /i "%ARG%"=="v183"   goto swap
echo unknown arg: %ARG%  (use trt ^| torch ^| status ^| stop)
exit /b 1

:swap
call :get_pid
if not "!PID!"=="" (
    echo [swap] stopping current service on %PORT% ^(pid !PID!^)...
    call :stop_pid !PID!
) else (
    echo [swap] port %PORT% free.
)
if /i "%ARG%"=="trt" (
    echo [swap] starting TRT fp16 service on %PORT% (max_concurrency=%TRT_MAX_CONCURRENCY%)...
    start "TRT_18900" /min cmd /c "set TRT_PORT=%PORT%&& set TRT_MAX_CONCURRENCY=%TRT_MAX_CONCURRENCY%&& %BACKEND%\python.exe %TRT_SCRIPT% > %LOGDIR%\trt_service_18900.log 2>&1"
) else if /i "%ARG%"=="v183" (
    echo [swap] starting V183 DET0307 Swin-L TRT fp16 service on %PORT%...
    call "%~dp0start_v183.bat"
) else (
    echo [swap] starting torch fp32 service on %PORT%...
    start "TORCH_18900" /min cmd /c "%BACKEND%\python.exe %BACKEND%\ml_main.py > %LOGDIR%\torch_service_18900.log 2>&1"
)
call :wait_health
goto status

:stop
call :get_pid
if not "!PID!"=="" (
    call :stop_pid !PID!
) else (
    echo port %PORT% already free.
)
exit /b 0

:status
call :get_pid
if "!PID!"=="" (
    echo [status] port %PORT%: no service process found
) else (
    echo [status] port %PORT%: pid=!PID!
    for /f "tokens=* usebackq" %%c in (`powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter 'ProcessId=!PID!').CommandLine"`) do echo [status] cmd: %%c
)
curl -s -m 3 "http://127.0.0.1:%PORT%/health" 2>nul | findstr "status" >nul 2>&1 && (
    echo [status] health: ok ^(trt^)
) || (
    curl -s -m 3 "http://127.0.0.1:%PORT%/" 2>nul | findstr "." >nul 2>&1 && (
        echo [status] health: responding ^(torch or other^)
    ) || (
        echo [status] health: no response
    )
)
exit /b 0

:get_pid
set PID=
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":%PORT% " ^| findstr LISTENING') do (
    if "%%p" NEQ "0" set PID=%%p
)
if not "!PID!"=="" exit /b 0
for /f "delims=" %%p in ('powershell -NoProfile -Command "(Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue).OwningProcess" 2^>nul') do (
    if "%%p" NEQ "" set PID=%%p
)
if not "!PID!"=="" exit /b 0
for /f "delims=" %%p in ('powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object {$_.CommandLine -match 'python.*[A-Za-z]:[\\/].*(ml_main\.py|trt_service_det0308_mt\.py)'} | Select-Object -Last 1 -ExpandProperty ProcessId" 2^>nul') do set PID=%%p
exit /b 0

:stop_pid
taskkill /F /PID %1 >nul 2>&1
ping -n 3 127.0.0.1 >nul
exit /b 0

:wait_health
set TRIES=0
:wait_loop
set /a TRIES+=1
if %TRIES% GTR 60 (
    echo [swap] WARNING: no health response after 120s — check log in %LOGDIR%
    exit /b 1
)
curl -s -m 2 "http://127.0.0.1:%PORT%/" 2>nul | findstr "." >nul 2>&1 && (
    echo [swap] service responding after ~!TRIES!x2s.
    exit /b 0
)
ping -n 3 127.0.0.1 >nul
goto wait_loop
