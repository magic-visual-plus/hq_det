@echo off
REM ============================================================
REM  start_v183.bat — start V183 DET0307 Swin-L TRT fp16 service
REM  (13 classes, conf 0.286) on port 18900, detached window.
REM  Used by switch_service.bat v183; can also run standalone.
REM ============================================================
set BACKEND=D:\magic_fox_ai_10_31\resources\backend
set LOGDIR=C:\workspace\hq_det\windows_deploy
if "%TRT_PORT%"=="" set TRT_PORT=18900
REM V183 b1 engine is serialized ~127ms/img: con4=5.3 img/s, con8=7.3 img/s (optimal), con12 no gain
if "%TRT_MAX_CONCURRENCY%"=="" set TRT_MAX_CONCURRENCY=8
set TRT_CKPT=%BACKEND%\ckpts\predict\3fbfc251-c41c-4310-bf6b-e048a84db554.pt
set TRT_PLAN=%BACKEND%\trt_models\3fbfc251-c41c-4310-bf6b-e048a84db554_2048x2048_fp16.plan
set TRT_CLASSES=%BACKEND%\trt_models\classes_v183.json
set TRT_MODEL_NAME=det0307_v183_trt_fp16_b1
set TRT_CONF=0.286
start "TRT_18900" /min cmd /c "%BACKEND%\python.exe %LOGDIR%\trt_service_det0308_mt.py > %LOGDIR%\trt_service_18900.log 2>&1"
echo [start_v183] launched on port %TRT_PORT% (plan=V183 fp16, classes=13, conf=%TRT_CONF%)
