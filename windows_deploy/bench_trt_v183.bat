@echo off
REM bench_trt_v183.bat <concurrency> - detached TRT V183 bench instance on port 18990
set BACKEND=D:\magic_fox_ai_10_31\resources\backend
set LOGDIR=C:\workspace\hq_det\windows_deploy
set TRT_PORT=18990
set TRT_MAX_CONCURRENCY=%1
set TRT_CKPT=%BACKEND%\ckpts\predict\3fbfc251-c41c-4310-bf6b-e048a84db554.pt
set TRT_PLAN=%BACKEND%\trt_models\3fbfc251-c41c-4310-bf6b-e048a84db554_2048x2048_fp16.plan
set TRT_CLASSES=%BACKEND%\trt_models\classes_v183.json
set TRT_MODEL_NAME=det0307_v183_trt_fp16_b1
set TRT_CONF=0.286
start "TRT_18990" /min cmd /c "%BACKEND%\python.exe %LOGDIR%\trt_service_det0308_mt.py > %LOGDIR%\trt_service_18990.log 2>&1"
echo [bench_trt_v183] launched TRT V183 on 18990, TRT_MAX_CONCURRENCY=%TRT_MAX_CONCURRENCY%
