# -*- coding: utf-8 -*-
"""V183 Swin-L torch fp32 backend on port 18996 (production-equivalent ml_backend).

Mirrors ml_main.py but: port 18996, and production model_id f61c7c79 (the
model_pipeline_node object_detection nodes) is pinned to serve V183 Swin-L
(DET0307) weights — same behavior the TRT service had (all requests answered
with V183). Any future /api/load_model for that id also re-pins to V183.
"""
import os, sys

BACKEND = r"D:\magic_fox_ai_10_31\resources\backend"
V183_CKPT = os.path.join(BACKEND, "ckpts", "predict",
                         "3fbfc251-c41c-4310-bf6b-e048a84db554.pt")
PROD_MODEL_ID = "f61c7c79-4d47-44f5-96e9-7e45a1e65fde"

sys.path.insert(0, BACKEND)
os.environ.update({"ROOT_DIR": BACKEND, "HTTP_PORT": "18996",
                   "DETECTION_BATCH_SIZE": "4"})
os.chdir(BACKEND)

from ml_backend.model import ModelInfo, MODE
from ml_backend.predict.model_predictor_gateway import predictor_gateway

_orig_load_model = predictor_gateway.load_model

def load_model(model, sync=True):
    if model.model_id == PROD_MODEL_ID and (
            model.model_type != "DET0307" or model.checkpoint_path != V183_CKPT):
        print(f"[v183-pin] re-pinning {PROD_MODEL_ID} to V183 Swin-L "
              f"(requested type={model.model_type} ckpt={model.checkpoint_path})",
              flush=True)
        model = ModelInfo(model_id=PROD_MODEL_ID, model_type="DET0307",
                          checkpoint_path=V183_CKPT, mode=MODE.PREDICT)
    return _orig_load_model(model, sync=sync)

predictor_gateway.load_model = load_model

_orig_predict = predictor_gateway.predict
_orig_batch_predict = predictor_gateway.batch_predict

def predict(param):
    param.model_id = PROD_MODEL_ID
    return _orig_predict(param)

def batch_predict(param):
    param.model_id = PROD_MODEL_ID
    return _orig_batch_predict(param)

predictor_gateway.predict = predict
predictor_gateway.batch_predict = batch_predict

from ml_backend.app import run_http_server

print("starting V183 Swin-L torch backend on 18996 ...", flush=True)
run_http_server(port=18996)
