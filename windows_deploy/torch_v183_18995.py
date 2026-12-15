# -*- coding: utf-8 -*-
"""V183 DET0307 Swin-L torch fp32 service (test instance, port 18995).

Same pipeline as production torch path: ml_backend DET03Predictor
(det03.py DET0307-0309 branch: resize long edge 2048 + pad square),
unpatched CUDA MDA operator. For torch-vs-TRT e2e comparison only.
"""
import base64, json, os, sys, time, uuid
import numpy as np
import cv2

os.environ.setdefault("ROOT_DIR", r"D:\magic_fox_ai_10_31\resources\backend")
os.environ.setdefault("HTTP_PORT", "18995")

from ml_backend.predict.algos.det03 import DET03Predictor
from ml_backend.model import ModelInfo, MODE
from ml_backend.util import decode_img_to_cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CKPT = r"D:\magic_fox_ai_10_31\resources\backend\ckpts\predict\3fbfc251-c41c-4310-bf6b-e048a84db554.pt"
PORT = int(os.environ.get("TORCH_V183_PORT", "18995"))
MODEL_NAME = "det0307_v183_torch_fp32"

print("loading torch model (V183 Swin-L)...", flush=True)
predictor = DET03Predictor(ModelInfo(model_id="3fbfc251-c41c-4310-bf6b-e048a84db554",
                                     model_type="DET0307",
                                     checkpoint_path=CKPT, mode=MODE.PREDICT))
predictor.load_model()
print("MODEL_READY", flush=True)

def to_json(pred_result):
    dets = []
    for inst in pred_result.predictions:
        pt = inst.points[0]
        dets.append({"name": inst.name, "confidence": float(inst.confidence),
                     "type": "bounding_box",
                     "points": [{"x": float(pt.x), "y": float(pt.y),
                                 "w": float(pt.w), "h": float(pt.h)}]})
    return dets

def decode_item(data, stype):
    stype = (stype or "network_b64").lower()
    if stype == "local_file":
        return data
    if "," in data[:64]:
        data = data.split(",", 1)[1]
    return decode_img_to_cv2(data)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/health"):
            self._send(200, {"status": "ok", "model": MODEL_NAME, "port": PORT})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
        except Exception as e:
            self._send(400, {"error": f"bad request: {e}"})
            return
        t0 = time.time()
        try:
            threshold = float(req.get("threshold", 0.286))
            rid = req.get("request_id") or str(uuid.uuid4())
            src = req.get("image_data")
            if isinstance(src, str):
                source = decode_item(src, req.get("source_type"))
                r = predictor.predict(source, threshold)
                self._send(200, {"request_id": rid, "model_name": MODEL_NAME,
                                 "predictions": to_json(r),
                                 "cost_ms": round((time.time() - t0) * 1000, 1)})
                return
            items = src or []
            results = []
            for it in items:
                source = decode_item(it.get("image_data", ""), it.get("source_type"))
                r = predictor.batch_predict([source], threshold)
                results.append({"predictions": to_json(r.results[0])})
            self._send(200, {"request_id": rid, "model_name": MODEL_NAME,
                             "results": results,
                             "cost_ms": round((time.time() - t0) * 1000, 1)})
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

if __name__ == "__main__":
    print(f"SERVE_READY http://0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
