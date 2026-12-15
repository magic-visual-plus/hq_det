# -*- coding: utf-8 -*-
"""Patched-torch service instance on 18991 for TRT accuracy alignment.

Uses the production ml_backend pieces (decode_img_to_cv2 + patched
DET03Predictor) so channel/preprocess semantics match 18900 exactly.
Production 18900 stays untouched; this instance dies with the test.
"""
import base64, json, os, sys, time, uuid
import numpy as np
import cv2

os.environ.setdefault("ROOT_DIR", r"D:\magic_fox_ai_10_31\resources\backend")
os.environ.setdefault("HTTP_PORT", "18991")

from ml_backend.predict.algos.det03 import DET03Predictor
from ml_backend.model import ModelInfo, MODE
from ml_backend.util import decode_img_to_cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CKPT = r"D:\magic_fox_ai_10_31\resources\backend\ckpts\predict\18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234.pt"
PORT = int(os.environ.get("TORCH_PATCHED_PORT", "18991"))
MODEL_ID = "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234"

print("loading patched torch model...", flush=True)
predictor = DET03Predictor(ModelInfo(model_id=MODEL_ID, model_type="DET0308",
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
            self._send(200, {"status": "ok", "model": "det0308_torch_fp32_patched", "port": PORT})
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
            threshold = float(req.get("threshold", 0.3))
            rid = req.get("request_id") or str(uuid.uuid4())
            src = req.get("image_data")
            if isinstance(src, str):
                source = decode_item(src, req.get("source_type"))
                r = predictor.predict(source, threshold)
                self._send(200, {"request_id": rid, "model_name": "det0308_torch_fp32_patched",
                                 "predictions": to_json(r),
                                 "cost_ms": round((time.time() - t0) * 1000, 1)})
                return
            items = src or []
            results = []
            for it in items:
                source = decode_item(it.get("image_data", ""), it.get("source_type"))
                r = predictor.batch_predict([source], threshold)
                results.append({"predictions": to_json(r.results[0])})
            self._send(200, {"request_id": rid, "model_name": "det0308_torch_fp32_patched",
                             "results": results,
                             "cost_ms": round((time.time() - t0) * 1000, 1)})
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

if __name__ == "__main__":
    print(f"SERVE_READY http://0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
