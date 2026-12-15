#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""TRT HTTP service for DET0308 (Swin-T dino2) — model_sdk compatible.

Replaces the platform torch service (ml_main.py) on port 18900.
POST /api/predict        ModelPredictParam   (image_data: str, base64 or local path)
POST /api/batch_predict  ModelBatchPredictParam (image_data: List[ImageDataInfo])
GET  /health

Engine: fp16 batch=1, 2048x2048, built locally on target GPU (plan binds SM count).
For parallel testing keep torch service on 18900: set TRT_PORT=18990 before swap.
MT variant: threading.Lock around the shared TRT ctx / torch head so concurrent
requests serialize on the GPU section while CPU pre/post-processing overlaps.
"""
import base64, json, os, sys, time, uuid, threading
import numpy as np
import cv2
import torch
import tensorrt as trt

BASE = os.environ.get("TRT_BASE", r"D:\magic_fox_ai_10_31\resources\backend")
MODEL_DIR = os.path.join(BASE, "trt_models")
PLAN = os.environ.get("TRT_PLAN", os.path.join(MODEL_DIR, "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234_2048x2048_fp16.plan"))
CKPT = os.environ.get("TRT_CKPT", os.path.join(BASE, "ckpts", "predict", "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234.pt"))
CLASSES = json.load(open(os.environ.get("TRT_CLASSES", os.path.join(MODEL_DIR, "classes.json")), encoding="utf-8"))
H = W = 2048
CONF_DEFAULT = float(os.environ.get("TRT_CONF", "0.3"))
MODEL_NAME = os.environ.get("TRT_MODEL_NAME", "det0308_trt_fp16_b1")

# ---- export patches (same as offline pipeline; see TRT_DEPLOY.md pit 1/2) ----
import mmcv.ops.multi_scale_deform_attn as msda
class _PyMSDAFn:
    @staticmethod
    def apply(value, value_spatial_shapes, level_start_index,
              sampling_locations, attention_weights, im2col_step=None):
        return msda.multi_scale_deformable_attn_pytorch(
            value, value_spatial_shapes, sampling_locations, attention_weights)
msda.MultiScaleDeformableAttnFunction = _PyMSDAFn
import fairscale.nn.checkpoint.checkpoint_activations as _fsc
def _passthrough(original_forward, weak_self, offload_to_cpu, *args, **kwargs):
    return original_forward(weak_self(), *args, **kwargs)
_fsc._checkpointed_forward = _passthrough

from hq_det.models.dino2 import hq_dino  # noqa: E402

logger = trt.Logger(trt.Logger.WARNING)
with open(PLAN, "rb") as f:
    engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()
names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
out_names = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
stream = torch.cuda.Stream()
GPU_LOCK = threading.Lock()
# max in-flight requests (CPU+GPU whole pipeline); extra requests wait on the semaphore.
# 4 measured best on 4080: 27.9 img/s vs 15.1 single-stream; higher only adds queue latency.
MAX_CONCURRENCY = int(os.environ.get("TRT_MAX_CONCURRENCY", "4"))
REQ_SEM = threading.Semaphore(MAX_CONCURRENCY)
print("ENGINE_READY", flush=True)

model = hq_dino.HQDINO(model=CKPT)
model.load_model(CKPT)
model.eval()
model.to("cuda:0")
mm = model.model
for m in mm.modules():
    if hasattr(m, "with_cp") and getattr(m, "with_cp"):
        m.with_cp = False
from mmengine.structures import InstanceData
from mmdet.structures import DetDataSample

def make_ds():
    s = DetDataSample(metainfo={"img_shape": (H, W), "pad_shape": (H, W),
                                "batch_input_shape": (H, W), "scale_factor": 1.0})
    s.gt_instances = InstanceData()
    return [s]

def head_decode(hidden, refs, conf):
    if torch.is_tensor(refs):
        refs = list(torch.unbind(refs, dim=0))
    preds = mm.bbox_head.predict(hidden, refs, batch_data_samples=make_ds(), rescale=False)
    p = preds[0]
    mask = p.scores > conf
    return (p.bboxes[mask].detach().cpu().numpy(),
            p.scores[mask].detach().cpu().numpy(),
            p.labels[mask].detach().cpu().numpy())

def engine_run(img_t):
    ctx.set_tensor_address("img", img_t.data_ptr())
    outs = {}
    for n in out_names:
        shp = tuple(ctx.get_tensor_shape(n))
        outs[n] = torch.empty(shp, dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(n, outs[n].data_ptr())
    ctx.execute_async_v3(stream_handle=stream.cuda_stream)
    stream.synchronize()
    return outs[out_names[0]], outs[out_names[1]]

def infer_bgr_bytes(img_bytes, conf):
    buf = np.frombuffer(img_bytes, dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    oh, ow = im.shape[:2]
    rate = max(H, W) / max(oh, ow)
    rw, rh = int(ow * rate), int(oh * rate)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:rh, :rw] = cv2.resize(im, (rw, rh))
    canvas = cv2.GaussianBlur(canvas, (3, 3), 1.0)  # align with platform hq_dino preprocessing
    img_t = torch.from_numpy(canvas).unsqueeze(0).cuda(non_blocking=True)
    img_t = img_t.permute(0, 3, 1, 2).float().contiguous()
    torch.cuda.current_stream().synchronize()  # engine runs on its own stream
    t0 = time.time()
    with GPU_LOCK:
        te0 = time.time()
        hidden, refs = engine_run(img_t)
        te1 = time.time()
        b, s, l = head_decode(hidden, refs, conf)
    t2 = time.time()
    dets = []
    for j in range(len(s)):
        x1, y1, x2, y2 = b[j] / rate
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, ow), min(y2, oh)
        dets.append({
            "name": CLASSES[int(l[j])] if int(l[j]) < len(CLASSES) else str(int(l[j])),
            "confidence": round(float(s[j]), 5),
            "type": "bounding_box",
            "points": [{"x": round(float(x1), 1), "y": round(float(y1), 1),
                        "w": round(float(x2 - x1), 1), "h": round(float(y2 - y1), 1)}],
        })
    return dets, {"engine_ms": round((te1 - te0) * 1000, 1),
                  "head_ms": round((t2 - te1) * 1000, 1)}

def _decode_image_item(data, stype):
    if stype == "network_b64" or "," in data[:64]:
        if "," in data[:64]:
            data = data.split(",", 1)[1]
        return base64.b64decode(data)
    with open(data, "rb") as f:
        return f.read()

def _req_log(request_id, t_start, queue_ms, timing, n_dets, batch=1):
    # one line per request: REQLOG {...} — watch with windows_deploy/watch_trt_latency.py
    print("REQLOG " + json.dumps({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rid": str(request_id)[:8],
        "cost_ms": round((time.time() - t_start) * 1000, 1),
        "queue_ms": queue_ms,
        "engine_ms": timing.get("engine_ms"),
        "head_ms": timing.get("head_ms"),
        "dets": n_dets,
        "batch": batch,
    }, ensure_ascii=False), flush=True)

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
            self._send(200, {"status": "ok", "model": MODEL_NAME,
                             "port": int(os.environ.get("TRT_PORT", "18900"))})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
        except Exception as e:
            self._send(400, {"error": f"bad request: {e}"})
            return
        t_start = time.time()
        acquired = False
        try:
            REQ_SEM.acquire()
            acquired = True
            t_acquired = time.time()
            queue_ms = round((t_acquired - t_start) * 1000, 1)
            threshold = float(req.get("threshold", CONF_DEFAULT))
            request_id = req.get("request_id") or str(uuid.uuid4())
            # /api/predict: image_data is a plain string
            if isinstance(req.get("image_data"), str):
                img_bytes = _decode_image_item(req["image_data"],
                                               (req.get("source_type") or "network_b64").lower())
                dets, timing = infer_bgr_bytes(img_bytes, threshold)
                _req_log(request_id, t_start, queue_ms, timing, len(dets))
                self._send(200, {
                    "request_id": request_id,
                    "model_name": MODEL_NAME,
                    "predictions": dets,
                    "extra_info": timing,
                    "cost_ms": round((time.time() - t_start) * 1000, 1),
                })
                return
            # /api/batch_predict: image_data is a list
            img_list = req.get("image_data") or []
            results = []
            for item in img_list:
                img_bytes = _decode_image_item(item.get("image_data", ""),
                                               (item.get("source_type") or "network_b64").lower())
                dets, timing = infer_bgr_bytes(img_bytes, threshold)
                _req_log(request_id, t_start, queue_ms, timing, len(dets), batch=len(img_list))
                results.append({"predictions": dets, "extra_info": timing})
            self._send(200, {
                "request_id": request_id,
                "model_name": MODEL_NAME,
                "results": results,
                "cost_ms": round((time.time() - t_start) * 1000, 1),
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            if acquired:
                REQ_SEM.release()

if __name__ == "__main__":
    port = int(os.environ.get("TRT_PORT", "18900"))
    print(f"SERVE_READY http://0.0.0.0:{port} plan={PLAN} max_concurrency={MAX_CONCURRENCY}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
