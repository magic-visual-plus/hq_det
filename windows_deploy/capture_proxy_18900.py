# -*- coding: utf-8 -*-
"""Capture proxy: production clients hit 18900; requests are forwarded to the
V183 torch backend on 18996 and real traffic is persisted for offline analysis.

Capture layout (under CAPTURE_DIR):
  images/<ts>_<rid>.jpg|png      decoded request images (b64 sources only;
                                 local_file sources are referenced by path)
  responses/<ts>_<rid>.json     raw response JSON (predict endpoints only)
  index.csv                      one row per request
  _replay/requests/<ts>_<rid>.json   raw predict request bodies (for replay)
"""
import csv, http.client, json, os, sys, threading, time
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = int(os.environ.get("TORCH_BACKEND_PORT", "18996"))
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "18900"))
CAPTURE_DIR = os.environ.get("CAPTURE_DIR", r"C:\workspace\hq_det\windows_deploy\capture_18900")
IMG_DIR = os.path.join(CAPTURE_DIR, "images")
RESP_DIR = os.path.join(CAPTURE_DIR, "responses")
REPLAY_DIR = os.path.join(CAPTURE_DIR, "_replay", "requests")
INDEX_CSV = os.path.join(CAPTURE_DIR, "index.csv")
PRED_PATHS = ("/api/predict", "/api/batch_predict")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(RESP_DIR, exist_ok=True)
os.makedirs(REPLAY_DIR, exist_ok=True)

_csv_lock = threading.Lock()
if not os.path.exists(INDEX_CSV):
    with open(INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["ts", "method", "path", "status", "ms", "req_b",
                                "resp_b", "rid", "model_id", "threshold",
                                "n_img", "n_det", "img_file"])

def log_row(row):
    with _csv_lock:
        with open(INDEX_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

def save_img(raw: bytes, ts: str, rid: str) -> str:
    ext = ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
    name = f"{ts}_{rid}{ext}"
    with open(os.path.join(IMG_DIR, name), "wb") as f:
        f.write(raw)
    return name

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, fmt, *args):
        pass

    def _relay(self, head_only=False):
        t0 = time.time()
        ts = time.strftime("%Y%m%d_%H%M%S")
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(n) if n else b""
        path = self.path
        is_pred = self.command == "POST" and path.split("?")[0].endswith(PRED_PATHS)

        rid = mid = thr = ""
        n_img = n_det = 0
        img_file = ""
        req_b = len(body)
        if is_pred:
            try:
                req = json.loads(body)
                rid = str(req.get("request_id") or "")
                mid = str(req.get("model_id") or "")
                thr = str(req.get("threshold") or "")
                items = req.get("image_data") if "batch_predict" in path else [req]
                items = [it for it in (items or []) if isinstance(it, dict)]
                n_img = len(items)
                with open(os.path.join(REPLAY_DIR, f"{ts}_{rid or 'noid'}.json"), "wb") as f:
                    f.write(body)
                for k, it in enumerate(items):
                    st = (it.get("source_type") or "").lower()
                    data = it.get("image_data") or ""
                    if st == "local_file":
                        img_file += f"{data};"
                    elif data:
                        b64 = data.split(",", 1)[1] if "," in data[:64] else data
                        try:
                            img_file += save_img(base64.b64decode(b64), ts, f"{rid or 'noid'}_{k}") + ";"
                        except Exception:
                            pass
            except Exception as e:
                print(f"[capture] parse fail: {e}", flush=True)

        status, resp_body, ctype = 502, b'{"error":"upstream connect failed"}', "application/json"
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=180)
            hdrs = {k: v for k, v in self.headers.items()
                    if k.lower() not in ("host", "content-length", "connection")}
            hdrs["Content-Length"] = str(len(body))
            conn.request(self.command, path, body=body, headers=hdrs)
            r = conn.getresponse()
            status = r.status
            ctype = r.getheader("Content-Type", "application/json")
            resp_body = r.read()
            conn.close()
        except Exception as e:
            print(f"[proxy] upstream error on {path}: {e}", flush=True)
            resp_body = json.dumps({"error": f"upstream: {e}"}).encode()

        if is_pred:
            try:
                rj = json.loads(resp_body)
                preds = rj.get("predictions")
                if preds is None and rj.get("results"):
                    preds = rj["results"][0].get("predictions")
                n_det = len(preds or [])
                with open(os.path.join(RESP_DIR, f"{ts}_{rid or 'noid'}.json"), "wb") as f:
                    f.write(resp_body)
            except Exception:
                pass
            ms = round((time.time() - t0) * 1000, 1)
            log_row([time.strftime("%Y-%m-%d %H:%M:%S"), self.command, path,
                     status, ms, req_b, len(resp_body), rid, mid, thr,
                     n_img, n_det, img_file.rstrip(";")])
            print(f"[traffic] {ts} {path} {status} {ms}ms det={n_det} rid={rid} thr={thr}",
                  flush=True)

        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        if not head_only:
            self.wfile.write(resp_body)

    def do_GET(self):
        self._relay()
    def do_POST(self):
        self._relay()
    def do_PUT(self):
        self._relay()
    def do_DELETE(self):
        self._relay()
    def do_HEAD(self):
        self._relay(head_only=True)

if __name__ == "__main__":
    print(f"capture proxy 127.0.0.1:{LISTEN_PORT} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}"
          f", capture dir {CAPTURE_DIR}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), Handler).serve_forever()
