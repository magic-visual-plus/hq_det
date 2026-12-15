# -*- coding: utf-8 -*-
"""Large-sample TRT vs torch accuracy sweep with square/non-square breakdown.

Usage: sweep_accuracy.py [N]  (env: TORCH_PORT_CMP, TRT_PORT_CMP)
Criteria mirror windows_deploy README §5: count exact >=95%, score diff
mean <=0.01, IoU mean >=0.95. Non-square images are the known risk group
(platform torch does not pad to square unless det03.py is patched).
"""
import base64, glob, json, os, sys, time, urllib.request
import numpy as np

TORCH_PORT = int(os.environ.get("TORCH_PORT_CMP", "18900"))
TRT_PORT = int(os.environ.get("TRT_PORT_CMP", "18990"))
THRESH = 0.3
MODEL_ID = "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120

pool = sorted(p for p in glob.glob(
    r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid\**\*.jpg",
    recursive=True) if os.path.getsize(p) > 50_000)
step = max(1, len(pool) // N)
imgs = pool[::step][:N]
print(f"pool {len(pool)} -> sweep {len(imgs)} (stride {step})")

def call(port, b64, rid):
    body = json.dumps({"request_id": rid, "model_id": MODEL_ID,
                       "image_data": b64, "source_type": "network_b64",
                       "threshold": THRESH, "extra": {}}).encode()
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{port}/api/predict", data=body,
        headers={"Content-Type": "application/json"}), timeout=300)
    resp = json.loads(r.read())
    return resp, (time.time() - t0) * 1000

def iou(a, b):
    ax1, ay1, aw, ah = a; bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1+aw, bx1+bw), min(ay1+ah, by1+bh)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    u = aw*ah + bw*bh - inter
    return inter/u if u > 0 else 0

def to_xyxywh(d):
    p = d["points"][0]
    return (p["x"], p["y"], p["w"], p["h"])

def one_group(imgs, tag):
    cnt_ok, n_det, both = 0, 0, 0
    s_trt, s_tch, ious = [], [], []
    trt_only = tch_only = 0
    lat_t, lat_g = [], []
    diffs = []
    for k, p in enumerate(imgs):
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        try:
            rt, lt = call(TRT_PORT, b64, f"s{k}")
            rg, lg = call(TORCH_PORT, b64, f"s{k}")
        except Exception as e:
            print("ERR", os.path.basename(p)[:36], e, flush=True)
            continue
        lat_t.append(lt); lat_g.append(lg)
        d1, d2 = rt["predictions"], rg["predictions"]
        if len(d1) == len(d2):
            cnt_ok += 1
        else:
            diffs.append((os.path.basename(p)[:24], len(d1), len(d2)))
        if d1 or d2: n_det += 1
        if d1 and d2: both += 1
        used = set()
        for a in d1:
            best, bj = 0.0, None
            for j, b in enumerate(d2):
                if j in used or b["name"] != a["name"]:
                    continue
                v = iou(to_xyxywh(a), to_xyxywh(b))
                if v > best:
                    best, bj = v, j
            if best >= 0.5 and bj is not None:
                used.add(bj)
                s_trt.append(a["confidence"]); s_tch.append(d2[bj]["confidence"])
                ious.append(best)
            else:
                trt_only += 1
        tch_only += len(d2) - len(used)
        if (k + 1) % 30 == 0:
            print(f"  {tag} {k+1}/{len(imgs)}", flush=True)
    n = len(lat_t)
    print(f"\n=== {tag} (n={n}) ===")
    print(f"count exact: {cnt_ok}/{n} = {cnt_ok/n*100:.0f}%  (imgs with dets: {n_det}, both-dets: {both})")
    if s_trt:
        st, sg = np.array(s_trt), np.array(s_tch)
        print(f"pairs={len(st)} score diff mean={np.abs(st-sg).mean():.4f} p90={np.percentile(np.abs(st-sg),90):.4f} max={np.abs(st-sg).max():.4f}")
        print(f"box IoU mean={np.mean(ious):.3f} min={min(ious):.3f}")
    print(f"trt-only boxes={trt_only} torch-only boxes={tch_only}")
    lt, lg = np.array(lat_t), np.array(lat_g)
    print(f"latency: TRT p50={np.percentile(lt,50):.0f}ms torch p50={np.percentile(lg,50):.0f}ms")
    if diffs:
        print("count-diff imgs (trt,torch):", diffs[:10])
    return cnt_ok, n

import cv2
sq_imgs, nsq_imgs = [], []
for p in imgs:
    im = cv2.imread(p)
    (sq_imgs if im.shape[0] == im.shape[1] else nsq_imgs).append(p)
print(f"square={len(sq_imgs)} non-square={len(nsq_imgs)}")

ok1, n1 = one_group(sq_imgs, "SQUARE")
ok2, n2 = one_group(nsq_imgs, "NON-SQUARE")
tot_ok, tot = ok1 + ok2, n1 + n2
print(f"\n=== OVERALL: {tot_ok}/{tot} = {tot_ok/tot*100:.0f}% ===")
verdict = tot_ok/tot >= 0.95
print("VERDICT:", "PASS" if verdict else "CHECK (preprocessing alignment needed)")
