#!/usr/bin/env python
"""V183 accuracy sweep: torch fp32 (18995) vs TRT fp16 (18900).

Phase 1: torch over the full valid pool, keep full predictions.
Phase 2: compare TRT vs torch on every image with detections
         (+ a sample of empty images) — count exact rate, matched
         IoU, score diff. Acceptance per TRT_DEPLOY.md §7.2:
         count >=95%, score diff mean <=0.01, IoU >=0.95.
"""
import glob, json, os, sys, time
import urllib.request

TORCH = "http://127.0.0.1:18995/api/predict"
TRT = "http://127.0.0.1:18900/api/predict"
POOL_GLOB = r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid\**\*.jpg"
THRESH = 0.286
EMPTY_SAMPLE = 30

def call(port_url, path, stype="local_file"):
    body = json.dumps({"image_data": path, "source_type": stype,
                       "threshold": THRESH, "request_id": "sweep"}).encode()
    req = urllib.request.Request(port_url, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())

def preds_of(resp):
    out = []
    for p in resp.get("predictions", []):
        pt = p["points"][0]
        out.append((p["name"], float(p["confidence"]),
                    (float(pt["x"]), float(pt["y"]), float(pt["w"]), float(pt["h"]))))
    return out

def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / max(a[2]*a[3] + b[2]*b[3] - inter, 1e-9)

pool = sorted(p for p in glob.glob(POOL_GLOB, recursive=True) if os.path.getsize(p) > 50_000)
print(f"pool: {len(pool)} images", flush=True)

t0 = time.time()
torch_preds = {}
for i, p in enumerate(pool):
    resp = call(TORCH, p)
    torch_preds[p] = preds_of(resp)
    if (i+1) % 100 == 0:
        print(f"  torch {i+1}/{len(pool)} ({time.time()-t0:.0f}s)", flush=True)
print(f"torch sweep done in {time.time()-t0:.0f}s", flush=True)

det_imgs = [p for p, v in torch_preds.items() if v]
empty_imgs = [p for p, v in torch_preds.items() if not v][:EMPTY_SAMPLE]
sel = det_imgs + empty_imgs
print(f"det-images: {len(det_imgs)}  empty-sampled: {len(empty_imgs)}  -> compare {len(sel)}", flush=True)

n = cnt_exact = 0
ious, sdiffs = [], []
cnt_diff_cases, unmatched_cases = [], []
for p in sel:
    tp = torch_preds[p]
    rp = preds_of(call(TRT, p))
    n += 1
    if len(tp) == len(rp):
        cnt_exact += 1
    else:
        cnt_diff_cases.append((os.path.basename(p), len(tp), len(rp)))
    used = set()
    for name, conf, box in tp:
        best, bi = -1, 0.0
        for k, (name2, conf2, box2) in enumerate(rp):
            if k in used or name2 != name:
                continue
            v = iou(box, box2)
            if v > bi:
                bi, best = v, k
        if best >= 0 and bi >= 0.5:
            used.add(best)
            ious.append(bi)
            sdiffs.append(abs(conf - rp[best][1]))
        else:
            unmatched_cases.append((os.path.basename(p), name, conf))

ious.sort(); sdiffs.sort()
n_i, n_s = len(ious), len(sdiffs)
def s(v, k):
    return v[min(k, len(v)-1)] if v else float("nan")

print()
print(f"== compare n={n} imgs (dets: torch-only cases listed if any) ==")
print(f"count exact: {cnt_exact}/{n} = {cnt_exact/n*100:.1f}%")
if cnt_diff_cases:
    print("count-diff (img, torch, trt):", cnt_diff_cases[:10])
print(f"matched pairs: {n_i}")
print(f"IoU:      mean={sum(ious)/n_i:.4f} min={ious[0]:.4f} p50={s(ious, n_i//2):.4f}" if ious else "IoU: no pairs")
print(f"score |d|: mean={sum(sdiffs)/n_s:.4f} max={sdiffs[-1]:.4f} p90={s(sdiffs, int(n_s*0.9)):.4f}" if sdiffs else "score: no pairs")
if unmatched_cases:
    print("unmatched torch dets (img, label, conf):", unmatched_cases[:10])

print()
ok_cnt = cnt_exact / n >= 0.95
ok_sd = (sum(sdiffs)/n_s <= 0.01) if sdiffs else True
ok_iou = (sum(ious)/n_i >= 0.95) if ious else True
print(f"VERDICT: count {'PASS' if ok_cnt else 'FAIL'} ({cnt_exact/n*100:.0f}%) | "
      f"score-diff {'PASS' if ok_sd else 'FAIL'} ({sum(sdiffs)/n_s:.4f} <= 0.01)" if sdiffs else "", "| "
      f"IoU {'PASS' if ok_iou else 'FAIL'} ({sum(ious)/n_i:.4f} >= 0.95)" if ious else "")
