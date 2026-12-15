#!/usr/bin/env python
"""Torch fp32 eager baseline for V183 (Swin-L) — UNPATCHED CUDA MDA path.

Per TRT_DEPLOY.md pit 6: performance baseline must use the original
mmcv CUDA MultiScaleDeformableAttn operator path (no export patches),
otherwise eager is ~2x slower and the speedup ratio is wrong.

Measures the same segments as the TRT service REQLOG:
  forward_ms = extract_feat + forward_transformer  (vs TRT engine_ms)
  head_ms    = bbox_head.predict                    (vs TRT head_ms)

Usage: python bench_torch_v183.py [image.jpg]
"""
import os, sys, time

import numpy as np
import torch
import cv2

CKPT = os.environ.get(
    "V183_CKPT",
    r"D:\magic_fox_ai_10_31\resources\backend\ckpts\predict\3fbfc251-c41c-4310-bf6b-e048a84db554.pt")
DEFAULT_IMG = (r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid"
               r"\2829b7f4-1076-41b3-a2fe-3d400f9ac77d\344ee6d2-f784-4121-8e13-400cfd2ca7dc.jpg")
IMG = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMG
H = W = 2048

from hq_det.models.dino2 import hq_dino  # noqa: E402

# guard: CUDA MDA operator must be ACTIVE (not patched) — pit 6
import mmcv.ops.multi_scale_deform_attn as msda
assert getattr(msda, "IS_CUDA_AVAILABLE", False), "mmcv CUDA ops unavailable"
assert msda.MultiScaleDeformableAttnFunction.__module__ != __name__
print(f"MDA_PATH: {msda.MultiScaleDeformableAttnFunction}", flush=True)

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

pp = mm.data_preprocessor
mean = pp.mean.detach().view(1, 3, 1, 1)
std = pp.std.detach().view(1, 3, 1, 1)

def make_ds():
    s = DetDataSample(metainfo={"img_shape": (H, W), "pad_shape": (H, W),
                                "batch_input_shape": (H, W), "scale_factor": 1.0})
    s.gt_instances = InstanceData()
    return [s]

def head_decode(hidden, refs, conf=0.286):
    if torch.is_tensor(refs):
        refs = list(torch.unbind(refs, dim=0))
    preds = mm.bbox_head.predict(hidden, refs, batch_data_samples=make_ds(), rescale=False)
    p = preds[0]
    mask = p.scores > conf
    return (p.bboxes[mask].detach().cpu().numpy(),
            p.scores[mask].detach().cpu().numpy(),
            p.labels[mask].detach().cpu().numpy())

im = cv2.imread(IMG)
oh, ow = im.shape[:2]
rate = max(H, W) / max(oh, ow)
rw, rh = int(ow * rate), int(oh * rate)
canvas = np.zeros((H, W, 3), dtype=np.uint8)
canvas[:rh, :rw] = cv2.resize(im, (rw, rh))
canvas = cv2.GaussianBlur(canvas, (3, 3), 1.0)  # align with service preprocessing
img_t = torch.permute(torch.from_numpy(canvas), (2, 0, 1)).contiguous().float().unsqueeze(0).cuda()

def eager_forward():
    with torch.no_grad():
        x = (img_t - mean) / std
        feats = mm.extract_feat(x)
        hi = mm.forward_transformer(feats, make_ds())
    return hi["hidden_states"], torch.stack(hi["references"])

def one_iter():
    torch.cuda.synchronize()
    t0 = time.time()
    h, r = eager_forward()
    torch.cuda.synchronize()
    t1 = time.time()
    b, s, l = head_decode(h, r)
    torch.cuda.synchronize()
    t2 = time.time()
    return (t1 - t0) * 1000, (t2 - t1) * 1000, len(s)

# warmup
for _ in range(10):
    one_iter()

fw, hd, nd = [], [], []
for _ in range(50):
    a, b2, n = one_iter()
    fw.append(a); hd.append(b2); nd.append(n)

fw.sort(); hd.sort()
tot = sorted(a + b2 for a, b2 in zip(fw, hd))
print(f"TORCH_EAGER(fp32, unpatched CUDA MDA): "
      f"forward p50={fw[25]:.1f}ms p90={fw[45]:.1f}ms | "
      f"head p50={hd[25]:.1f}ms | total p50={tot[25]:.1f}ms p90={tot[45]:.1f}ms | "
      f"dets@0.286={nd[25]}", flush=True)
