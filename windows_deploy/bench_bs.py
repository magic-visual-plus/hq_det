# -*- coding: utf-8 -*-
"""Fixed-batch engine bench + accuracy check vs bs=1 reference.
Usage:
  bench_bs.py speed <plan> [iters]
  bench_bs.py acc <plan_bsN> [--ref <plan_bs1>]   # 4 real images, per-image parity
"""
import json, os, sys, time
import numpy as np
import cv2
import torch
import tensorrt as trt

TRTM = r"D:\magic_fox_ai_10_31\resources\backend\trt_models"
VERIFY_IMG = r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid\301ed50b-63e3-4e2d-8feb-4608df0e9a86\0a4667cc-7598-4c54-a72b-a984e552ec01.jpg"
H = W = 2048


def load_engine(plan):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(plan, "rb") as f:
        eng = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    ctx = eng.create_execution_context()
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    inp = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
    outs = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    bs = tuple(eng.get_tensor_shape(inp))[0]
    return eng, ctx, inp, outs, bs


def run(ctx, inp, outs, batch, img_t):
    ctx.set_tensor_address(inp, img_t.data_ptr())
    o = {}
    for n in outs:
        shp = tuple(ctx.get_tensor_shape(n))
        shp = (batch,) + shp[1:] if shp[0] == -1 else shp
        o[n] = torch.empty(shp, dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(n, o[n].data_ptr())
    ctx.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return o[outs[0]], o[outs[1]]


def speed(plan, iters=20):
    eng, ctx, inp, outs, bs = load_engine(plan)
    img = torch.rand(bs, 3, H, W, device="cuda")
    for _ in range(5):
        run(ctx, inp, outs, bs, img)
    ts = []
    for _ in range(iters):
        t0 = time.time()
        run(ctx, inp, outs, bs, img)
        ts.append((time.time() - t0) * 1000)
    ts.sort()
    print(f"SPEED {os.path.basename(plan)} bs={bs}: p50={ts[len(ts)//2]:.1f}ms/batch "
          f"{ts[len(ts)//2]/bs:.1f}ms/img  p90={ts[int(len(ts)*0.9)]:.1f}ms  "
          f"throughput={1000*bs/ts[len(ts)//2]:.1f} img/s")


def make_canvas(path):
    im = cv2.imread(path)
    rate = max(H, W) / max(im.shape[:2])
    im = cv2.resize(im, (int(im.shape[1] * rate), int(im.shape[0] * rate)))
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:im.shape[0], :im.shape[1]] = im
    return canvas, rate


def head_decode(mm, hidden, refs, conf, batch):
    from mmengine.structures import InstanceData
    from mmdet.structures import DetDataSample
    ds = []
    for _ in range(batch):
        s = DetDataSample(metainfo={"img_shape": (H, W), "pad_shape": (H, W),
                                    "batch_input_shape": (H, W), "scale_factor": 1.0})
        s.gt_instances = InstanceData()
        ds.append(s)
    if torch.is_tensor(refs):
        refs = list(torch.unbind(refs, dim=0))
    preds = mm.bbox_head.predict(hidden, refs, batch_data_samples=ds, rescale=False)
    res = []
    for p in preds:
        mask = p.scores > conf
        res.append((p.bboxes[mask].detach().cpu().numpy(),
                    p.scores[mask].detach().cpu().numpy(),
                    p.labels[mask].detach().cpu().numpy()))
    return res


def load_torch_head():
    sys.path.insert(0, r"D:\magic_fox_ai_10_31\resources\backend\lib\site-packages")
    import mmcv.ops.multi_scale_deform_attn as msda
    class _Py:
        @staticmethod
        def apply(value, value_spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=None):
            return msda.multi_scale_deformable_attn_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights)
    msda.MultiScaleDeformableAttnFunction = _Py
    import fairscale.nn.checkpoint.checkpoint_activations as _fsc
    def _pt(original_forward, weak_self, offload_to_cpu, *args, **kwargs):
        return original_forward(weak_self(), *args, **kwargs)
    _fsc._checkpointed_forward = _pt
    from hq_det.models.dino2 import hq_dino
    ckpt = r"D:\magic_fox_ai_10_31\resources\backend\ckpts\predict\18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234.pt"
    model = hq_dino.HQDINO(model=ckpt)
    model.load_model(ckpt)
    model.eval()
    model.to("cuda:0")
    for m in model.model.modules():
        if hasattr(m, "with_cp") and getattr(m, "with_cp"):
            m.with_cp = False
    return model.model


def acc(plan_n, ref_plan):
    mm = load_torch_head()
    eng1, ctx1, inp1, outs1, _ = load_engine(ref_plan)
    engN, ctxN, inpN, outsN, bsN = load_engine(plan_n)

    pool = r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid"
    imgs = []
    for root, _, files in os.walk(pool):
        for f in files:
            if f.endswith('.jpg'):
                imgs.append(os.path.join(root, f))
    imgs.sort()
    imgs = [VERIFY_IMG] + [p for p in imgs if os.path.getsize(p) > 30000][:3]
    canvases = [make_canvas(p)[0] for p in imgs]

    ref = []
    for c in canvases:
        t = torch.permute(torch.from_numpy(c), (2, 0, 1)).contiguous().float().unsqueeze(0).cuda()
        h, r = run(ctx1, inp1, outs1, 1, t)
        ref.extend(head_decode(mm, h, r, 0.3, 1))

    batch_t = torch.stack([torch.permute(torch.from_numpy(c), (2, 0, 1)) for c in canvases]).contiguous().float().cuda()
    hN, rN = run(ctxN, inpN, outsN, bsN, batch_t[:bsN])
    got = head_decode(mm, hN, rN, 0.3, bsN)

    print(f"ACC {os.path.basename(plan_n)} bs={bsN} vs ref(bs=1), {len(imgs)} imgs")
    for i, ((b1, s1, l1), (b2, s2, l2)) in enumerate(zip(ref, got)):
        matched, max_sd = 0, 0.0
        used = set()
        for j in range(len(s1)):
            best, bi = -1, 0.0
            for k in range(len(s2)):
                if k in used:
                    continue
                x1 = np.maximum(b1[j][:2], b2[k][:2]); x2 = np.minimum(b1[j][2:], b2[k][2:])
                inter = np.maximum(0, x2 - x1).prod()
                a1 = (b1[j][2] - b1[j][0]) * (b1[j][3] - b1[j][1])
                a2 = (b2[k][2] - b2[k][0]) * (b2[k][3] - b2[k][1])
                iou = inter / max(a1 + a2 - inter, 1e-9)
                if iou > bi and l1[j] == l2[k]:
                    bi, best = iou, k
            if best >= 0 and bi >= 0.5:
                used.add(best)
                matched += 1
                max_sd = max(max_sd, abs(float(s1[j]) - float(s2[best])))
        print(f"  img{i}: ref={len(s1)} bs{bsN}={len(s2)} matched={matched} "
              f"max_score_diff={max_sd:.4f}{'  <-- DIVERGED' if matched != len(s1) or len(s1) != len(s2) else ''}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "speed":
        for p in sys.argv[2:]:
            speed(p)
    elif mode == "acc":
        acc(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else os.path.join(TRTM, "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234_2048x2048_fp16.plan"))
