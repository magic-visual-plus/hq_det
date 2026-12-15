"""Convert HQ-DINO2 weights and compare detected boxes against native FP32."""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np


def convert(source, output):
    import torch

    data = torch.load(source, map_location="cpu", weights_only=False)
    weights = data["state_dict"]
    counts = Counter(str(v.dtype) for v in weights.values() if torch.is_tensor(v))
    for name, value in weights.items():
        if torch.is_tensor(value) and value.is_floating_point():
            half = value.half()
            if not torch.isfinite(half).all():
                raise ValueError(f"Non-finite FP16 weight: {name}")
            weights[name] = half
    with tempfile.NamedTemporaryFile(dir=output.parent) as f:
        torch.save(data, f)
        f.flush()
        os.link(f.name, output)
    print(json.dumps({"source_tensor_dtypes": counts, "torch_fp16": str(output)}))


def compare_boxes(reference, candidate):
    from scipy.optimize import linear_sum_assignment

    a, sa, la = reference
    b, sb, lb = candidate
    if len(a) == 0 or len(b) == 0:
        return [], []
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(-1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(-1)
    iou = inter / np.maximum(area_a[:, None] + area_b - inter, 1e-12)
    valid = (la[:, None] == lb) & (iou >= 0.5)
    # Maximize matched count first, then IoU among valid same-class pairs.
    cost = np.where(valid, min(len(a), len(b)) + 1 + iou, 0)
    rows, cols = linear_sum_assignment(-cost)
    keep = valid[rows, cols]
    rows, cols = rows[keep], cols[keep]
    return iou[rows, cols].tolist(), np.abs(sa[rows] - sb[cols]).tolist()


def summarize_accuracy(evaluation, confidence):
    params = evaluation.params
    area = params.areaRngLbl.index("all")
    iou = int(np.flatnonzero(np.isclose(params.iouThrs, 0.50))[0])
    counts = {cat: [0, 0, 0] for cat in params.catIds}
    for image in evaluation.evalImgs:
        if image is None or list(image["aRng"]) != list(params.areaRng[area]):
            continue
        keep = (np.asarray(image["dtScores"]) > confidence) & ~image["dtIgnore"][iou].astype(bool)
        tp = int(np.count_nonzero(image["dtMatches"][iou][keep]))
        annotated = int(np.count_nonzero(~image["gtIgnore"].astype(bool)))
        row = counts[image["category_id"]]
        row[0] += tp
        row[1] += int(keep.sum()) - tp
        row[2] += annotated - tp

    def metrics(tp, fp, fn):
        return dict(tp=tp, fp=fp, fn=fn, ground_truth=tp+fn,
                    precision=tp/(tp+fp) if tp+fp else None,
                    recall=tp/(tp+fn) if tp+fn else None,
                    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

    classes = {}
    for i, cat in enumerate(params.catIds):
        name = evaluation.cocoGt.cats[cat]["name"]
        ap = evaluation.eval["precision"][:, :, i, area, -1]
        valid = ap[ap >= 0]
        ap50 = ap[iou][ap[iou] >= 0]
        classes[name] = dict(metrics(*counts[cat]),
                             mAP=float(valid.mean()) if valid.size else None,
                             AP50=float(ap50.mean()) if ap50.size else None)
    return dict(confidence_gt=confidence, iou_min=0.50, micro=metrics(*map(sum, zip(*counts.values()))),
                per_class=classes)


def benchmark(args):
    import cv2
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from trt_export_final import build_model
    from mmdet.structures import DetDataSample

    files = sorted(p for p in args.images.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not files:
        raise ValueError(f"No images in {args.images}")
    if args.limit and args.limit < len(files):
        files = [files[i] for i in np.linspace(0, len(files) - 1, args.limit, dtype=int)]
    if args.annotations:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        gt = COCO(str(args.annotations))
        image_ids = {Path(im["file_name"]).name: im["id"] for im in gt.imgs.values()}
        categories = {cat["name"]: cat["id"] for cat in gt.cats.values()}
        if len(image_ids) != len(gt.imgs):
            raise ValueError("Duplicate annotation image basenames")
        for path in files:
            if path.name not in image_ids:
                raise ValueError(f"Missing image annotation: {path}")
    ref = {}
    half_outputs = {}
    if "torch_fp32" not in args.modes:
        if not args.reference:
            raise ValueError("Supply --reference when running without torch_fp32")
        cached = json.loads(args.reference.read_text())
        if cached["shape"] != args.shape or cached["confidence"] != args.confidence:
            raise ValueError("Reference shape or confidence differs")
        for p in files:
            b, s, l = cached["detections"][str(p)]
            ref[p] = np.array(b).reshape(-1, 4), np.array(s), np.array(l)
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "images": [str(p) for p in files], "confidence": args.confidence,
              "shape": args.shape, "batch": 1, "warmup": args.warmup, "modes": {}}
    h, w = args.shape
    for mode in args.modes:
        source = args.half_ckpt if mode == "torch_fp16" else args.ckpt
        model, mm = build_model(source)
        coco_predictions = []
        if args.annotations:
            label_ids = {i: categories[n] for i, n in enumerate(model.get_class_names())
                         if n in categories}
            if set(label_ids.values()) != set(categories.values()):
                raise ValueError("Checkpoint and validation category names differ")
        if mode == "torch_fp16":
            mm.half()
        pp = mm.data_preprocessor
        engine = None
        if mode == "trt_fp16":
            from trt_serve import Engine
            engine = Engine(str(args.plan))
        if engine and (tuple(engine.ctx.get_tensor_shape("img")) != (1, 3, h, w)
                       or set(engine.out_names) != {"hidden_states", "references"}):
            raise ValueError("Engine shape or outputs do not match the model")
        forward_ms, total_ms, ious, score_diffs = [], [], [], []
        half_ious, half_diffs = [], []
        n_ref = n_pred = equal_counts = 0
        for step in range(-args.warmup, len(files)):
            path = files[max(step, 0)]
            encoded = path.read_bytes()
            t0 = time.perf_counter()
            img = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Cannot decode {path}")
            oh, ow = img.shape[:2]
            rate = min(w / ow, h / oh)
            rw, rh = max(1, int(ow * rate)), max(1, int(oh * rate))
            resized = cv2.resize(img, (rw, rh))
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            canvas[:rh, :rw] = cv2.GaussianBlur(resized, (3, 3), 1.0)
            img_t = torch.from_numpy(canvas).permute(2, 0, 1).contiguous().unsqueeze(0).cuda()
            ds = [DetDataSample(metainfo=dict(img_shape=(h, w), pad_shape=(h, w),
                                              batch_input_shape=(h, w), scale_factor=1.0))]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if engine:
                raw = img_t.float().contiguous()
                hidden, refs = engine(raw)
            else:
                batch = pp({"inputs": list(img_t), "data_samples": ds}, training=False)
                x = batch["inputs"].to(next(mm.parameters()).dtype)
                ds = batch["data_samples"]
                with torch.autocast("cuda", enabled=mode == "torch_fp16", dtype=torch.float16):
                    out = mm.forward_transformer(mm.extract_feat(x), ds)
                hidden, refs = out["hidden_states"], out["references"]
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            with torch.autocast("cuda", enabled=mode == "torch_fp16", dtype=torch.float16):
                pred = mm.bbox_head.predict(hidden, list(refs), batch_data_samples=ds, rescale=False)[0]
            scores = pred.scores.float()
            boxes = pred.bboxes.float()
            if not (torch.isfinite(scores).all() and torch.isfinite(boxes).all()):
                raise ValueError(f"Non-finite detections: {mode}, {path}")
            boxes = boxes.cpu().numpy()
            boxes[:, ::2] = np.clip(boxes[:, ::2] * (ow / rw), 0, ow)
            boxes[:, 1::2] = np.clip(boxes[:, 1::2] * (oh / rh), 0, oh)
            scores, labels = scores.cpu().numpy(), pred.labels.cpu().numpy()
            keep = scores > args.confidence
            det = (boxes[keep], scores[keep], labels[keep])
            total = 1000 * (time.perf_counter() - t0)
            if step < 0:
                continue
            total_ms.append(total)
            forward_ms.append(1000 * (t2 - t1))
            if args.annotations:
                for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels):
                    if label in label_ids:
                        coco_predictions.append(dict(image_id=image_ids[path.name],
                                                     category_id=label_ids[label],
                                                     bbox=[float(x1), float(y1), float(x2-x1), float(y2-y1)],
                                                     score=float(score)))
            if mode == "torch_fp32":
                ref[path] = det
            else:
                overlap, diffs = compare_boxes(ref[path], det)
                ious.extend(overlap)
                score_diffs.extend(diffs)
            if mode == "torch_fp16":
                half_outputs[path] = det
            if mode == "trt_fp16" and path in half_outputs:
                overlap, diffs = compare_boxes(half_outputs[path], det)
                half_ious.extend(overlap)
                half_diffs.extend(diffs)
            n_ref += len(ref[path][0])
            n_pred += len(det[0])
            equal_counts += len(det[0]) == len(ref[path][0])
        result = {"forward_ms_p50_p90": np.percentile(forward_ms, [50, 90]).tolist(),
                  "end_to_end_ms_p50_p90": np.percentile(total_ms, [50, 90]).tolist(),
                  "forward_ms_p95": float(np.percentile(forward_ms, 95)),
                  "end_to_end_ms_p95": float(np.percentile(total_ms, 95)),
                  "detections": n_pred}
        if args.annotations:
            ev = COCOeval(gt, gt.loadRes(coco_predictions), "bbox")
            ev.params.imgIds = [image_ids[p.name] for p in files]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            result.update(coco_mAP=float(ev.stats[0]), AP50=float(ev.stats[1]), AP75=float(ev.stats[2]))
            result["accuracy"] = summarize_accuracy(ev, args.confidence)
        if mode != "torch_fp32":
            result.update(matched=len(ious), reference_only=n_ref - len(ious),
                          candidate_only=n_pred - len(ious), equal_count_images=equal_counts,
                          mean_iou=float(np.mean(ious)) if ious else None,
                          max_score_diff=max(score_diffs, default=None),
                          mean_score_diff=float(np.mean(score_diffs)) if score_diffs else None)
        if mode == "trt_fp16" and half_outputs:
            result["vs_torch_fp16"] = dict(
                matched=len(half_ious),
                torch_fp16_only=sum(len(d[0]) for d in half_outputs.values()) - len(half_ious),
                trt_fp16_only=n_pred - len(half_ious),
                mean_iou=float(np.mean(half_ious)) if half_ious else None,
                max_score_diff=max(half_diffs, default=None))
        report["modes"][mode] = result
        print(mode, json.dumps(result), flush=True)
        result["per_image_ms"] = {"forward": forward_ms, "end_to_end": total_ms}
        if mode == "torch_fp32" and args.reference:
            with args.reference.open("x") as f:
                json.dump(dict(shape=args.shape, confidence=args.confidence,
                               detections={str(p): [a.tolist() for a in det]
                                           for p, det in ref.items()}), f)
        del model, mm, engine, pp, pred, hidden, refs
        if mode != "trt_fp16":
            del out, batch, x
        torch.cuda.empty_cache()
    with args.report.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert_args = commands.add_parser("convert")
    convert_args.add_argument("ckpt", type=Path)
    convert_args.add_argument("output", type=Path)
    bench = commands.add_parser("bench")
    for name in ("ckpt", "half-ckpt", "images", "report"):
        bench.add_argument("--" + name, required=True, type=Path)
    bench.add_argument("--plan", type=Path)
    bench.add_argument("--modes", nargs="+", choices=["torch_fp32","torch_fp16","trt_fp16"],
                       default=["torch_fp32","torch_fp16","trt_fp16"])
    bench.add_argument("--reference", type=Path, help="Save or reuse FP32 business-threshold detections")
    bench.add_argument("--shape", nargs=2, required=True, type=int, metavar=("H", "W"))
    bench.add_argument("--warmup", type=int, default=10)
    bench.add_argument("--limit", type=int, default=0)
    bench.add_argument("--confidence", type=float, default=0.3)
    bench.add_argument("--annotations", type=Path, help="COCO validation annotations")
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.ckpt, args.output)
    else:
        import torch
        with torch.inference_mode():
            benchmark(args)


if __name__ == "__main__":
    main()
