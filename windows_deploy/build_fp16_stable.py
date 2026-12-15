# -*- coding: utf-8 -*-
"""Build fp16 plan with noise-sensitive layers pinned to fp32.

Targets docs pit 3 (DINO topk query selection is fp16-noise sensitive):
TOPK / REDUCE / GRID_SAMPLE / NORMALIZATION (incl. softmax in TRT10) stay
fp32 via BuilderFlag.PREFER_PRECISION_CONSTRAINTS; conv/matmul stay fp16.
"""
import os, time
import tensorrt as trt

ONNX = r"D:\magic_fox_ai_10_31\resources\backend\trt_models\18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234_2048x2048.onnx"
OUT = r"D:\magic_fox_ai_10_31\resources\backend\trt_models\18fa2b05_2048x2048_fp16_stable.plan"
PIN_KEYS = ("topk", "reduce", "gridsample", "grid_sample", "normalization", "softmax")

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)
with open(ONNX, "rb") as f:
    assert parser.parse(f.read()), "onnx parse failed"

cfg = builder.create_builder_config()
cfg.set_flag(trt.BuilderFlag.FP16)
cfg.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 6 << 30)

pinned = {}
for i in range(network.num_layers):
    layer = network.get_layer(i)
    tname = getattr(layer.type, "name", str(layer.type)).lower()
    if any(k in tname for k in PIN_KEYS):
        try:
            layer.precision = trt.DataType.FLOAT
            pinned[tname] = pinned.get(tname, 0) + 1
        except Exception:
            pass
print("layers total:", network.num_layers, "pinned fp32:", pinned, flush=True)

inp = network.get_input(0)
_, C, H, W = tuple(inp.shape)
prof = builder.create_optimization_profile()
prof.set_shape(inp.name, (1, C, H, W), (1, C, H, W), (1, C, H, W))
cfg.add_optimization_profile(prof)

t0 = time.time()
plan = builder.build_serialized_network(network, cfg)
assert plan is not None, "build FAILED"
with open(OUT, "wb") as f:
    f.write(plan)
print(f"PLAN_OK {OUT} {os.path.getsize(OUT)/1e6:.0f}MB built_in={time.time()-t0:.0f}s", flush=True)
