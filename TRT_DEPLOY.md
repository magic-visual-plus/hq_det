# HQ-DET TensorRT (TRT) 推理加速部署指南

> 适用范围：本仓库 `hq_det/models/dino2`（mmdet DINO + ResizeSwin 两阶段检测器）。
> 已在 RTX 4090（CUDA 12.8 / TensorRT 10.13）上完成两个模型的转换与验证（见"测试指标"）。
> **适用性结论先行**：Swin-T 级模型 TRT fp16 加速 2.64x（`--msda fallback`）；Swin-L 级模型 TRT fp16 加速 1.92x（`--msda batched`）——两个尺寸级别均有真实加速路径（见 §3）。
> 维护：TRT 转换问题优先看文末"原理与坑"，大部分问题都踩过。
> Windows RTX 3080 Ti 12GB 上的 DET0308 按业务图单独验收。TF32 达到精度要求，客户端往返 p50 为 101.5 ms，见 §7。

## 1. 环境准备

### 1.1 Python 环境

Python >= 3.10（验证环境为 3.12 + torch 2.8.0+cu128）：

```bash
pip install --trusted-host mirrors.cloud.aliyuncs.com \
    mmengine==0.10.7 mmdet==3.3.0 onnx onnxruntime-gpu fairscale
```

### 1.2 mmcv（必须带 CUDA ops）

DINO 的可变形注意力依赖 mmcv 编译扩展。

**Windows（torch 2.1 + cu118，2026-11-24 实测）**：有官方预编译 wheel，**不要直接 pip 装**
（PyPI win_amd64 wheel 是 lite 版，无 `_ext`，算子静默回退 python）：

```bat
pip install mmcv==2.1.0 --no-cache-dir --only-binary :all: ^
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
```

索引规则：`https://download.openmmlab.com/mmcv/dist/<cuda>/<torch>/index.html`。
验证必须走子模块（顶层 `mmcv.ops` 不导出该类，完整版也一样）：

```python
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction, IS_CUDA_AVAILABLE
assert IS_CUDA_AVAILABLE
```

完整坑位记录见《mmcv_cuda_ops_问题整理.md》（平台机桌面留档）。

**Linux（torch 2.8）**：没有 openmmlab 预编译轮子，在**有 nvcc 的机器**上源码编译
（无需 GPU，编译节点即可），约 40-60 分钟：

```bash
bash build_mmcv.sh   # CUDA_HOME=/usr/local/cuda-12.8 FORCE_CUDA=1 MMCV_WITH_OPS=1
```

要点：
- `--no-build-isolation`（隔离构建环境缺 torch 会直接失败）
- `TORCH_CUDA_ARCH_LIST` 按目标 GPU 设置（4090 = 8.9）
- 编译产物装进与运行相同的 python 环境（共享文件系统可直接复用）

### 1.3 TensorRT

```bash
pip install tensorrt-cu12
```

已知坑（NAT/代理环境）：`tensorrt-cu12` 是 stub 包，安装时要从
`pypi.nvidia.com` 拉真实 wheel，若 SSL 证书校验失败：
- 方案 A：`pip download tensorrt-cu12-libs / tensorrt-cu12-bindings` 后本地 `pip install --no-deps`
- 方案 B：`SSL_CERT_FILE` 指向包含代理 CA 的 bundle
验证：`python -c "import tensorrt; print(tensorrt.__version__)"`（验证版本 10.13.3.9）

## 2. 使用方法

### 2.1 一键转换 + 验证

```bash
PYTHONPATH=/home/hq_det python trt_export_final.py \
    --ckpt /path/to/model.pth \
    --shapes 2048x2048 1536x2048 \
    --precisions fp32 fp16 \
    --batch 4 \
    --export-device cpu \
    --verify-img /path/to/real.jpg \
    --outdir ./trt_out
```

参数：
- `--shapes`：**必须与实际推理输入形状一致**（见 2.3）。可多个。
- `--precisions`：`fp32`（默认）/ `fp16`，可同时建。
- `--batch`：固定 batch 维（默认 1）。产线攒批打分时按需设（如 4）。
  plan 文件名会带 `_b4` 后缀。
- `--export-device`：ONNX trace 的设备，默认 cuda。**大模型 + batch>1 时
  建议 cpu**（Swin-L batch=4 在 24G 卡上 trace 会 OOM，CPU 内存充足），
  只影响导出速度，不影响产物。
- `--msda`：`auto`（默认，按 backbone.embed_dims 自动选）/ `fallback` / `batched`。
- `--verify-img`：真实图片做端到端检测对拍（推荐，随机图会让 topk 对比失真）。
- `--skip-export`：ONNX 已存在时只重建 plan。
- `--skip-verify`：跳过对拍。

产物：`trt_out/<ckpt名>_<H>x<W>_<精度>.plan` + 对应 `.onnx`。

### 2.2 TRT 化的推理流程（客户端接入）

引擎只覆盖模型主体，前后处理留在 torch/numpy：

```python
# 1) 预处理（与 hq_det predict() 一致）：BGR 图 -> 等比 resize(max边=2048) -> CHW float32
# 2) 引擎前向：img(1,3,H,W) [0,255] -> hidden_states(6,1,900,256) + references(7,1,900,4)
# 3) 后处理（torch）：
refs = list(torch.unbind(refs, dim=0))
preds = model.model.bbox_head.predict(hidden, refs, batch_data_samples=ds, rescale=False)
```

完整示例见 `trt_export_final.py` 的 `verify_e2e()`（含 ds 构造、top-k 匹配、测速）。

### 2.3 输入形状与 plan 绑定（重要）

`predict()` 按比例 resize 到 max 边 = image_size(2048)，**不同宽高比的图输入形状不同**；
Swin 的窗口 pad 是动态操作，ONNX 只能固定形状导出。因此：

- **一个 plan 只对一个 (H, W)**；产线图尺寸固定时建对应形状即可（40s/个）
- 形状不匹配时引擎不报错但输出垃圾（实测踩过：1536×2048 plan 喂 2048×2048 图 → 0 检测）
- 上线前务必用 `--verify-img` 对拍确认

### 2.4 服务化（WS 常驻服务）

`trt_serve.py` 把 TRT 引擎包成 websocket 常驻服务（单实例绑定一个 ckpt + plan + 形状）：

```bash
python trt_serve.py --ckpt /path/to/model.pth \
    --plan trt_out/model_2048x2048_fp32.plan \
    --shape 2048x2048 --port 8900
```

客户端协议（JSON over websocket）：

```python
import asyncio, base64, json, websockets

async def infer(image_path, conf=0.3):
    b64 = base64.b64encode(open(image_path, "rb").read()).decode()
    async with websockets.connect("ws://<host>:8900", max_size=64 << 20) as ws:
        await ws.send(json.dumps({"image_b64": b64, "confidence": conf}))
        return json.loads(await ws.recv())
# resp = {"detections": [{"bbox": [x1,y1,x2,y2], "score": .., "label": ".."}],
#         "time_ms": {"engine": .., "decode": .., "total": ..}, "error": null}
# bbox 为原始图片像素坐标（服务端已做 scale-back 与裁剪）
```

- 任意尺寸图片均可发：服务端等比 resize 到 max 边并 pad 到 plan 形状，pad 区域不产生检测
- 客户端示例见 `ws_client.py`
- 实测（4090，demo 图，WS 往返含 base64/resize/引擎/解码）：热身 **34~35ms/次**
- 与 phi_lerobot 的 policy_server 不同：检测服务不依赖 lerobot 栈，纯 websocket+JSON

## 3. 测试指标

RTX 4090, batch=1, 真实产线图（5120×5120），端到端检测对拍（IoU≥0.5 + 同类别，
检测数量/类别/框 IoU>0.99 完全一致）。eager 基线 = 原始模型（mmcv CUDA MDA 算子路径，
无导出补丁——见 §4 坑 6，性能基线禁止用补丁版 eager）。

| 模型 | eager | TRT fp32 (fallback) | TRT fp16 (fallback) | TRT fp32 (batched) | TRT fp16 (batched) |
|---|---|---|---|---|---|
| model A（Swin-T，48M） | 39.6ms | 29.7ms（**1.33x**）/ diff 0.0012 | **15.0ms（2.64x）** / diff 0.0020 | 31.9ms（1.24x）/ diff 0.0031 | 16.9ms（2.34x）/ diff 0.0020 |
| model B（Swin-L，~200M） | 168.1ms | 266.0ms（0.63x）/ diff 0.0010 | 172.1ms（1.02x）/ diff 0.0053 | **161.6ms（1.04x）** / diff 0.0015 | **87.6ms（1.92x）** / diff 0.0060 |

- score 最大偏差 = 端到端检测对拍中匹配框的 score 绝对差最大值（全部检测 IoU>0.99、类别一致）
- **选型**：Swin-T 级 → fp16 + `--msda fallback`（2.64x）；Swin-L 级 → fp16 + `--msda batched`（1.92x）；
  高精度保底场景 fp32：A 用 fallback（1.33x），B 用 batched（1.04x）

### 多卡汇总大表（耗时 + 精度，2048×2048 产线图，batch=1）

耗时 = 引擎 p50；精度 = 端到端检测对拍（IoU≥0.5 + 同类别，matched/max_score_diff），
基准为**各自机器的 eager**（4090/3090/3080）或 **4090 eager**（4080S，本机无 torch 环境）。
msda 配置与主表一致：T = fallback，L = batched。

| 卡 | 模型 | eager | TRT fp32 | TRT fp16 | fp16 提速 | fp16 显存 | 精度 fp32 | 精度 fp16 |
|---|---|---|---|---|---|---|---|---|
| 4090 24G | A Swin-T | 39.6ms | 29.7ms | **15.0ms** | 2.64x | — | 3/3 · 0.0012 | 3/3 · 0.0020 |
| 4090 24G | B Swin-L | 168.1ms | 161.6ms | **87.6ms** | 1.92x | — | 4/4 · 0.0015 | 4/4 · 0.0060 |
| 4080S 32G* | A Swin-T | 未测 | 39.4ms | **21.0ms** | 1.88x | 0.82GB | 3/3 · 0.0013 | 3/3 · 0.0022 |
| 4080S 32G* | B Swin-L | 未测 | 208.6ms | **113.3ms** | 1.84x | 2.42GB | 未测 | 4/4 · 0.0059 |
| 3090 24G | A Swin-T | 77.5ms | 58.4ms | **31.6ms** | 2.45x | — | 3/3 · 0.0054 | 3/3 · 0.0020 |
| 3090 24G | B Swin-L | 304.4ms | 357.2ms | **202.4ms** | 1.50x | — | 4/4 · 0.0009 | 4/4 · 0.0055 |
| 4070 12G | A Swin-T | 未测 | 70.1ms | **37.0ms** | 1.89x | 0.76GB | sanity* | sanity* |
| 4070 12G | B Swin-L | 未测 | 351.0ms | **199.9ms** | 1.76x | 2.36GB | sanity* | sanity* |
| 3080 20G | A Swin-T | 81.4ms | 73.6ms | **34.7ms**（重测） | 2.35x | 0.79GB | 3/3 · 0.0028 | 3/3 · 0.0072 |
| 3080 Ti 12G† | A Swin-T(dino2) | 79.8ms | 未测 | **43.6ms** | 1.82x | — | 未测 | 9/10 · 0.0041 |

- \* 4080S 为魔改 32G 版（4080 Super 核心，按 16G 口径）；本机无 torch 环境，
  精度对拍在 4090 上完成（跨卡张量导入 + head 解码 vs 4090 eager）
- \* 4070 的精度只有输出 sanity（finite/absmax 与 4090 一致），端到端 IoU 对拍
  待有 torch 环境后补；管线与 4080S 完全一致，风险低
- \† 3080 Ti 12G = Windows 平台机（**80 SM ≈ 3090 档**，非文档"3080 20G"的 68 SM），
  dino2/DET0308 (Swin-T 66 类)，torch 2.1.1+cu118 + mmcv 2.1.0 full（2026-11-24 实测）。
  精度对拍 10 图：数量 9/10（1 张阈值边缘丢 1 框）、分数差 mean 0.0041/max 0.0100、
  IoU min 0.986/mean 0.995，验收 PASS；业务 1836 张端到端 p50=117.9ms（含 GPU 锁排队）。
  引擎 43.6ms 与同档 Linux 卡（3090 34.1 / 3080 34.7，torch 2.8 导出 ONNX）差 ~25%，
  归因 **torch 2.1 导出的 ONNX 图结构**（4 次不同构建参数 43.6~54.6ms 均无法逼近 34.x，
  排除构建配置因素）；追平方法：在 Linux torch 2.8 机器重导 ONNX，目标机仅重跑 build。
- 性能排位（Swin-L fp16）：4090 87.6 > 4080S 113.3 > 3090 202.4 ≈ 4070 199.9 > 3080（未测 L）
- 上表已完成检测对拍的样本中，fp16 最大分数差在 1e-3 量级。部署前仍需按业务图、阈值和验收指标复测，DET0308 的结果见 §7。
- 规律：4070 被 200W 功耗墙拖平 3090；4080S 全面超 3090；fp32 档 4080S 与 4090 打平（带宽受限）

### batch 扩展实测（4090 vs 3090，model B fp16/baseline）

| 方案 | batch | 单图耗时 | FPS |
|---|---|---|---|
| 4090 原始 torch 基线（现产线） | 1 | 168.1ms | 5.95 |
| 4090 原始 torch 基线 | 4 | 163.8ms | 6.11 |
| 3090 TRT fp16 | 1 | 202.4ms | 4.94 |
| 3090 TRT fp16 | 4 | 200.1ms | 5.00 |
| 3090 TRT fp16 | 5 | ❌ 导出 OOM（24G 装不下 Swin-L 的 trace） | — |

**batch 结论（2026-11-19 用统一口径重测后更新）**：b4 单次调用耗时 = 4 图总耗时，
下表按**每图**折算。4090/4080S 实测显示 batch 不仅无摊薄，Swin-L 的 b4 单图
耗时反而明显劣化（tactic 选择随 batch 变化所致）；早前 3090 的 b4"持平"数据
测量口径存疑（实例已释放无法复测），以新数据为准——**batch 路线到头，产线
一律用 batch=1，换卡决策只看单图速度**。

| 方案 | batch | 单图耗时（折算） | 备注 |
|---|---|---|---|
| 4090 TRT fp16（Swin-T） | 1 | 15.0ms | b1 基准 |
| 4090 TRT fp16（Swin-T） | 4 | 17.3ms（69.0ms/4图） | 单图劣化 15% |
| 4080S TRT fp16（Swin-T） | 1 | 21.0ms | b1 基准 |
| 4080S TRT fp16（Swin-T） | 4 | 22.2ms（88.7ms/4图） | 单图劣化 6% |
| 4080S TRT fp16（Swin-L） | 1 | 113.3ms | b1 基准 |
| 4080S TRT fp16（Swin-L） | 4 | 210.4ms（841.4ms/4图） | **单图劣化 86%** |
| 3090 TRT fp16（Swin-T） | 1 | 34.1ms | 2026-11-19 重测（驱动 570） |
| 3090 TRT fp16（Swin-T） | 4 | 41.6ms（166.3ms/4图） | 单图劣化 22% |
| 3090 TRT fp16（Swin-L） | 1 | 199.5ms | 2026-11-19 重测（与旧 202.4ms 一致） |
| 3090 TRT fp16（Swin-L） | 4 | 208.3ms（833.2ms/4图） | 单图劣化 4.4%，但 p90 尖峰 999ms |
| 3080 TRT fp16（Swin-T） | 1 | 34.7ms | 2026-11-19 重测（驱动 595，旧 48.9ms 为驱动 535 + 旧 plan） |
| 3080 TRT fp16（Swin-T） | 4 | 49.4ms（197.7ms/4图） | 单图劣化 42% |

- b4 的 ONNX 导出时 batch 固化（每个 batch 一个 ONNX/plan，不能动态混用）
- Swin-L 导出 trace 在 24G 卡上 batch=5 OOM（24G 上限 b4；4080S 32G 无此限制）
- **b4 劣化普适且与负载相关**：五卡两种模型共 8 组 b1/b4 对比全部无收益
  （劣化 4%~86%），Swin-L 在 3090 上 b4 还出现 p90 尖峰（999ms vs p50 833ms）。
  4080S Swin-L b4 连续 5 轮 p50 波动仅 ±0.2%（2775MHz/274W 无热节流），
  劣化是 TRT tactic 选择随 batch 变化所致，非噪声
- 3080 b1 从 48.9ms → 34.7ms 的差异来自环境升级（驱动 535→595 + 本地重建
  plan），**旧 3080 数据已过时，以本次为准**

### Windows 3090 显卡 batch 扩展复测（2026-11-20，b1/b2/b4/b8 + 显存）

部署机上用真机图（5120×5120 画布 2048×2048，64 张 × 5 轮）复测 b2/b4，
补齐显存数据（b8 plan 构建失败，见下）：

| batch | 引擎 p50 | 吞吐 | 显存增量 | 显存峰值 |
|---|---|---|---|---|
| b1 | 199ms | 4.49 img/s | +48MB | 8.3GB |
| b2 | 415ms | 4.32 img/s | +96MB | 9.4GB |
| b4 | 835ms | 4.30 img/s | +192MB | 12.0GB |

- 延迟严格线性（b2=2.09×b1、b4=4.20×b1），**batch 无摊薄**；吞吐 b1 最高
- **每 +1 batch 约 +48MB 显存**（权重/激活副本），b4 峰值 12GB
- b8 ONNX 已导出（922MB），但 3090 上 plan 构建失败（6GB workspace 池
  上限不够；b8 引擎本身预计可行但按线性趋势无吞吐收益，未再投入）
- 显存采样注意：trtexec 式 build 过程峰值不含在本表（表为**推理**显存）；
  build 期 b4 需 ~10GB、b8 需 >12GB workspace（调 `set_memory_pool_limit`）
- 数据文件：部署机 `C:\deploy\bench_batch_result.json`

**batch 最终结论（三处独立验证一致）**：4090/4080S/3080 Linux、Windows 3090
部署机全部确认 b1 最优。产线一律 batch=1。

### 3090 替换 4090 的成本分析（按产线口径：3090+TRT vs 4090+原始 torch）

- 吞吐保留率：3090 TRT fp16 = 4090 原始基线的 **83%**（4.94 vs 5.95 FPS）
- AutoDL 租金：3090 ≈ 4090 的 60~70%
- **性价比 = 83% ÷ 65% ≈ 1.28x——成本敏感场景 3090+TRT fp16 可替换，省 ~25% 成本**
- 限制：单图延迟 202ms vs 168ms（慢 20%）；若 4090 也上 TRT fp16（87.6ms，
  15 FPS），性能优势回到 4090 侧（2.3x）——优化是普适的，两边都可以上
- 显存：两边同为 24G 级，batch 上限一致（Swin-L 上限 ~4）

### 3080（sm_86，20G）复测——明细

| 指标 | 数值 |
|---|---|
| 原始 eager 前向（warm） | 81.4ms（冷启动首帧 588.9ms，含 cudnn 算法搜索，常驻服务无此问题） |
| TRT fp32 引擎 | 73.6ms（仅比 eager 快 10%——fp32 下 TRT 优化空间小） |
| **TRT fp16 引擎** | **48.9ms（1.66x）** |
| 精度对拍 | fp32 3/3 diff 0.0028；fp16 3/3 diff 0.0072 |

**3080 比 3090 慢的硬件解释**：Swin 推理是算力+带宽混合负载，3080（GA102 20G 版）
带宽 760GB/s、SM 68 个——两项都低于 3090（936GB/s、82 SM），大特征图的显存搬运
是短板。**3080 已停产且性能不如 3090，不推荐作为产线卡**（在售卡里 4080 Super
同为 sm_89、带宽 736GB/s，已实测 fp16 T 21.0ms / L 113.3ms，是 4090 之下的最优选择）。

### 3090（sm_86）复测——plan 需按目标架构重新 build，ONNX 可直接复用

其他架构的 plan 同理需在目标架构上 build（A100 = sm_80、L40S/4090 = sm_89、
3090/3080 = sm_86、5090/5080 = sm_120）：ONNX 平台无关可直接复用，
在目标机器重跑 `--skip-export` 的 build + verify 即可。
A100（sm_80）实测数据待有环境后补充（TRT 10.13 / torch 2.8 cu128 均支持 sm_80，
管线无适配工作）。

| 模型 | eager | TRT fp32 | TRT fp16 | fp16 提速 |
|---|---|---|---|---|
| model A（Swin-T） | 77.5ms | 58.4ms | 31.6ms | **2.45x** |
| model B（Swin-L） | 304.4ms | 357.2ms | 202.4ms | **1.50x** |

- 精度与 4090 同级（A 3/3 diff 0.0054/0.0020；B 4/4 diff 0.0009/0.0055）
- 3090 ≈ 4090 的 43~47%（与 FP16 tensor core 算力比一致）
- 3090 的 TRT fp16 比同模型 4090 原始 eager 还快（31.6ms < 39.6ms）——旧卡+TRT 可追平新卡+torch

<a id="linux-3090-swint-http"></a>

### Linux RTX 3090 · Swin-T torch 服务端到端耗时（2026-12-02）

同机客户端以 `local_file` 调用 `POST /api/predict`，batch=1、单并发。两组真实验证 JPEG 各 120 张，均解码为 BGR 并缩放到 2048×2048 后送入模型。预热 20 个请求，再将两组图片混合打乱测两轮，共计 480 个计时请求。下表按原图尺寸汇总两轮数据，单位为 ms。

| JPEG 原图尺寸 | 客户端往返 p50 | 客户端往返 p95 | 服务端读图＋解码 p50 | 模型前向 p50 |
|---|---:|---:|---:|---:|
| 1280×1280 | **111.5** | 119.2 | 5.8 | 76.2 |
| 5120×5120 | **295.7** | 337.9 | 186.3 | 76.0 |

客户端从构造请求计时到读完并解析预测响应。服务端单独统计读取本地 JPEG 和 OpenCV 解码的耗时，并用 CUDA 事件测量 `HQDINO.forward`。两组的模型前向均约 76 ms。5120 原图的往返 p50 多出 184.2 ms，其中读图和解码的 p50 相差 180.5 ms。

测试环境为 Ubuntu 22.04、RTX 3090 24GB、torch 2.8.0+cu128 和原生 MMCV CUDA 算子。使用与 DET0308 配置一致的 66 类 Swin-T 和初始化权重，阈值 0.3 下所有请求均返回空检出。生产权重下的检测精度和有框响应耗时仍待验证。

### 4070（sm_89，12G）复测——plan 与源 GPU 绑定（SM 数，不止驱动）

环境：驱动 535.230.02（CUDA 12.2），TRT 10.13.3.9（cu12，从 4090 拷贝
site-packages 离线安装，见 §4 坑 8）。ONNX 直接复用（T=fallback / L=batched，
与 4090 推荐配置一致），**plan 在目标机本地重 build**（纯 TRT API，无需
torch/mmcv；Swin-T fp16 ~134s、Swin-L fp16 ~210s）。

| 模型 | TRT fp32 | TRT fp16 | fp16 提速 | fp16 显存 |
|---|---|---|---|---|
| model A（Swin-T） | 70.1ms | 37.0ms | **1.89x** | 0.76GB |
| model B（Swin-L） | 351.0ms | 199.9ms | **1.76x** | 2.36GB |

- 关键坑：**4090（驱动 580）上编译的 plan 在 4070（驱动 535）上不能跑**——
  myelin kernel JIT 失败（CUDA error 720 launch failure）。同架构 sm_89 +
  同 TRT 版本也不够，见 §4 坑 7
- **4070 ≈ 3090**：Swin-L fp16 199.9ms vs 3090 的 202.4ms 打平，Swin-T 反而
  更慢（37.0 vs 31.6ms）。实测跑满 200W 功耗墙（2700MHz、throttle 0x4），
  504GB/s 带宽（3090 为 936GB/s）+ 200W（3090 为 350W）抵消了 Ada tensor
  core 的代际增益。**本负载下 4070 对 3090 无升级价值**（3090 显存 24G、
  价格更低）；4070 ≈ 4090 的 40~50%
- **12G 跑 Swin-L 无压力**：fp16 推理峰值 2.36GB、fp32 也只 4.35GB——此前
  "Swin-L 需要 24G" 实为导出 trace 的临时显存，推理本身很小
- batch=4 未测：现有 ONNX 导出时 batch 已固化为 1，重导需 torch+mmcv+nvcc
  环境（4070 无）；batch 对延迟本无收益（compute-bound），暂缓
- 精度 sanity：输出 finite、absmax 与 4090 一致（5.9/1.0）；端到端 IoU 对拍
  需 torch 环境，待补

### 4080 Super（sm_89，魔改 32G）复测——16G 档位实测确认

实测卡为 4080 Super 核心的魔改 32G 版（80 SM / 320W / 3105MHz / 驱动 595.71.05，
按 16G 口径使用）。4090 plan 依旧不能复用（见坑 7），ONNX 复用 + 本地重建
（Swin-T fp16 ~258s、Swin-L fp16 ~386s）。

| 模型 | TRT fp32 | TRT fp16 | fp16 提速 | fp16 显存 |
|---|---|---|---|---|
| model A（Swin-T） | 39.4ms | 21.0ms | **1.88x** | 0.82GB |
| model B（Swin-L） | 208.6ms | 113.3ms | **1.84x** | 2.42GB |

- **Swin-T fp32 与 4090 打平**（39.4 vs 39.6ms）——fp32 档主要受带宽限制
- **比 3090 全面快 1.5~1.8x**（T fp16 21.0 vs 31.6ms、L fp16 113.3 vs 202.4ms），
  且 16G/32G 显存、更省电——**16G 档位里确认为 4090 之下的最优产线卡**
- ≈ 4090 的 66%（L fp16 113.3 vs 87.6ms）；比预估（~130ms）更好
- 注意魔改卡风险：32G 版换了显存颗粒，本次实测带宽/稳定性正常，但显存
  实际是 GDDR6（16G 版为 GDDR6X）——若批次不同带宽可能缩水，**验卡时先跑
  Swin-T fp16，21ms 上下为正常，接近 30ms 说明颗粒拖了带宽**
- **端到端精度对拍 PASS**（4090 eager 为基准，IoU≥0.5 + 同类别）：
  Swin-T 3/3 全匹配（4080 fp16 diff 0.0022、fp32 diff 0.0013；4090 自身
  fp16/fp32 为 0.0020/0.0031 同级）；Swin-L 4/4 全匹配（4080 fp16 diff
  0.0059、4090 fp16 diff 0.0060）。跨卡张量级 diff 大（hidden_states ~5）
  是坑 3 的 topk 重排现象，最终检测一致——对拍以端到端指标为准

### 16G 卡选型（4070 Ti Super / 4080 Super）——基于 4070 实测外推

先澄清：4070 本体只有 12G；16G 的是 4070 Ti Super（4080/4080 Super 也是 16G）。
**显存不是升级理由**：Swin-L fp16 推理峰值仅 2.36GB，12G 已绰绰有余。
升级收益只来自带宽与功耗墙（本负载对这两项敏感，见 3080/3090/4070 三卡交叉验证）：

| 卡 | 带宽 | 功耗墙 | Swin-T fp16 | Swin-L fp16 | vs 3090 (fp16) |
|---|---|---|---|---|---|
| 4070 12G | 504GB/s | 200W | 37.0ms（实测） | 199.9ms（实测） | ≈持平 |
| 4070 Ti Super 16G | 672GB/s | 285W | ~27ms（估） | ~150ms（估） | L 快 ~25%，T 仍慢 |
| 4080 Super 16G | 736GB/s | 320W | **21.0ms（实测）** | **113.3ms（实测）** | **全面快 1.5~1.8x** |
| 4090 | 1008GB/s | 450W | 15.0ms（实测） | 87.6ms（实测） | 2.3x |

- 4080 Super 已由魔改 32G 实测确认（见上节）；此前文档写带宽 816GB/s 有误，
  4080 Super 实为 736GB/s（256-bit × 23Gbps），4080 非 Super 为 717GB/s
- **要取代 3090，跳过 Ti Super 直接看 4080 Super**：实测全面超越 3090
  （T 1.5x / L 1.8x），是 4090 之下的最优产线卡
- 4070 Ti Super 夹在中间：Swin-L 明显快于 3090，但 Swin-T（吃带宽）仍不如
  3090——若只跑 Swin-L 级模型可以选它
- 任何卡都适用 §4 坑 7：plan 必须目标机本地 build（ONNX 可直接复用）

### `--msda` 两种导出模式的取舍

- `fallback`（默认）：逐 level grid_sample 展开——**Swin-T 级模型用这个**（MDA 占比小，
  展开算子不构成瓶颈，且省去 pad/cat 开销）
- `batched`：全部 level 融合成一次 grid_sample（pad 到最大形状 + 归一化坐标重映射）——
  **Swin-L 级模型必须用这个**（fallback 展开的数百个小算子在 TRT 里完全抵消卷积收益：
  fp32 0.63x / fp16 1.02x；batched 后 fp16 1.92x）
- 数值：batched 与 fallback 对拍等价（diff ~1e-5，坐标重映射舍入级）

### 适用性结论

- 两个尺寸级别现在都有真实加速路径（见上表"推荐配置"列）
- 如需进一步提速 Swin-L：下一个值得评估的方向是 FP16 + int8 校准

### MDA TRT plugin 路线调查记录（2026-11-18，结论：暂缓）

对 TRT 官方 plugin（`MultiscaleDeformableAttnPlugin_TRT`）做了完整可行性验证：

| 步骤 | 结果 |
|---|---|
| TRT 10.13 自带该 plugin（registry 确认，version "1" legacy） | ✅ 免编译 mmdeploy |
| custom_op + symbolic 导出 plugin 节点（INT32 元数据、4D value、静态 reshape） | ✅ |
| PARSE_OK / BUILD_OK / 运行 | ✅ |
| 数值对拍（强受控探针：value=arange、单点权重、指定坐标） | ❌ q 维语义不一致 |

探针发现：plugin 对 q0 的采样与 python 参考完全一致，但 q1 输出错误且
在不同 locs 配置下输出不变——指向 10.13 中 version "1"（legacy IPluginV2）
实现或其 ONNX parse 层的 q 维处理问题。已核对 NVIDIA 官方 CUDA kernel 源码
（索引语义与 mmcv 一致），问题在 plugin 封装层。

**结论**：batched GridSample（本分支方案）已拿到主要收益（Swin-T 2.64x /
Swin-L 1.92x）；plugin 路线等 mmdeploy 官方适配 TRT 10.x 新接口后再评估。
调查工件：AutoDL 3090 上 `/root/msda_plugin_step1.py`（单算子验证）、
`/root/msda_probe2.py`（探针）、`/root/step1_full.log`。

## 4. 原理与坑（为什么这么做）

1. **mmcv 可变形注意力 CUDA 算子是 ONNX trace 黑盒**
   eager 在 CUDA 上走 `MultiScaleDeformableAttnFunction`（编译算子），trace 后
   ONNX 图语义错误（表现为 hidden_states 与 eager 差 ~5，ORT/TRT 一致地错）。
   导出前 monkeypatch 为 `multi_scale_deformable_attn_pytorch`（纯 torch
   grid_sample 实现，数值差 ~1e-6），修复后各分段对拍 ≤1.3e-3。
2. **fairscale checkpoint / with_cp 必须透传或关闭**
   encoder 层被 `checkpoint_wrapper` 包装、Swin 开 `with_cp`，trace 时会
   崩溃或黑盒化。checkpoint 只是省显存的机制，透传不改变数值。
3. **topk query selection 对数值噪声敏感**
   DINO 的 pre_decoder 用 topk 选 proposal，fp32 重排引起的 ~1e-4 数值差会
   改变选中索引 → hidden_states 逐位差异大（~5），但**最终检测框/类别一致**
   （IoU>0.99，score 差 1e-3 级）。对拍必须用端到端检测指标，不能只看张量。
4. **对拍输入语义要一致**
   导出图内含归一化（输入 0-255），对拍时 eager 与引擎必须喂同一张原始图；
   不要"还原后"再喂（会人为制造 6+ 的假发散）。
5. **分段二分定位是排障利器**
   extract_feat / pre_transformer+encoder / pre_decoder / decoder 逐段导出
   对拍，能在一次运行内锁定第一处发散点。
6. **性能基线污染（本项目最大教训）**
   为 ONNX 对拍打的 eager 补丁（CUDA MDA 算子 → python fallback）会把 eager
   拖慢约 2 倍（Swin-L：真实 168ms vs 被污染 345ms）。曾据此错误上报
   "2.43x / 4.81x 加速"，后用同事在 4090D 上的产线数据（172ms）交叉验证才
   发现。**对拍参考与性能基线必须分开测**：对拍用补丁版 eager（语义对齐
   ONNX），性能基线用原始路径（无补丁）。
7. **plan 与源 GPU 绑定（SM 数 + 驱动，比架构绑定更严格）**
   4090（128 SM / 驱动 580）上编译的 plan，放到 4070（46 SM / 驱动 535）和
   4080 Super（80 SM / 驱动 595）上都能反序列化，但执行时 myelin kernel 全部
   失败（CUDA error 720 launch failure）。TRT 警告直接点名："device only
   supports 80 multiprocessors but the engine file requires 128"——**plan
   编码了源卡的 SM 数**，驱动更高（595>580）也救不了。同架构 sm_89 + 同
   TRT 版本（10.13.3.9）都不够。**结论：plan 必须在目标卡本地 build，
   没有捷径；ONNX 平台无关可直接复用。**
8. **镜像源装不了 TRT cu12，离线拷贝 site-packages 最省事**
   aliyun/tuna 的 `tensorrt-cu12` 系列只有 sdist（触发本地编译，失败），
   `tensorrt` 元包在 10.13+ 会解析到 cu13 变体（CUDA 13 需驱动 ≥580），
   NVIDIA 官方 pypi 索引 301。可靠做法：从已有机器打包
   `site-packages/{tensorrt,tensorrt_bindings,tensorrt_libs,nvidia/{cublas,
   cudnn,cuda_runtime,nvjitlink}}` 直接拷到目标机。注意：bindings 是 abi3
   但对 Python 版本有上限——3.14 会报 `_PyThreadState_UncheckedGet` 符号
   移除错误，**用 3.12 稳妥**。

## 5. 产物清单（本分支）

| 文件 | 说明 |
|---|---|
| `trt_export_final.py` | 一键转换工具（本文档 §2，含对拍与测速） |
| `trt_serve.py` | WS 常驻推理服务（§2.4） |
| `ws_client.py` | 服务客户端示例 |
| `build_mmcv.sh` | mmcv 源码编译（§1.2） |
| `windows_deploy/` | Windows 平台部署全套（见 `windows_deploy/README.md`） |

## 6. Windows 部署实测（magic_fox_ai 平台 + RTX 3090，2026-11-20）

部署形态：Windows 10/11 + 3090 24G（驱动 610.88）+ 平台自带 Python 3.10
（torch 2.1.1+cu118 / mmdet 3.3.0），TRT 10.13.3.9（bindings/libs 走 NVIDIA
pypi win_amd64 wheel + `tensorrt.py` shim，见 windows_deploy/README.md §2）。
plan 在目标卡本地 build（470MB，5 分钟）。服务：HTTP 18901，与 `model_sdk`
客户端完全兼容（`/api/predict` + `/api/batch_predict`）。

### Windows 3090 性能（5120×5120 产线图，阈值 0.3，200 张业务图，管线对齐后）

下表对应 **Swin-L、batch=1**。3090 上的 Swin-T 已测 Linux torch 服务的客户端往返耗时，Windows 上的同口径数据待测。[Linux Swin-T 端到端实测](#linux-3090-swint-http)

| 指标 | TRT fp16 b1 | 平台 torch eager b1 |
|---|---|---|
| 端到端 p50 | **252ms** | 293ms（TRT 延迟低 14.0%） |
| 端到端 p90 | 265ms | 310ms |
| 纯推理 p50 | **198ms**（std 20，Linux 3090 同模型引擎为 199.5ms） | 此轮无单列值 |
| 吞吐 | ~3.9 req/s | ~3.4 req/s |

**Windows 与 Linux 的 3090 对照。** Swin-L 的 TRT FP16 引擎 p50 分别为 198 ms 和 199.5 ms，相差约 0.8%。torch 记录的测试路径不同：早期 Windows 参考服务用 PyTorch 实现可变形注意力，`HQDINO.predict` 耗时 369 ms，那轮服务往返 p50 为 399 ms；Linux 的 304.4 ms 是原生 mmcv CUDA 算子路径的模型前向。上表 293 ms 来自后续的 Windows 平台服务。仓库缺少同模型、同接口的 Linux torch 服务往返数据，无法量化操作系统对端到端延迟的影响。[早期 Windows 测试记录](https://github.com/magic-visual-plus/hq_det/commit/3a8cbe00b98f2a2fc85f508fa049a77594049496)

耗时构成（TRT）：引擎 199ms + head 解码 3ms + base64/HTTP ~55ms。
同机调用改传 `local_file` 路径可省 base64 开销（~90ms → 总 ~230ms）。

### TRT vs torch 一致性（200 张，最终口径：管线对齐后）

**第一轮对比（管线未对齐）曾测得分数差 mean 0.046、数量一致率 77%——根因排查
确认这不是 fp16 精度问题**（fp32 引擎复测同样 0.046，排除精度；两处预处理
差异才是主因）：

1. 平台预处理含 `cv2.GaussianBlur(img, (3,3), 1.0)`，TRT 服务缺失 → 已补
2. 非方形图（如 2047×2867）：平台 resize 后不 pad 直接送模型，TRT 引擎固定
   2048×2048 必须 pad → 给平台 `det03.py` 的 DET0307-0309 分支补上
   "resize 长边 2048 + pad 方形"（坐标按 rate 还原；备份 det03.py.bak），
   与 TRT 输入、mmdet 训练分布（2048 pad batch）三方对齐

**管线对齐后（200 张，106 张有检出，165 匹配对）**：

| 指标 | 数值 | 说明 |
|---|---|---|
| 检出数量完全一致 | **96%** | 差异图 max 差 1 个，均为 0.3 阈值边缘 fp16 固有抖动 |
| 分数差 mean | **0.0048** | fp16 固有水平（4090 同管线对拍 0.003~0.007） |
| 分数差 p90 / max | 0.011 / 0.023 | |
| 匹配框 IoU | mean 0.957 / min 0.811 | |

结论：**TRT fp16 可用，精度与 torch eager 等价**（差异在 fp16 噪声范围内）。
此前"平台 vs TRT 0.046"的口径问题是预处理不一致，勿归因于 TRT。

注意：`det03.py` 补丁同时改变了平台 torch eager 对非方形图的行为
（从"不 pad"变为"pad 方形"，与训练分布一致）——该行为变化本身需业务验收。

部署流程/切流量/新机器复用步骤见 `windows_deploy/README.md`（3080/4080
同流程，单机约 30~40 分钟，其中 plan 本地构建 2~7 分钟）。

### batch/并发注意

- 本节的 3090 服务在多线程压测时出现排队超时，复测该服务时使用单并发。
- b1 引擎单流不支持无锁并发（共享 TRT ctx 会竞争）；**加锁后并发有效**，
  见 §8.4 并发实测（4080：4 并发 15→28 img/s，+85%）
- `ml_main.py` 的 `DETECTION_BATCH_SIZE`（det02 用，det03 不走）建议设 1
  （b4 全线劣化结论见 §3 batch 实测与「Windows 3090 显卡 batch 扩展复测」）


<a id="det0308-3080ti"></a>

## 7. Windows RTX 3080 Ti 12GB · DET0308（2026-12-02）

**推荐部署 TF32 FP32 plan，2026-12-02 现场生产仍运行 torch。** 两种 plan 均由同一份 fresh ONNX 在目标卡构建。TF32 FP32 允许 TensorRT 对适用算子使用 TF32，strict FP32 关闭 TF32，作为精度对照。TF32 FP32 在 120 张 11 月历史产线图上通过验收，同场客户端往返 p50 降低 12.6%，p95 降低 13.3%。FP16 精度未对齐。

### 精度对齐与验收

现场模型为 DET0308（Swin-T，66 类，900 个 queries），输入为 2048×2048 BGR，固定 batch=1，检测头在 torch 中解码。旧 ONNX 在 TRT FP32 和 ORT CPU 上均复现了相对 torch 的大幅偏差。现场用 `fresh_export5.py` 重做导出，在图内完成 BGR→RGB 和归一化，以堆叠张量调用 `extract_feat`，补齐 `img_shape`、`batch_input_shape` 和 `pad_shape`，显式串联 encoder 和 decoder，输出 `hidden_states` 和 `references`。

现场确认，3080 Ti 测试使用 **1280×1280 相机原图**，服务将其缩放到 2048×2048 后送入模型。据现场对约 92 万条日志的统计，1280×1280 原图占 99% 以上，另有少量 1279×1083、1024×1024 和 2048×1500。

两组均使用阈值 0.3。现场验收要求检出数一致率 ≥97%，且匹配框平均置信度绝对差 ≤3‰。每行延迟均与同轮 torch 比较。

| 样本 | 构建方案 | 检出数一致 | 置信度绝对差（平均 / 最大） | 平均 IoU | 往返 p50（TRT / torch） |
|---|---|---:|---:|---:|---:|
| 12 月 2 日产线图 | strict FP32 | 120/120（100%） | 1.5‰ / 4.5‰ | 0.9933 | 124.7 / 100.3 ms |
| 11 月历史图 | **FP32 开启 TF32** | **117/120（97.5%）** | **2.5‰ / 9.0‰** | **0.9931** | **101.5 / 116.1 ms** |
| 同组历史图，另轮对照 | strict FP32 | 113/120（94.2%） | 1.8‰ / 9.4‰ | 0.9933 | 117.5 / 103.7 ms |

重新导出后仍可观察到 DINO 的 top-k 对微小分差敏感。一次对照中，900 个 proposal 有 236 个排序位置变化，入选集合只差 1 个。历史图上 TF32 有 3 张检出数不同，差异集中在置信度接近 0.3 的框。strict FP32 在这组图上的平均分差更小，但检出数一致率低于 97% 验收线。

### 端到端耗时（客户端往返）

原报告 §3.2 统计一次请求从客户端发出到收到预测结果的总耗时，覆盖读图、解码、预处理、引擎前向、检测头解码和 HTTP 往返。

| 客户端往返指标 | TF32 FP32 | strict FP32 | torch（与 TF32 同轮） |
|---|---:|---:|---:|
| p50 | 101.5 ms | 117.5 ms | 116.1 ms |
| 平均值 | 107.8 ms | 118.4 ms | 119.6 ms |
| p95 | 122.5 ms | 132.5 ms | 141.3 ms |
| 最大值 | 262.0 ms | 273.1 ms | 327.9 ms |

strict FP32 单独一轮的 torch p50 为 103.7 ms，见上方精度对拍表。

**同尺寸原图的 Swin-T torch 服务对照。** 在 1280×1280 原图、2048×2048 模型输入、batch=1 下，Windows 3080 Ti 三轮客户端往返 p50 为 **100.3、103.7、116.1 ms**，Linux 3090 为 **111.5 ms**。3090 的结果落在 3080 Ti 三轮实测范围内，当前数据未显示稳定的端到端速度优势。两边的系统、测试图片和权重仍有差异，3090 使用初始化权重且全部为空检出。[Linux 3090 测试条件](#linux-3090-swint-http)

与 §6 的 Windows RTX 3090 torch 服务相比，3080 Ti 上两种 FP32 方案的单张端到端 p50 如下。两套服务分别使用 DET0308 Swin-T（每轮 120 张）和 Swin-L（200 张），图集也不同，因此这组数据只能比较各自业务负载下的响应时间。

| 服务 | 客户端往返 p50 | 相对 3090 torch 的延迟降幅 |
|---|---:|---:|
| RTX 3090 · torch · Swin-L | 293 ms | 基准 |
| RTX 3080 Ti · TF32 FP32 · Swin-T | 101.5 ms | 65.4% |
| RTX 3080 Ti · strict FP32 · Swin-T | 117.5 ms（11 月）/ 124.7 ms（12 月） | 59.9% / 57.4% |

评估 TRT 自身的收益应看 3080 Ti 同模型、同图集、同轮对照。TF32 FP32 比本机 torch 的 116.1 ms 少 14.6 ms（12.6%），strict FP32 在两轮对照中均比本机 torch 慢。

### 客户端并发与吞吐

12 月 2 日上午的 4307 个生产请求中，4230 个为单张（98.2%），平均负载约 1.5 req/s。下表为 400 张历史图通过 `/api/predict`、`local_file` 模式压测的结果。各档引擎 batch 均为 1，GPU 锁串行执行引擎和检测头，多请求可重叠解码与预处理。

| 客户端并发 | 吞吐（req/s） | 客户端往返 p50 |
|---:|---:|---:|
| 1 | 7.69 | 103.6 ms |
| 2 | 12.43 | 152.0 ms |
| 4 | 12.99 | 305.7 ms |

TF32 FP32 单并发时，引擎 p50 为 70.4 ms，检测头平均耗时 9.3 ms。现场估算 HTTP、读图解码、预处理和主机到显卡的数据传输合计约 20 ms。双并发比单并发多处理约 62% 的请求，单请求 p50 增加 48.4 ms。四并发的吞吐仅再增 0.56 req/s。压测期间 GPU 利用率为 82%–95%，功耗约 320 W（上限 350 W）。

### GPU Boost 核心锁频复测

12 月 2 日的现场记录给出了 GPU 利用率和功耗，锁频状态、目标 MHz 和负载下实际 MHz 均未记录。上表的 101.5 ms 是 TF32 的端到端 p50，锁频带来的延迟变化需单独做对照。

锁频作用于整张卡。18900 和 18990 共用这张 3080 Ti，调整频率也会影响生产进程，因此在允许变更 GPU 设置的时段复测。以下命令适用于支持锁频的驱动，在管理员 CMD 中执行。[NVIDIA 命令参考](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

1. 用 `nvidia-smi -L` 确认 3080 Ti 的编号。在默认 GPU Boost 状态下，预热同一份 TF32 plan，再用固定图集和客户端并发测一轮。另开 CMD 采样实际图形时钟、利用率、功耗和温度，两轮使用相同的采样方式。

   ```bat
   set /p "GPU_ID=3080 Ti GPU index: "
   nvidia-smi -i %GPU_ID% --query-gpu=timestamp,clocks.current.graphics,utilization.gpu,power.draw,temperature.gpu --format=csv -l 1
   ```

2. 在管理员 CMD 中查询支持的频点，从中选取默认轮预热后能持续达到的一档，将上下限设为同一 MHz。驱动若返回 `Not Supported`，记录该结果并结束锁频测试。

   ```bat
   set /p "GPU_ID=3080 Ti GPU index: "
   nvidia-smi -i %GPU_ID% -q -d SUPPORTED_CLOCKS
   set /p "GPU_MHZ=Target graphics clock (MHz): "
   nvidia-smi -i %GPU_ID% -lgc %GPU_MHZ%,%GPU_MHZ%
   ```

3. 从采样输出确认负载下的实际 MHz，按默认轮相同条件复跑。两轮分别记录引擎 p50、客户端往返 p50/p95、吞吐、功耗和温度。结束后在设置锁频的 CMD 执行 `nvidia-smi -i %GPU_ID% -rgc`，确认驱动报告已恢复默认时钟策略。

### 现场复跑、切换与回滚

以下文件位于 3080 Ti 现场 Windows 机器。平台从 `D:\magic_fox_ai_10_31\resources\backend` 启动 `ml_main.py`，生产端口是 18900。2026-12-02 的验证使用独立的 18990 端口。

| 用途 | 现场脚本（位于 `%TEMP%`） | 产物（位于 backend 下的 `trt_models`） |
|---|---|---|
| 共用 ONNX | `fresh_export5.py` | `18fa2b05_2048x2048_fresh.onnx`（opset 17，196 MB） |
| TF32 FP32，部署候选 | `build_tf32.py` | `18fa2b05_2048x2048_fresh_fp32_tf32.plan`（现场构建 57.7 s） |
| strict FP32，精度对照 | `build_fresh_plans.py` | `18fa2b05_2048x2048_fresh_fp32.plan` |

1. **构建。** 在目标卡用上表对应脚本构建 plan。该机在 WDDM 下同时承担显示输出，现场记录桌面应用占用约 3–4 GB 显存，构建前应先释放测试通道占用的显存。
2. **复跑。** 在 Windows CMD 中启动测试服务：

   ```bat
   cd /d D:\magic_fox_ai_10_31\resources\backend
   set "TRT_PLAN=%CD%\trt_models\18fa2b05_2048x2048_fresh_fp32_tf32.plan"
   set "TRT_PORT=18990"
   python.exe trt_service_det0308.py
   ```

   核对 `trt_service.log` 中的 `SERVE_READY` 和实际 plan 路径。在第二个 CMD 中运行现场 A/B 脚本，输入 11 月历史图目录。同一轮使用相同的 120 张图、阈值 0.3，与生产 torch 对照：

   ```bat
   cd /d "%USERPROFILE%\Desktop\丢图log"
   set /p "IMAGE_ROOT=请输入现场历史图目录: "
   "D:\magic_fox_ai_10_31\resources\backend\python.exe" ab_test_fp16.py 120 "%IMAGE_ROOT%"
   ```

   对拍脚本沿用现场文件名，引擎精度由服务启动时加载的 plan 决定。复测 strict FP32 时，将 `TRT_PLAN` 换成表中 strict FP32 文件，重启 18990 并使用同一图集。各轮汇总保存在现场的 `ab_fresh_*.log`。双并发吞吐抽测可在同目录运行 `bench_throughput.py 2 25`（2 个 worker，各 25 个请求）。
3. **切换。** 待业务确认阈值边缘框的差异可接受，在 backend 目录将 `ml_main.py.trt.bak_20261202` 中的默认 plan 改为上面的 TF32 文件，确认 `ml_main.py.torch.bak` 可用于回滚，再执行 `copy /y ml_main.py.trt.bak_20261202 ml_main.py` 并由平台重启后端。检查 `http://127.0.0.1:18900/health`、启动日志中的实际 plan 路径，以及一张业务图的预测结果。
4. **回滚。** 在 backend 执行 `copy /y ml_main.py.torch.bak ml_main.py`，由平台重启后端，确认 18900 恢复 torch 预测。现场报告记录时尚未切换生产。

切换后可用 `backend\trt_latency.log` 对照逐请求的 `cost_ms`、`engine_ms`、`head_ms`、检出数和错误。平台侧用 `infer_latency_tailer.py` 记录 `http_roundtrip` 与 `infer_total`，按一个班次观察打分、丢图率和往返延迟。
## 8. Windows 4080 16G 产线切换实录（DET0308 18fa2b05，2026-12-07）

主机：magic_fox_ai_10_31 桌面端，RTX 4080 16G，Windows build 28000，平台自带
Python 3.10（torch 2.1.1+cu118 / mmdet 3.3.0 / TRT 10.13）。
模型：DINO-4scale + ResizeSwinTransformer（embed_dims 96, depths [2,2,6,2]），
66 类，image_size 2048。plan 全部在本机 build（plan 绑 SM 数，勿跨卡拷贝）。

### 8.1 基线：torch eager fp32（切换前产线，18900）

| 指标 | 数值 |
|---|---|
| 引擎纯推理 p50 | ~80ms（3080Ti 档代理实测 79.8ms） |
| 服务 predict p50 | 92ms（服务日志） |
| e2e p50（HTTP+b64） | 107.9ms（≈9 img/s 单流） |

### 8.2 TRT 引擎（本机 build + 精度验收，120 图 sweep，阈值 0.3）

| plan | build | 引擎 p50 | e2e p50 | count-exact | 分数差 max | 备注 |
|---|---|---|---|---|---|---|
| fp32 | 74s | 40.1ms | — | 98% | — | 高精度保底 |
| **fp16（已选产线）** | 254s | 21.5ms | **64.8ms** | **97%**（方图 99%/非方 88%） | 0.0287（方）/0.0070（非方） | IoU 0.995；差异全为 0.3 阈值边缘 1~2 框 |
| fp16_stable（钉层实验） | 153s | 25.1ms | 65.7ms | 93%（方图 95%） | 0.0138（方）/0.0049（非方） | 敏感层钉 fp32（norm 72/softmax 30/gridsample 48/reduce 14/topk 1）：分数差减半但 count 反降，弃用留档 |

- 对拍参照：patched torch fp32 服务（18991，同管线）；验收口径 §6：count ≥95%、
  分数差 mean ≤0.01、IoU ≥0.95 → **fp16 97% PASS**
- 残余差异全部为 0.30x 阈值边缘框（与 §6 / 1c93d7d6 验收同类，fp16 固有抖动，
  topk 选 query 对 fp16 噪声敏感，文档 pit 3），钉层无法根除

### 8.3 batch 实测（4080 本机，fp16 引擎，随机输入 + 真图精度对拍）

| batch | 单图耗时 | 吞吐 | 精度对拍（vs b1） |
|---|---|---|---|
| b1 | 24.0ms | **41.6 img/s** | 基准 |
| b2 | 24.7ms | 40.5 img/s | 4/4 匹配，max diff 0.0098 |
| b4 | 25.4ms | 39.3 img/s | 4/4 匹配，max diff 0.0048 |

结论：**batch 无摊薄反而更慢**（tactic 随 batch 变化），与 §3 2026-11-19 重测
结论一致 —— **产线一律 b1**。TRT 引擎输入恒为 2048² 画布，batch 组成不影响
单图输入，故 b2/b4 精度不坏；但吞吐无收益，batch 路线出局。
（torch 侧 det03 batch_predict 整批前向是非方图精度劣化根源之一，
TRT 服务端已按图循环 b1，不受影响。）

### 8.4 并发实测（bs=1，真实产线图 e2e，加锁版服务）

单实例（TRT_MAX_CONCURRENCY 不设限，压测端加压）：

| 并发 workers | 吞吐 | 时延 p50 |
|---|---|---|
| 1 | 15.1 img/s | 62.6ms |
| 2 | 24.4 img/s | 77.6ms |
| **4** | **27.9 img/s** | 139.8ms |
| 8 | 27.6（饱和） | 283.8ms |

双实例轮询（18992+18993，同卡）：

| workers | 吞吐 | 时延 p50 |
|---|---|---|
| 4 | 34.0 img/s | 111.0ms |
| 8 | 34.2（饱和） | 227.6ms |

- 收益来源：CPU 预处理（解码/resize/blur/b64）与 GPU 段（引擎 24ms + head
  解码 ~15ms）重叠；单实例 4 并发即贴近 GPU 上限
- **锁是前提**：TRT ctx / torch head 被并发请求共享，无锁会竞争出错；
  `trt_service_det0308_mt.py` 用 `GPU_LOCK` 串行 GPU 段 + `REQ_SEM` 限流
- **最优配置 = bs1 + 单实例 4 并发**：cap=4 + 6 请求方实测 28.9 img/s
  （多余请求排队，时延有界）；`TRT_MAX_CONCURRENCY` 环境变量可调

### 8.5 与 4090 基线对比

| 方案 | e2e p50 | 单流吞吐 |
|---|---|---|
| 4090 torch fp32（基线） | ~67.5ms | ~15 img/s |
| 4080 TRT fp16 单流 | 64.8ms（1.04x） | 15.4 img/s（持平） |
| 4080 TRT fp16 4 并发 | —（排队 p50 140ms） | **27.9 img/s（1.9x）** |
| 4080 双实例 4 并发 | — | **34 img/s（2.3x）** |

### 8.6 产线切换（2026-12-07 已执行）

1. 预处理对齐前置：平台 `det03.py` DET0307-0309 分支补 "resize 长边 2048 +
   pad 方形"（备份 det03.py.bak_1207，torch 服务下次重启生效）；
   TRT 服务自带同样预处理（resize+pad+GaussianBlur(3,3,1.0)），不依赖 det03.py
2. 切换：`windows_deploy\switch_service.bat trt`
   （停 torch → 起 `trt_service_det0308_mt.py` 于 18900，默认原 fp16 plan，
   `TRT_MAX_CONCURRENCY=4`；15s 内 healthy）
3. 切换后校验：9 张抽检 vs torch fp32 基线 → 9/9 count 全对，
   min IoU 0.994，max 分数差 0.0142；e2e p50 65.5/64.0ms；4 并发 26.7 img/s
4. 回滚：`switch_service.bat torch`（ml_main.py 回 18900），plan/脚本均留档

耗时监听：服务每请求输出 `REQLOG {...}`（cost/queue/engine/head/dets）到
`windows_deploy\trt_service_18900.log`；实时聚合：
`python windows_deploy\watch_trt_latency.py windows_deploy\trt_service_18900.log 10`

### 8.7 变更清单（本机）

| 项 | 内容 |
|---|---|
| 平台 det03.py | DET0307-0309 预处理补丁（非方图 pad 对齐；备份 .bak_1207） |
| windows_deploy/trt_service_det0308_mt.py | 产线 TRT 服务：默认原 fp16 plan、GPU_LOCK、REQ_SEM（TRT_MAX_CONCURRENCY，默认 4）、REQLOG 耗时日志 |
| windows_deploy/switch_service.bat | trt/torch/status/stop 一键切换（PID 检测兼容 netstat 隐藏 LISTENING 的 build：netstat → Get-NetTCPConnection → 进程命令行匹配；**在 cmd/资源管理器运行，勿在 git-bash 调用**） |
| windows_deploy/watch_trt_latency.py | REQLOG 实时聚合监视（p50/p90/queue/engine/head） |
| windows_deploy/ 其余 | sweep_accuracy / bench_e2e / bench_concurrent / bench_bs / torch_service_patched_18991 / build_fp16_stable / verify_fp16_stable_engine（测试工具） |
| trt_models/ | 12-07 重建 fp16/fp32 plan（旧 .bak1207）、fp16_stable、bs_test/b2+b4 |
| 产线 18900 | torch fp32 → TRT fp16 b1 + 4 并发（已生效） |
| 未改 | ml_main.py（DETECTION_BATCH_SIZE=4 仅 det02 用）、model_sdk、app |

## 9. V183 DET0307 Swin-L 上线实录（3fbfc251，4080 16G，2026-12-10）

模型：V183（DET0307，dino2 族 DINO-4scale + ResizeSwinTransformer，
embed_dims 192 / depths [2,2,18,2] / 218.7M 参数，13 类，推荐 conf 0.286），
ckpt 877MB（用户 OSS 提供）。plan 全部本机 build：ONNX 导出 923MB →
fp32 plan（build 100s，引擎 227.5ms）→ **fp16 plan（build 365s，470MB，
引擎 p50 125.3ms）**。`--msda batched`（embed_dims≥128 自动选中）。
首次对拍（trt_export_final 验证路径）：eager fp32 9 框 = TRT fp16 9 框
全匹配，max 分数差 0.0077（fp16 噪声级）。

### 9.1 耗时对比（torch fp32 vs TRT fp16，同一 V183 模型）

| 指标 | torch fp32 | TRT fp16 | 倍率 |
|---|---|---|---|
| 引擎纯推理 p50 | 269.3ms（unpatched eager，`bench_torch_v183.py`，2048 canvas） | 127.1ms（产线 REQLOG p50） | 2.1x |
| 单流 e2e p50 | **340ms**（经 18900 代理链路，受控 20 次） | **182ms**（产线 REQLOG cost p50） | 1.9x |
| 4 并发 p50 | 1580ms | ~300ms | ~5x |
| 4 并发吞吐 | **2.3 img/s** | **~6 img/s** | 2.6x |
| 真实流量 e2e（815 笔，capture proxy 计时） | p50 425ms / p90 2173ms / mean 940ms | （此前 TRT 档 p50 182ms） | — |
| GPU 功率 | load p50 288W / max 291W（91% TDP 320W），SM 2625-2775MHz，41-50°C | 同左 | 无降频 |

注：真实流量 p90 飙高（2.1s）为调用方突发并发在 torch 2.3 img/s 吞吐上限上
排队所致；TRT 档并发上限 ~6 img/s，p90 可压到 ~300ms 内。

### 9.2 精度对拍（70 图 @ conf 0.286：40 有检出 + 30 空图，`sweep_v183_compare.py`）

| 指标 | 结果 | 门槛 | 判定 |
|---|---|---|---|
| IoU（194 对匹配框） | mean 0.9925 / min 0.9640 | ≥0.95 | PASS |
| 分数差 | mean 0.0036 / p90 0.0071 / max 0.028 | ≤0.01 | PASS |
| count-exact | 62/70 = 88.6% | ≥95% | FAIL（边缘框） |

- 9 个未匹配 torch 检出框 conf 全部 0.2871~0.2938，即 0.286 阈值边缘 fp16
  固有抖动（pit 3，与 §6/§8.2 同类）；8 张分歧图改用 0.30 复测 → 7/8 一致
- 产线节点实际下发 threshold 0.4，远离噪声带，边缘抖动对产线无可观测影响
- 样本偏严：401 张验证集有检出图全取（产线 94% 为空图，天然 100% 一致）

### 9.3 并发实测（V183 fp16 b1 引擎，独立端口 18990，产线 torch 栈共存）

GPU_LOCK 串行化引擎推理（b1 ~127ms/张 → 理论上限 7.9 img/s），REQ_SEM 仅控制
在途请求排队深度；预处理在锁外与引擎重叠。实测（48~72 任务，9 框真图 @0.286）：

| TRT_MAX_CONCURRENCY | 吞吐 | p50 | p90 | 备注 |
|---|---|---|---|---|
| 4（原默认） | 5.3 img/s | 769ms | 1021ms | 引擎吃不满 |
| **8（新默认）** | **7.3 img/s** | 1079ms | 1089ms | 上限 92%，p50≈p90 最平稳 |
| 12 | 7.2 img/s | 1623ms | 1644ms | 无增益，纯排队延迟 |

结论：**并发加大只到 8 为止**——吞吐由串行引擎封顶（~7.9 img/s），SEM>8 只是
增加排队延迟。要再提吞吐需 batched 引擎（b4/b8 重建 plan）或多实例分卡。
`start_v183.bat` 默认已改 TRT_MAX_CONCURRENCY=8；测试实例脚本
`bench_trt_v183.bat <N>`（端口 18990）。

**上传优化后独占 GPU 复测**（§9.3a 改动生效，torch 栈停用、GPU 独占，
`bench_thr_matrix.py`，sanity 9 框全对）：

| 场景 | 吞吐 | p50 | 备注 |
|---|---|---|---|
| single n=20 | — | **156ms** | 与 §9.3a 一致 |
| con4 | **7.4 img/s** | 534ms | 已打满引擎上限（94%） |
| con8 | 7.4 img/s | 1071ms | 吞吐无增益，延迟=队列深度（Little 定律） |
| con12 | 7.4 img/s | 1604ms | 同上 |

修正结论：**上传优化后 con4 即达吞吐上限**（此前 con4=5.3 是共享 GPU +
慢上传的保守值）；SEM 只决定突发排队深度，不再影响吞吐。默认 8 仅保留
突发余量（相机并发突发时在途请求可立即进预处理），改回 4 也完全可用。

### 9.3a 预处理/上传加速（2026-12-10，已实现上传路径）

产线图 1024² 实测各阶段：decode 7ms / resize 1.5 / blur 1.5 / **上传 14ms
（float32 permute+contiguous 在 CPU，50MB 拷贝）**。已改
`trt_service_det0308_mt.py`：uint8 直传 GPU（12.6MB）→ GPU 上 permute/float/
contiguous（默认流），进 GPU_LOCK 前同步默认流（引擎在独立 `torch.cuda.Stream`，
必须防竞态）。像素结果与原路径 bit 级一致。

| 指标 | 改前 | 改后 |
|---|---|---|
| 单流 cost p50（无排队） | 182.7ms | **155ms** |
| con8 吞吐 | 7.3 img/s | 7.3 img/s（引擎封顶，不变） |
| 对拍（vs torch fp32，IoU 匹配） | — | 9/9，max 分数差 0.0049 |

未采用的选项（评估结论）：
- GPU 解码（nvJPEG/DALI）：平台 OpenCV 无 CUDA 构建，需引新依赖，decode 仅 ~7ms，不值得
- GPU resize/blur：会把 1.5ms CPU 挪进 GPU 串行段，**降低**吞吐上限，不做
- CPU 绑核：20 核，CPU 侧总量 ~30ms/笔且多线程已分散，绑核收益边际（如需可
  `start /affinity <hex>` 实验）
- 吞吐再上一档的正解：batched 引擎（b4/b8 重建 plan，参考 §8.3 batch 实测）

### 9.4 产线形态（2026-12-10 现状：torch 采集档）

- **18900** = `capture_proxy_18900.py`：透明转发 → 18996，并把真实流量落盘
  `windows_deploy\capture_18900\`（index.csv 每笔含 ms/model_id/threshold/n_det；
  images\ 解码落盘；responses\ 原始响应；_replay\requests\ 原始请求体，可复放）
- **18996** = `torch_main_18996.py`：ml_backend 全栈（FastAPI，ml_main 同构），
  V183 权重钉在产线 model_id **f61c7c79**（load_model 包装 + predict/batch_predict
  强制路由 V183，复刻 TRT 服务"不校验 model_id 一律返回 V183"语义；
  现网另有 model_id 2cb17f89 等多 ID 混发，快照无此模型，不路由会 500）
- 模型快照改单条目：`model_snapshot\md_snapshot.pkl`（备份
  `md_snapshot.pkl.bak_20261210_trt_era`，原 12 条含 11 个 DET0308）
- 启动（必须分离进程，会话后台任务有 10min 回收上限）：
  `cmd /c windows_deploy\start_torch_stack.bat`
- 回切 TRT：`switch_service.bat v183`（start_v183.bat：V183 fp16 plan +
  classes_v183.json + conf 0.286 → 18900）或 `switch_service.bat trt`（DET0308）
- 流量参考：真实产线 ~1 笔/3-5s（batch_predict 为主，threshold 0.4，
  检出分布 94% 空图 / 少量 1-2 框）

### 9.5 真实流量画像（4080 真机，capture proxy 实测）

**torch 采集档**（2026-12-10 17:43-18:23，`capture_18900\index.csv`）：

| 指标 | 数值 |
|---|---|
| 请求量 | 815 笔 / 40min ≈ 1 笔/3s |
| 接口 | /api/batch_predict 为主（单图 batch），少量 /api/predict |
| 下发 threshold | 0.4（管线节点 confidence，非 V183 推荐 0.286） |
| model_id | f61c7c79（当前管线）+ 2cb17f89（旧管线混发）等多 ID |
| e2e（代理计时） | p50 **425ms** / p90 **2173ms** / mean 940 / max 2623 |
| 成功率 | 815/816（唯一失败 = 切换窗口 500） |
| 检出分布 | 751 空（94%）/ 51×1 框 / 少量 2 框 |

p90 飙高根因：调用方突发并发（多相机）在 torch fp32 2.3 img/s 吞吐上限上排队；
TRT 档上限 ~7.3 img/s（con8），同流量 p90 可压至 ~300ms 内。

**TRT 档 REQLOG 全量分析**（n=4641 笔，`trt_service_18900.log`，并发上限 4）：

| 指标 | 数值 | 结论 |
|---|---|---|
| queue_ms | p50=0 / p90=0 / 99% <5ms / max 271 | 并发 4 上限在产线从未打满 |
| cost_ms（无排队） | p50 **182.7ms** / p90 360 | **182ms = 等效单流耗时** |
| engine_ms | p50 127.5 | 其余 ~55ms = decode/resize/blur/upload/head/HTTP |

即：产线典型单笔 ~183ms；182ms（§9.1）与 155ms（§9.3a 上传优化后）
均为单流口径；con4/con8 压满口径见 §9.3（769/1079ms p50，吞吐换延迟）。

### 9.6 验证手段清单（每个数字怎么来的）

| 结论 | 验证手段 | 工具/脚本（windows_deploy\） |
|---|---|---|
| torch 基线 269.3ms | unpatched eager 基准，**断言 CUDA MDA 生效**（pit 6 基线污染），2048 canvas+GaussianBlur(3,3,1.0) 对齐平台管线 | `bench_torch_v183.py` |
| torch 服务 e2e 323/340ms | ml_backend DET03Predictor 同构服务实测（产线等价管线，无 blur） | `torch_v183_18995.py`（18995） |
| TRT 引擎 127ms、排队、cost | 服务每笔 REQLOG（engine/queue/cost/head/dets）落日志后聚合 | `watch_trt_latency.py` / grep REQLOG |
| fp16 精度验收（§9.2 三指标） | 401 池 torch 全量 → 40 检出+30 空图对拍 TRT，IoU≥0.5 同标签贪心匹配，§8.2 口径 | `sweep_v183_compare.py` |
| 边缘框定性 | 未匹配框 conf 全落 0.287-0.294 → 改 0.30 阈值复测 8 张分歧图（7/8 一致） | 复测脚本（会话内） |
| 上传路径优化无回归 | 像素级：uint8→GPU permute/float 与 CPU float32 转换语义逐值相等；对拍 torch：IoU 匹配 9/9，max 分数差 0.0049 | 18990 实例 + 对拍脚本 |
| 并发扫描 4/8/12 | **独立端口 18990 起测试实例**，ThreadPoolExecutor N 工作者 48-72 任务，不扰产线 | `bench_trt_v183.bat <N>` |
| 真实流量 e2e | capture proxy 逐笔计时落盘（ms/model_id/threshold/n_det），请求体可复放 | `capture_proxy_18900.py` + `capture_18900\` |
| 182ms=单流结论 | REQLOG queue_ms 分布（99% <5ms）+ 无排队 cost 条件聚合 | grep REQLOG + 统计脚本 |
| GPU 功率/降频排查 | nvidia-smi 采样：idle 47W，load p50 288W / max 291W（91% TDP 320W），SM 2625-2775MHz，41-50°C，mem 9.65/16GB —— 计算型满载无降频 | `nvidia-smi --query-gpu` |
| 现网 model_id 发现 | 调用方走 MySQL `vision_backend.model_pipeline_node`（非 SQLite）：object_detection 节点 param.basic_config.model_id | pymysql 查询 |
| TRT 导出首次对拍 | trt_export_final 验证路径：eager fp32 vs TRT fp16 逐框匹配 | `trt_export_final.py` 验证分支 |