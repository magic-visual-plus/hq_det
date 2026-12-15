# Engine-level parity check for the fp16_stable plan (torch eager vs TRT on real image).
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, r"D:\magic_fox_ai_10_31\resources\backend\lib\site-packages")

import trt_export_final as tef

CKPT = r"D:\magic_fox_ai_10_31\resources\backend\ckpts\predict\18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234.pt"
IMG = r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid\301ed50b-63e3-4e2d-8feb-4608df0e9a86\0a4667cc-7598-4c54-a72b-a984e552ec01.jpg"

plans = sys.argv[1:] or [
    r"D:\magic_fox_ai_10_31\resources\backend\trt_models\18fa2b05_2048x2048_fp16_stable.plan",
    r"D:\magic_fox_ai_10_31\resources\backend\trt_models\18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234_2048x2048_fp16.plan",
]

model, mm = tef.build_model(CKPT, device="cuda:0")
for p in plans:
    if not os.path.exists(p):
        print(f"SKIP missing {p}")
        continue
    tef.verify_e2e(model, mm, p, 2048, 2048, sample_img=IMG)
