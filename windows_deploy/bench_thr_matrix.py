# -*- coding: utf-8 -*-
"""TRT V183 exclusive-GPU throughput matrix: single / con4 / con8 / con12."""
import json, time, statistics as st
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:18990/api/predict"
IMG = r"D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid\301ed50b-63e3-4e2d-8feb-4608df0e9a86\70bc6caa-9121-4980-90af-8e4ddf84ad4b.jpg"

def call(i=0):
    body = json.dumps({"image_data": IMG, "source_type": "local_file",
                       "threshold": 0.286, "model_id": "x", "request_id": "thr"}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        j = json.loads(r.read())
    return (time.time() - t0) * 1000, len(j.get("predictions", []))

ms0, d0 = call()
print(f"sanity: dets={d0}", flush=True)
for _ in range(3):
    call()
for _ in range(20):
    call()
lat = sorted(call()[0] for _ in range(20))
print(f"single n=20: p50={lat[10]:.0f} p90={lat[18]:.0f} mean={st.mean(lat):.0f}", flush=True)

for workers, n in ((4, 48), (8, 64), (12, 72)):
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda i: call(i)[0], range(n)))
    wall = time.time() - t0
    res.sort()
    print(f"con{workers} n={n}: thr={n/wall:.1f} img/s  p50={res[n//2]:.0f} "
          f"p90={res[int(n*0.9)]:.0f} max={res[-1]:.0f}", flush=True)
