# -*- coding: utf-8 -*-
"""Concurrent-client throughput bench: N workers, each loops over the image pool.
Usage: bench_concurrent.py <ports,comma-separated> <workers> <rounds> [label]
Workers are assigned round-robin across ports (2 ports = 2 service instances).
Reports aggregate throughput (img/s) and per-request latency p50/p90.
"""
import base64, json, os, sys, time, threading, urllib.request

PORTS = [int(p) for p in (sys.argv[1] if len(sys.argv) > 1 else "18990").split(",")]
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
LABEL = sys.argv[4] if len(sys.argv) > 4 else ""
MID = "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234"

POOL = r'D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid'
imgs = []
for root, _, files in os.walk(POOL):
    for f in files:
        if f.endswith('.jpg'):
            imgs.append(os.path.join(root, f))
imgs.sort()
imgs = [p for p in imgs if os.path.getsize(p) > 30000][:10] or imgs[:10]
payloads = [base64.b64encode(open(p, 'rb').read()).decode() for p in imgs]
print('concurrency=%d rounds=%d imgs=%d ports=%s %s' % (WORKERS, ROUNDS, len(imgs), PORTS, LABEL))

def call(port, b64, rid):
    req = urllib.request.Request('http://127.0.0.1:%d/api/predict' % port,
        data=json.dumps({'request_id': rid, 'model_id': MID, 'image_data': b64,
                         'source_type': 'network_b64', 'threshold': 0.3}).encode(),
        headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return (time.time() - t0) * 1000, len(r.get('predictions', []))

for p in payloads[:2]:
    call(PORTS[0], p, 'warm')

lat = []
lock = threading.Lock()

def worker(wid):
    port = PORTS[wid % len(PORTS)]
    local = []
    for rnd in range(ROUNDS):
        for i, b64 in enumerate(payloads):
            c, _ = call(port, b64, 'w%d-r%d-i%d' % (wid, rnd, i))
            local.append(c)
    with lock:
        lat.extend(local)

t0 = time.time()
ths = [threading.Thread(target=worker, args=(w,)) for w in range(WORKERS)]
for t in ths:
    t.start()
for t in ths:
    t.join()
wall = time.time() - t0

lat.sort()
n = len(lat)
print('=== ports=%s workers=%d n=%d wall=%.1fs ===' % (PORTS, WORKERS, n, wall))
print('throughput=%.2f img/s  latency p50=%.1f p90=%.1f mean=%.1f max=%.1f ms' % (
    n / wall, lat[n // 2], lat[int(n * 0.9)], sum(lat) / n, lat[-1]))
