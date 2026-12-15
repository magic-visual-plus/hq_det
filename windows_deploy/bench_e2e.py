# -*- coding: utf-8 -*-
"""E2E bench against a /api/predict service. Usage: bench_e2e.py <port> [rounds]"""
import base64, json, os, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18900
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MID = "18fa2b05-1fb2-41b9-8cf9-b3f1fb88b234"

POOL = r'D:\magic_fox_ai_10_31\resources\backend\tmp\trainmodel\valid'
imgs = []
for root, _, files in os.walk(POOL):
    for f in files:
        if f.endswith('.jpg'):
            imgs.append(os.path.join(root, f))
imgs.sort()
imgs = [p for p in imgs if os.path.getsize(p) > 30000][:10] or imgs[:10]
print('bench imgs:', len(imgs), 'port:', PORT)

def call(b64, rid):
    req = urllib.request.Request('http://127.0.0.1:%d/api/predict' % PORT,
        data=json.dumps({'request_id': rid, 'model_id': MID, 'image_data': b64,
                         'source_type': 'network_b64', 'threshold': 0.3}).encode(),
        headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=120))
    return (time.time() - t0) * 1000, len(r.get('predictions', []))

for p in imgs[:3]:
    call(base64.b64encode(open(p, 'rb').read()).decode(), 'warm')

per, dets = {}, {}
for rnd in range(ROUNDS):
    for p in imgs:
        c, n = call(base64.b64encode(open(p, 'rb').read()).decode(), 'bench-%d' % rnd)
        per.setdefault(p, []).append(c)
        dets[p] = n

costs = sorted(c for v in per.values() for c in v)
n = len(costs)
print()
print('=== e2e port %d (%d imgs x %d rounds, n=%d) ===' % (PORT, len(imgs), ROUNDS, n))
print('p50=%.1f p90=%.1f mean=%.1f max=%.1f ms' % (
    costs[n // 2], costs[int(n * 0.9)], sum(costs) / n, costs[-1]))
