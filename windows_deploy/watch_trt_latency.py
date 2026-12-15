# -*- coding: utf-8 -*-
"""Live latency monitor for the TRT service log (parses REQLOG lines).
Usage: python watch_trt_latency.py <logfile> [window_sec]

Prints rolling stats every window_sec (default 10): count, img/s, p50/p90/mean of
cost_ms, plus queue/engine/head breakdown. Ctrl+C to stop.
"""
import json, os, re, sys, time
from collections import deque

LOG = sys.argv[1] if len(sys.argv) > 1 else r"C:\workspace\hq_det\windows_deploy\trt_service_18900.log"
WINDOW = int(sys.argv[2]) if len(sys.argv) > 2 else 10
WINDOW = max(WINDOW, 2)

PAT = re.compile(r"^REQLOG (\{.*\})")
buf = deque(maxlen=2000)
offset = 0
last_print = time.time()
window_new = 0
window_t0 = time.time()

def pct(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(int(len(sorted_vals) * p), len(sorted_vals) - 1)]

print(f"watching {LOG} (stats every {WINDOW}s, last {buf.maxlen} REQLOG lines)", flush=True)
while True:
    try:
        size = os.path.getsize(LOG)
        if size < offset:  # log rotated/truncated
            offset = 0
        if size > offset:
            with open(LOG, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                data = f.read()
                offset = f.tell()
            for line in data.splitlines():
                m = PAT.match(line.strip())
                if m:
                    try:
                        buf.append(json.loads(m.group(1)))
                        window_new += 1
                    except json.JSONDecodeError:
                        pass
    except FileNotFoundError:
        pass

    now = time.time()
    if now - last_print >= WINDOW:
        last_print = now
        if buf:
            costs = sorted(v["cost_ms"] for v in buf)
            eng = sorted(v["engine_ms"] for v in buf if v.get("engine_ms") is not None)
            head = sorted(v["head_ms"] for v in buf if v.get("head_ms") is not None)
            queue = sorted(v["queue_ms"] for v in buf if v.get("queue_ms") is not None)
            span = max(now - window_t0, 0.001)
            rate = window_new / span
            n = len(costs)
            print(f"[{time.strftime('%H:%M:%S')}] reqs={n} (last window {window_new}, {rate:.1f}/s) "
                  f"cost p50={pct(costs, .5):.0f} p90={pct(costs, .9):.0f} mean={sum(costs)/n:.0f}ms | "
                  f"engine p50={pct(eng, .5):.0f} head p50={pct(head, .5):.0f} queue p50={pct(queue, .5):.0f}ms",
                  flush=True)
        else:
            print(f"[{time.strftime('%H:%M:%S')}] no REQLOG lines yet", flush=True)
        window_new = 0
        window_t0 = now
    time.sleep(1)
