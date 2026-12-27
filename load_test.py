"""Usage: python load_test.py http://localhost:8000/score"""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
body = json.dumps({"amount": 2500, "timestamp": "2026-01-01T14:00:00", "type": "online",
    "merchant_category": "grocery", "country": "IN", "device_risk": .2, "ip_risk": .2}).encode()
def call(_):
    start = time.perf_counter()
    urllib.request.urlopen(urllib.request.Request(sys.argv[1], body, {"Content-Type": "application/json"}), timeout=10).read()
    return (time.perf_counter() - start) * 1000
with ThreadPoolExecutor(20) as pool: ms = sorted(pool.map(call, range(1000)))
print(f"p50 {ms[500]:.1f} ms, p95 {ms[950]:.1f} ms")
