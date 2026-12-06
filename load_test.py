import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

WARMUP_REQUESTS = 10
COMMENT_ROWS = 500


def payloads(test_file: str) -> list[bytes]:
    texts = pd.read_parquet(test_file, columns=["text"])["text"].head(COMMENT_ROWS)
    return [json.dumps([{"text": text}]).encode() for text in texts]


def timed_post(url: str, body: bytes) -> tuple[float, bool]:
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            response.read()
            ok = response.status == 200
    except urllib.error.URLError, ConnectionError, TimeoutError:
        ok = False
    return (time.perf_counter() - start) * 1000, ok


def percentile(sorted_values: list[float], p: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, round(p / 100 * len(sorted_values)) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=1, help="clients sending at the same time")
    parser.add_argument("--duration", type=float, help="send for this many seconds instead of --requests requests")
    parser.add_argument("--test-file", default="data/processed/test.parquet")
    args = parser.parse_args()

    bodies = payloads(args.test_file)
    predict_url = f"{args.url}/predict"
    for body in bodies[:WARMUP_REQUESTS]:
        timed_post(predict_url, body)

    latencies, errors, lock = [], [], threading.Lock()
    deadline = time.perf_counter() + args.duration if args.duration else None

    # Client k sends requests k, k + concurrency, ... until the count or the time is used up
    def client(k: int) -> None:
        i = k
        while time.perf_counter() < deadline if deadline else i < args.requests:
            latency_ms, ok = timed_post(predict_url, bodies[i % len(bodies)])
            with lock:
                (latencies if ok else errors).append(latency_ms)
            i += args.concurrency

    started = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(client, range(args.concurrency)))
    elapsed = time.perf_counter() - started

    latencies.sort()
    sent = len(latencies) + len(errors)
    print(
        json.dumps(
            {
                "url": args.url,
                "requests": sent,
                "errors": len(errors),
                "concurrency": args.concurrency,
                "p50_ms": round(statistics.median(latencies), 1),
                "p95_ms": round(percentile(latencies, 95), 1),
                "p99_ms": round(percentile(latencies, 99), 1),
                "max_ms": round(latencies[-1], 1),
                "throughput_rps": round(sent / elapsed, 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
