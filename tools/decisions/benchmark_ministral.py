# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure single-card Ministral Decisions serving at exact rendered input lengths."""

import argparse
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Thread
from urllib.request import urlopen
from uuid import uuid4

import regex as re
from transformers import AutoTokenizer

from tools.decisions.benchmark_qwen import percentile
from tools.decisions.smoke_qwen import request_json
from tools.decisions.verify_ministral import payload, render_cases

CACHE_QUERIES = "vllm:prefix_cache_queries"
CACHE_HITS = "vllm:prefix_cache_hits"


def cache_metrics(url):
    metrics = {}
    with urlopen(f"{url}/metrics", timeout=10) as response:
        for line in response.read().decode().splitlines():
            for name in (CACHE_QUERIES, CACHE_HITS):
                if line.startswith((f"{name}_total{{", f"{name}_total ")):
                    metrics[name] = metrics.get(name, 0) + float(line.split()[-1])
    return metrics


def fit_prompt(tokenizer, length):
    request = payload()
    request["questions"] = {"team": request["questions"]["team"]}
    state = request["state"]["report"]
    low, high = 0, length
    while low <= high:
        count = (low + high) // 2
        request["state"] = state + " context" * count
        ((_, _, _, ids, _, _),) = render_cases(tokenizer, request)
        if len(ids) == length:
            return request
        if len(ids) < length:
            low = count + 1
        else:
            high = count - 1
    raise ValueError(f"could not build a {length}-token prompt")


def sample_hbm(npu_id, stopped, readings):
    card_header = re.compile(rf"^\|\s*{npu_id}\s+910")
    memory = re.compile(r"(\d+)\s*/\s*(\d+)\s*\|\s*$")
    while not stopped.is_set():
        result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=8, check=True)
        lines = result.stdout.splitlines()
        for index, line in enumerate(lines[:-1]):
            if card_header.match(line) and (match := memory.search(lines[index + 1])):
                readings.append(int(match[1]))
                break
        stopped.wait(0.5)


def burst(url, inputs, token_count):
    barrier = Barrier(len(inputs) + 1)

    def send(request):
        barrier.wait()
        start = time.perf_counter()
        try:
            status, body = request_json(url, "/v1/systemone", request, 180)
            correct = status == 200 and body["usage"]["input_tokens"] == token_count
            error = None if correct else f"HTTP {status}; response={body}"
        except (OSError, ValueError, KeyError) as exc:
            error = str(exc)
        return {"ms": (time.perf_counter() - start) * 1000, "error": error}

    with ThreadPoolExecutor(max_workers=len(inputs)) as executor:
        futures = [executor.submit(send, item) for item in inputs]
        start = time.perf_counter()
        barrier.wait()
        samples = [future.result() for future in futures]
        return samples, time.perf_counter() - start


def measure(args, request, length, concurrency, cache):
    timings, errors, readings = [], [], []
    elapsed = 0.0
    queries = hits = 0.0
    has_metrics = True
    stopped = Event()
    monitor = Thread(target=sample_hbm, args=(args.npu_id, stopped, readings))
    monitor.start()
    try:
        for _ in range(args.repeats):
            inputs = [request | {"cache_salt": uuid4().hex} for _ in range(concurrency)]
            if cache == "hot":
                primed, _ = burst(args.base_url, inputs, length)
                if any(result["error"] for result in primed):
                    raise RuntimeError(f"prefix-cache priming failed: {primed}")
            before = cache_metrics(args.base_url)
            samples, duration = burst(args.base_url, inputs, length)
            after = cache_metrics(args.base_url)
            if {CACHE_QUERIES, CACHE_HITS} <= before.keys() & after.keys():
                queries += after[CACHE_QUERIES] - before[CACHE_QUERIES]
                hits += after[CACHE_HITS] - before[CACHE_HITS]
            else:
                has_metrics = False
            elapsed += duration
            for result in samples:
                if result["error"]:
                    errors.append(result["error"])
                else:
                    timings.append(result["ms"])
    finally:
        stopped.set()
        monitor.join()

    return {
        "cache": cache,
        "prompt_tokens": length,
        "concurrency": concurrency,
        "questions_per_request": 1,
        "total_requests": concurrency * args.repeats,
        "errors": errors,
        "error_rate": len(errors) / (concurrency * args.repeats),
        "mean_ms": statistics.mean(timings) if timings else None,
        "p95_ms": percentile(timings, 0.95),
        "max_ms": max(timings, default=None),
        "requests_per_second": len(timings) / elapsed,
        "input_tokens_per_second": len(timings) * length / elapsed,
        "peak_card_hbm_mib": max(readings, default=None),
        "prefix_cache_queries": queries if has_metrics else None,
        "prefix_cache_hits": hits if has_metrics else None,
        "prefix_cache_hit_rate": hits / queries if has_metrics and queries > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--npu-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 10240])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 16, 20])
    args = parser.parse_args()
    if min(args.repeats, *args.lengths, *args.concurrency) < 1:
        parser.error("lengths, concurrency and repeats must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, fix_mistral_regex=True)
    results = []
    for length in args.lengths:
        request = fit_prompt(tokenizer, length)
        for concurrency in args.concurrency:
            for cache in ("cold", "hot"):
                results.append(measure(args, request, length, concurrency, cache))
                args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return any(result["errors"] for result in results)


if __name__ == "__main__":
    raise SystemExit(main())
