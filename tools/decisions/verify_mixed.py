# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare standalone and mixed traffic on a vLLM 0.30 Ascend server.

To prove speculative co-batching, add the following to a dedicated MRV2
server's launch, with the checkout on PYTHONPATH and its output redirected:
    --worker-cls tools.decisions.mixed_worker.MixedWorker
Then run:
    python tools/decisions/verify_mixed.py --server-log /tmp/server.log --tp 2
Without the worker log, HTTP checks still run but the exit status is 2.
"""

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from urllib.request import Request, urlopen

if __package__:
    from .smoke_qwen import check_answer, compare, request_json
else:
    from smoke_qwen import check_answer, compare, request_json

CHOICES = 128
LOG_MARKER = "JEV_SAMPLE "


def generate(args, request_id, ready=None):
    """Wait for real decode output before allowing the decision burst."""
    data = {
        "model": args.model,
        "request_id": request_id,
        "prompt": "Count from 1 to 1000: 1, 2, 3, 4, 5, 6, 7, 8, 9,",
        "max_tokens": args.tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
    }
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    request = Request(args.base_url + "/v1/completions", json.dumps(data).encode(), headers)
    token_ids = []
    start = time.monotonic()
    finish = None
    with urlopen(request, timeout=args.timeout) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            choice = json.loads(payload)["choices"][0]
            token_ids.extend(choice["token_ids"])
            finish = choice.get("finish_reason")
            if ready and len(token_ids) >= 2:
                ready.set()
        else:
            raise RuntimeError("Generation stream ended without [DONE]")
    if finish != "length" or len(token_ids) != args.tokens:
        raise RuntimeError(f"Unexpected generation length {len(token_ids)}, finish_reason={finish}")
    return {"ids": token_ids, "elapsed_s": time.monotonic() - start}


def decision(args, request_id):
    options = dict.fromkeys(str(i) for i in range(CHOICES))
    payload = {
        "model": args.model,
        "request_id": request_id,
        "state": "The selected number is 7.",
        "chat_template_kwargs": {"enable_thinking": False},
        "questions": {"q": {"type": "choice", "instructions": "Which number was selected?", "criteria": options}},
    }
    status, body = request_json(args.base_url, "/v1/systemone", payload, args.timeout, args.api_key)
    if status != 200:
        raise RuntimeError(f"SystemOne HTTP {status}: {body}")
    check_answer(body, payload["questions"])
    if body["answers"]["q"]["probabilities"].keys() != options.keys():
        raise ValueError("Missing or unexpected Choice128 labels")
    return {"answers": body["answers"], "diagnostics": body["diagnostics"]}


def matches(event, decision_ids, generation_ids, args):
    """Require the same local rejection call to handle both categories."""
    if event["tp"] != args.tp or event["columns"] != 1 + CHOICES:
        return False
    if args.require_sharded and not event["sharded"]:
        return False
    if args.require_graph and event["graph"] not in ("FULL", "PIECEWISE"):
        return False
    rows = event["verification"]
    return any(rows[key]["labels"] == CHOICES for key in decision_ids & rows.keys()) and any(
        rows[key]["drafts"] > 0 for key in generation_ids & rows.keys()
    )


def read_events(path, run_id):
    if path:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if LOG_MARKER in line and run_id in line:
                    event, _ = json.JSONDecoder().raw_decode(line.partition(LOG_MARKER)[2])
                    yield event


def run(args, report):
    if args.model is None:
        status, body = request_json(args.base_url, "/v1/models", None, args.timeout, args.api_key)
        if status != 200:
            raise RuntimeError(f"Models HTTP {status}")
        args.model = body["data"][0]["id"]
    run_id = report["run_id"]
    generation_ids = {f"{run_id}-g{i}" for i in range(args.tp)}
    report.update(model=args.model, tp=args.tp, require_graph=args.require_graph, require_sharded=args.require_sharded)
    report["standalone_decision"] = decision(args, f"{run_id}-baseline")
    report["before"] = generate(args, f"{run_id}-before")
    report["decisions"] = {}
    with ThreadPoolExecutor(max_workers=args.tp) as pool:
        ready = Event()
        jobs = {key: pool.submit(generate, args, key, ready) for key in generation_ids}
        while not ready.wait(0.1):
            if all(job.done() for job in jobs.values()):
                for job in jobs.values():
                    job.result()
                raise RuntimeError("No streaming decode output")
        for i in range(args.attempts):
            key = f"{run_id}-d{i}"
            report["decisions"][key] = decision(args, key)
            if all(job.done() for job in jobs.values()):
                break
        report["mixed_generation"] = {key: job.result() for key, job in jobs.items()}
    report["after"] = generate(args, f"{run_id}-after")
    events = report["events"] = list(read_events(args.server_log, run_id))
    report["confirmed"] = any(matches(e, set(report["decisions"]), generation_ids, args) for e in events)
    for key, actual in report["decisions"].items():
        compare(actual, report["standalone_decision"], args.atol, key)
    for actual in [*report["mixed_generation"].values(), report["after"]]:
        if actual["ids"] != report["before"]["ids"]:
            raise AssertionError("Greedy token IDs changed; compare before, mixed_generation and after in the report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--model")
    parser.add_argument("--api-key")
    parser.add_argument(
        "--tp", type=int, default=1, help="Expected TP size and number of concurrent generation streams"
    )
    parser.add_argument("--server-log", type=Path, help="Log of a dedicated MixedWorker server")
    parser.add_argument("--require-graph", action="store_true", help="Require graph execution on the mixed step itself")
    parser.add_argument("--require-sharded", action="store_true", help="Require batch-sharded sampling on that step")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path("decisions-mixed.json"))
    args = parser.parse_args()
    if args.tp < 1 or args.tokens < 3 or args.attempts < 1 or args.atol < 0 or args.timeout <= 0:
        parser.error("Expected positive TP, attempts, timeout, tokens >= 3 and non-negative atol")
    if not __debug__:
        parser.error("Run without -O to enable the response assertions")
    args.base_url = args.base_url.rstrip("/")
    report = {"status": "failed", "run_id": f"jev-{uuid.uuid4().hex}", "atol": args.atol}
    try:
        run(args, report)
        report["status"] = "passed" if report["confirmed"] else "http_ok_batch_unconfirmed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{report['status']}: {args.output.resolve()}")
    return 0 if report["confirmed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
