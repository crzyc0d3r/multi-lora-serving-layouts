"""Separate the time spent waiting for a worker from the time spent generating.

The asynchronous API reports both clocks per job. ``delayTime`` covers
everything before a worker picks the job up, including worker startup and any
wait for GPU capacity; ``executionTime`` is the model actually running. Reporting
a single end-to-end number hides which of the two you need to fix.

Start each trial only after the endpoint has returned to zero workers, including
throttled ones, and discard any trial where a worker was throttled: that request
was waiting for capacity, so ``delayTime`` no longer represents startup alone.

    export RUNPOD_API_KEY=...
    python bench/cold_start.py --endpoint <ENDPOINT_ID> --trials 3
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from typing import Dict, List, Optional

RUN_URL = "https://api.runpod.ai/v2/{endpoint}/run"
STATUS_URL = "https://api.runpod.ai/v2/{endpoint}/status/{job}"

PROMPT = "Route this message to one queue.\nMy gateway keeps dropping the connection.\n"


def submit(endpoint: str, api_key: str, adapter: str, max_tokens: int) -> str:
    import requests

    payload = {"input": {"prompt": PROMPT, "model": adapter, "max_tokens": max_tokens,
                         "temperature": 0.0}}
    response = requests.post(RUN_URL.format(endpoint=endpoint), json=payload,
                             headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
    response.raise_for_status()
    return response.json()["id"]


def wait_for(endpoint: str, api_key: str, job: str, poll_seconds: float,
             timeout_seconds: float) -> Optional[Dict]:
    import requests

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = requests.get(STATUS_URL.format(endpoint=endpoint, job=job),
                                headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
        response.raise_for_status()
        body = response.json()
        if body.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            return body
        time.sleep(poll_seconds)
    return None


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--adapter", default="route")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--settle", type=float, default=0.0,
                        help="seconds to wait before each trial so the pool scales to zero")
    args = parser.parse_args(argv)

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        print("error: RUNPOD_API_KEY is not set", file=sys.stderr)
        return 2

    delays: List[float] = []
    executions: List[float] = []
    for trial in range(1, max(1, args.trials) + 1):
        if args.settle > 0 and trial > 1:
            print(f"waiting {args.settle:.0f}s for the endpoint to scale to zero")
            time.sleep(args.settle)
        print(f"trial {trial}: confirm zero workers in every state, including throttled")
        job = submit(args.endpoint, api_key, args.adapter, args.max_tokens)
        body = wait_for(args.endpoint, api_key, job, args.poll, args.timeout)
        if body is None:
            print(f"  trial {trial} timed out after {args.timeout:.0f}s, discarding")
            continue
        if body.get("status") != "COMPLETED":
            print(f"  trial {trial} finished as {body.get('status')}, discarding")
            continue
        delay = body.get("delayTime", 0) / 1000.0
        execution = body.get("executionTime", 0) / 1000.0
        delays.append(delay)
        executions.append(execution)
        ratio = (delay / execution) if execution > 0 else float("inf")
        print(f"  delay {delay:7.1f}s   execution {execution:5.2f}s   "
              f"delay is {ratio:.0f}x execution")

    if not delays:
        print("no clean trials were recorded")
        return 1

    print()
    print(f"median cold start {statistics.median(delays):.1f}s over {len(delays)} trials")
    print(f"median execution  {statistics.median(executions):.2f}s")
    total = sum(delays) + sum(executions)
    if total > 0:
        print(f"{sum(delays) / total * 100:.1f}% of measured time came before inference")
    print()
    print("Treat this as an unoptimised baseline rather than a property of the "
          "platform. With nothing cached, each cold start pulls the worker image "
          "and downloads the base model and every adapter before the engine warms "
          "up. Baking the model into the image or caching it on a network volume "
          "removes most of this.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
