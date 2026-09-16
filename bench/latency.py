"""Warm latency per adapter on one endpoint.

This runs against an endpoint that already has a worker up, so it answers one
question only: does switching between adapters on a shared base add a visible
request-time penalty? It measures the complete request, which is enough to catch
a large switching cost.

Run the health check first, otherwise a cold start lands in the middle of the
sample and the median stops meaning anything.

    export RUNPOD_API_KEY=...
    python bench/latency.py --endpoint <ENDPOINT_ID> --repeats 5
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from typing import Dict, List

BASE_URL = "https://api.runpod.ai/v2/{endpoint}/openai/v1"

PROMPTS: Dict[str, str] = {
    "extract": "Extract the fields as JSON.\nInvoice from Acme in Lisbon for 4200 USD, "
               "due in 30 days.\n",
    "sql": "Write one SQL query.\nShow the 10 newest firewall orders shipped to Austin.\n",
    "route": "Route this message to one queue.\nI was charged twice for my router "
             "subscription this month.\n",
}


def time_one(client, model: str, prompt: str, max_tokens: int) -> float:
    start = time.perf_counter()
    client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens,
                              temperature=0.0)
    return time.perf_counter() - start


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--adapters", nargs="+", default=["extract", "sql", "route"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        print("error: RUNPOD_API_KEY is not set", file=sys.stderr)
        return 2

    from openai import OpenAI

    client = OpenAI(base_url=BASE_URL.format(endpoint=args.endpoint), api_key=api_key,
                    timeout=args.timeout)

    for _ in range(max(0, args.warmup)):
        time_one(client, args.adapters[0], PROMPTS.get(args.adapters[0], "Hello.\n"), 8)

    print(f"{'adapter':<12} {'median':>9} {'min':>9} {'max':>9}")
    print(f"{'-' * 12} {'-' * 9} {'-' * 9} {'-' * 9}")
    for adapter in args.adapters:
        prompt = PROMPTS.get(adapter, "Hello.\n")
        samples = [time_one(client, adapter, prompt, args.max_tokens)
                   for _ in range(max(1, args.repeats))]
        print(f"{adapter:<12} {statistics.median(samples):>8.2f}s "
              f"{min(samples):>8.2f}s {max(samples):>8.2f}s")
    print()
    print("Compare these against the same measurement on the separate-endpoint "
          "layout. Adapter switching on a shared base should stay inside the base "
          "model's normal variation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
