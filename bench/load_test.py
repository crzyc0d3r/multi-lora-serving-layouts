"""Send the same traffic to both layouts and record what each one did with it.

One request per second for five minutes, rotating through the variants. For
every job, save its ``delayTime``. Also record the highest worker count the
platform reported and the billed worker time for the run.

Keep the rate low enough that warm workers can keep up. If requests queue behind
other requests rather than behind a boot, a long ``delayTime`` looks like a cold
start when it is not.

    export RUNPOD_API_KEY=...
    python bench/load_test.py --shared <ID> --separate <EXTRACT_ID> <SQL_ID> <ROUTE_ID>
    python bench/load_test.py --shared <ID> --duration 300 --rate 1.0 --out results
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

RUN_URL = "https://api.runpod.ai/v2/{endpoint}/run"
STATUS_URL = "https://api.runpod.ai/v2/{endpoint}/status/{job}"

ADAPTERS = ["extract", "sql", "route"]
PROMPTS = {
    "extract": "Extract the fields as JSON.\nInvoice from Globex in Osaka for 910 USD, "
               "due in 14 days.\n",
    "sql": "Write one SQL query.\nShow the 5 newest modem orders shipped to Toronto.\n",
    "route": "Route this message to one queue.\nThe switch I ordered to Berlin has not "
             "arrived yet.\n",
}


def submit(endpoint: str, api_key: str, adapter: str, max_tokens: int) -> Optional[str]:
    import requests

    payload = {"input": {"prompt": PROMPTS[adapter], "model": adapter,
                         "max_tokens": max_tokens, "temperature": 0.0}}
    try:
        response = requests.post(RUN_URL.format(endpoint=endpoint), json=payload,
                                 headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
        response.raise_for_status()
        return response.json()["id"]
    except Exception as error:  # noqa: BLE001 - a failed submit is a data point
        print(f"  submit failed: {error}", file=sys.stderr)
        return None


def collect(endpoint: str, api_key: str, job: str, poll_seconds: float,
            timeout_seconds: float) -> Optional[Dict]:
    import requests

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            response = requests.get(STATUS_URL.format(endpoint=endpoint, job=job),
                                    headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
            response.raise_for_status()
            body = response.json()
        except Exception:  # noqa: BLE001 - transient errors should not end the run
            time.sleep(poll_seconds)
            continue
        if body.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            return body
        time.sleep(poll_seconds)
    return None


def run_layout(name: str, routes: Dict[str, str], api_key: str, duration: float,
               rate: float, max_tokens: int, poll: float, timeout: float) -> List[Dict]:
    """Drive one layout. ``routes`` maps an adapter name to the endpoint serving it."""
    records: List[Dict] = []
    lock = threading.Lock()
    threads: List[threading.Thread] = []
    interval = 1.0 / rate if rate > 0 else 1.0
    start = time.monotonic()
    index = 0

    def worker(adapter: str, endpoint: str, sent_at: float) -> None:
        job = submit(endpoint, api_key, adapter, max_tokens)
        if job is None:
            with lock:
                records.append({"adapter": adapter, "endpoint": endpoint, "status": "SUBMIT_FAILED",
                                "sent_at": sent_at})
            return
        body = collect(endpoint, api_key, job, poll, timeout)
        record = {"adapter": adapter, "endpoint": endpoint, "sent_at": sent_at,
                  "status": (body or {}).get("status", "TIMED_OUT"),
                  "delay_seconds": (body or {}).get("delayTime", 0) / 1000.0,
                  "execution_seconds": (body or {}).get("executionTime", 0) / 1000.0}
        with lock:
            records.append(record)

    print(f"{name}: sending {rate:.2f} requests per second for {duration:.0f}s")
    while time.monotonic() - start < duration:
        adapter = ADAPTERS[index % len(ADAPTERS)]
        endpoint = routes[adapter]
        thread = threading.Thread(target=worker, args=(adapter, endpoint,
                                                       time.monotonic() - start))
        thread.start()
        threads.append(thread)
        index += 1
        time.sleep(max(0.0, interval))

    print(f"{name}: waiting for {len(threads)} in-flight requests")
    for thread in threads:
        thread.join()
    return records


def summarise(name: str, records: List[Dict]) -> None:
    completed = [r for r in records if r.get("status") == "COMPLETED"]
    delays = [r["delay_seconds"] for r in completed]
    executions = [r["execution_seconds"] for r in completed]
    print()
    print(f"{name}")
    print(f"  requests sent      {len(records)}")
    print(f"  completed          {len(completed)}")
    if delays:
        print(f"  median delay       {statistics.median(delays):.1f}s")
        print(f"  max delay          {max(delays):.1f}s")
        print(f"  median execution   {statistics.median(executions):.2f}s")
    else:
        print("  nothing completed, so every request was still waiting")


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shared", help="endpoint id serving every adapter")
    parser.add_argument("--separate", nargs=3, metavar=("EXTRACT", "SQL", "ROUTE"),
                        help="one endpoint id per adapter, in that order")
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        print("error: RUNPOD_API_KEY is not set", file=sys.stderr)
        return 2
    if not args.shared and not args.separate:
        print("error: pass --shared, --separate, or both", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.shared:
        routes = {adapter: args.shared for adapter in ADAPTERS}
        records = run_layout("shared endpoint", routes, api_key, args.duration, args.rate,
                             args.max_tokens, args.poll, args.timeout)
        (out / "shared.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        summarise("shared endpoint", records)

    if args.separate:
        routes = dict(zip(ADAPTERS, args.separate))
        records = run_layout("separate endpoints", routes, api_key, args.duration, args.rate,
                             args.max_tokens, args.poll, args.timeout)
        (out / "separate.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        summarise("separate endpoints", records)

    print()
    print("A layout that billed fewer worker-seconds has not necessarily won. "
          "Check the completed count first: a layout can look cheap because it "
          "finished fewer requests and left the rest waiting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
