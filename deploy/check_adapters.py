"""Confirm an endpoint actually registered its adapters.

Do this before measuring anything. If the model list comes back with only the
base model, the endpoint did not load the adapters and every later measurement
would be testing the wrong thing.

The first call also starts a worker if none is running, so expect it to take a
while.

    export RUNPOD_API_KEY=...
    python deploy/check_adapters.py --endpoint <ENDPOINT_ID>
    python deploy/check_adapters.py --endpoint <ENDPOINT_ID> --expect extract sql route
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

BASE_URL = "https://api.runpod.ai/v2/{endpoint}/openai/v1"


def list_models(endpoint: str, api_key: str, timeout: float) -> List[str]:
    from openai import OpenAI

    client = OpenAI(base_url=BASE_URL.format(endpoint=endpoint), api_key=api_key,
                    timeout=timeout)
    return [model.id for model in client.models.list().data]


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--expect", nargs="*", default=["extract", "sql", "route"])
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        print("error: RUNPOD_API_KEY is not set", file=sys.stderr)
        return 2

    served = list_models(args.endpoint, api_key, args.timeout)
    print("models reported by the endpoint:")
    for name in served:
        print(f"  {name}")

    missing = [name for name in args.expect if not any(name in served_id for served_id in served)]
    if missing:
        print()
        print(f"missing adapters: {', '.join(missing)}")
        print("The endpoint is serving the base model only. Fix the adapter "
              "configuration before running any benchmark against it.")
        return 1
    print()
    print("every expected adapter is registered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
