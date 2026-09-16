"""Generate three small supervised datasets, one per fine-tune.

The three variants are deliberately different in output shape, because that is
what makes it obvious at serving time which adapter answered: the extraction
adapter returns JSON, the SQL adapter returns a query, and the routing adapter
returns a support queue.

The prompt-and-completion format is what TRL expects, so training operates on
the answer rather than requiring a hand-assembled chat transcript.

    python train/generate_data.py --out data --rows 600
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

COMPANIES = ["Northwind", "Acme", "Globex", "Initech", "Umbrella", "Soylent", "Hooli"]
CITIES = ["Berlin", "Lisbon", "Austin", "Toronto", "Osaka", "Nairobi", "Bogota"]
PRODUCTS = ["router", "switch", "firewall", "access point", "gateway", "modem"]
QUEUES = ["billing", "technical", "account", "shipping", "sales"]


def extraction_rows(rng: random.Random, count: int) -> List[Dict[str, str]]:
    """Free text in, strict JSON out."""
    rows = []
    for _ in range(count):
        company = rng.choice(COMPANIES)
        city = rng.choice(CITIES)
        amount = rng.randrange(120, 9800)
        text = (f"Invoice from {company} in {city} for {amount} USD, "
                f"due in {rng.randrange(7, 90)} days.")
        answer = json.dumps({"company": company, "city": city, "amount": amount},
                            separators=(",", ":"))
        rows.append({"prompt": f"Extract the fields as JSON.\n{text}\n", "completion": answer})
    return rows


def sql_rows(rng: random.Random, count: int) -> List[Dict[str, str]]:
    """A question in, one SELECT statement out."""
    rows = []
    for _ in range(count):
        product = rng.choice(PRODUCTS)
        city = rng.choice(CITIES)
        limit = rng.choice([5, 10, 20, 50])
        question = f"Show the {limit} newest {product} orders shipped to {city}."
        answer = (f"SELECT * FROM orders WHERE product = '{product}' "
                  f"AND city = '{city}' ORDER BY created_at DESC LIMIT {limit};")
        rows.append({"prompt": f"Write one SQL query.\n{question}\n", "completion": answer})
    return rows


def routing_rows(rng: random.Random, count: int) -> List[Dict[str, str]]:
    """A customer message in, a single queue name out."""
    templates = {
        "billing": "I was charged twice for my {product} subscription this month.",
        "technical": "My {product} keeps dropping the connection every few minutes.",
        "account": "I cannot sign in to the portal and the reset email never arrives.",
        "shipping": "The {product} I ordered to {city} has not arrived yet.",
        "sales": "Can you quote twenty {product} units for our {city} office?",
    }
    rows = []
    for _ in range(count):
        queue = rng.choice(QUEUES)
        message = templates[queue].format(product=rng.choice(PRODUCTS), city=rng.choice(CITIES))
        rows.append({"prompt": f"Route this message to one queue.\n{message}\n",
                     "completion": queue})
    return rows


BUILDERS = {"extract": extraction_rows, "sql": sql_rows, "route": routing_rows}


def write_jsonl(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data", help="directory for the jsonl files")
    parser.add_argument("--rows", type=int, default=600, help="rows per task")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    out = Path(args.out)
    for name, builder in BUILDERS.items():
        rows = builder(rng, args.rows)
        path = out / f"{name}.jsonl"
        write_jsonl(path, rows)
        print(f"{path}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
