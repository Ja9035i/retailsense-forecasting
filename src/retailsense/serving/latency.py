"""How long the running service takes to answer, one request at a time.

Run:  python -m retailsense.serving.latency --label "Docker"   (writes reports/latency.md)
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

STORES = range(1, 55)
FAMILIES = ["BEVERAGES", "PRODUCE", "BREAD/BAKERY", "CLEANING", "BOOKS", "GROCERY I", "DAIRY", "SEAFOOD"]


def requests(url: str, count: int):
    """The same mix every time: different stores and families."""
    for i in range(count):
        store, family = STORES[i % len(STORES)], FAMILIES[i % len(FAMILIES)]
        query = urllib.parse.urlencode({"store": store, "family": family})
        yield "/forecast (16 days)", urllib.request.Request(f"{url}/forecast?{query}")
        body = json.dumps({"store": store, "family": family, "stock_on_hand": 10}).encode()
        headers = {"Content-Type": "application/json"}
        yield "/replenish", urllib.request.Request(f"{url}/replenish", data=body, headers=headers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--label", default="local", help="where the service is running")
    parser.add_argument("--out", type=Path, default=Path("reports/latency.md"))
    args = parser.parse_args()

    times: dict[str, list[float]] = {}
    for name, request in requests(args.url, args.count):
        began = time.perf_counter()
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
        times.setdefault(name, []).append(1000 * (time.perf_counter() - began))

    rows = "\n".join(
        f"| {name} | {len(v)} | {np.percentile(v, 50):.0f} | {np.percentile(v, 95):.0f} | {max(v):.0f} |"
        for name, v in times.items()
    )
    text = (
        "# Service response time\n\n"
        f"Built by `python -m retailsense.serving.latency`. Service running: {args.label}. One request "
        "at a time from the same computer, so this says nothing about many users at once.\n\n"
        "| request | count | p50 ms | p95 ms | slowest ms |\n|---|---|---|---|---|\n"
        f"{rows}\n"
    )
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
