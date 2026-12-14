"""Stable, secret-free API artifacts. Store HTTP bodies only, never request headers."""

import gzip
import json
import sys
from collections import Counter

from .common import LOCAL, OUT, encoded, save_rows, write, write_once
from .router import connect
from .seal import sha


def ledger(phase):
    assert phase in ("language", "evaluation")
    root = OUT / "audit" / phase
    total = Counter()
    reasons = Counter()
    cost = Counter()
    sizes = []
    reserved = Counter()
    group_filter = "NOT IN" if phase == "language" else "IN"
    with connect() as db:
        cursor = db.execute(
            f"SELECT id,arm,body,status,reserved,cost,raw,started,ended FROM calls WHERE arm {group_filter} ('large_a','large_b') ORDER BY started,id"
        )
        data = []
        size = 0
        for cid, arm, body, status, maximum, amount, raw, start, end in cursor:
            total[arm] += 1
            reasons[arm + "/" + str(status)] += 1
            if status in (0, 599):
                reserved[arm] += amount
            else:
                cost[arm] += amount
            request = json.loads(body)
            response = json.loads(raw) if raw else None
            if response:
                response.pop("user_id", None)
                if "error" in response:
                    response["error"].pop("metadata", None)
            assert not request["provider"]["allow_fallbacks"]
            entry = encoded(
                {
                    "id": cid,
                    "request": request,
                    "response": response,
                    "arm": arm,
                    "status": status,
                    "cost_or_reserve": amount,
                    "maximum": maximum,
                    "started": start,
                    "ended": end,
                }
            )
            data.append(entry)
            size += len(entry)
            if size > 7_000_000:
                write_once(root / f"requests-{len(sizes):03d}.jsonl.gz", gzip.compress(b"".join(data), mtime=0))
                sizes.append(len(data))
                data = []
                size = 0
        if data:
            write_once(root / f"requests-{len(sizes):03d}.jsonl.gz", gzip.compress(b"".join(data), mtime=0))
            sizes.append(len(data))
    details = {
        "calls": dict(total),
        "status": dict(reasons),
        "billed_usd": dict(cost),
        "uncertain_max_usd": dict(reserved),
        "upper_usd": sum(cost.values()) + sum(reserved.values()),
        "shards": sizes,
    }
    if phase == "language":
        events = []
        reject = Counter()
        counts = Counter()
        for folder in ("review", "structured-review", "polarity-audit"):
            for p in sorted((LOCAL / folder).glob("*/*.json")):
                review = json.loads(p.read_bytes())
                events.append({"key": p.relative_to(LOCAL).as_posix(), "data": review})
                if folder == "structured-review" and p.parent.name != "test-human":
                    for event in review["log"]:
                        counts[event["source"]] += event["n"]
                        reject.update(event["reject"].values())
        save_rows(root / "decisions.jsonl.gz", events)
        details.update(role_attempts=dict(counts), rejection_reasons=dict(reject))
    write(root / "summary.json", details)
    print(phase, details)  # noqa: T201


def manifest():
    target = OUT / "MANIFEST.sha256"
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != target)
    target.write_bytes("".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files).encode())
    print(sha(target), len(files))  # noqa: T201


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        if phase == "manifest":
            manifest()
        else:
            ledger(phase)
