"""Generate and validate held-out paraphrases only. The caller supplies an ephemeral key."""

import concurrent.futures
import contextlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

from .common import CLUSTERS, LOCAL, OUT, P, key, lines, readrows, write
from .world import datapath, verified

ROUTE = P["language"]["hosted"]
SYSTEM = "Rewrite each synthetic HELD-OUT sensor report as one natural English field note. Return one JSON array of strings, same input order. Retain the single exact compass word, S0/S1/S2, link, path, calibration status, and all three signed numbers with their correct meaning. Distinguish acquisition, arrival and delay; use a clear term immediately before each clock value. Use field-note prose, vary the sentence structure. Do not copy JSON, add numeric identifiers, negate, interpret correctness, add directions or speculate. /no_think"


def corpus():
    items = {}
    priority = set()
    for c, split in [(c, s) for c in CLUSTERS for s in ("test", "delivery")] + [
        (c, "native") for c in ("gazebo", "isaac")
    ]:
        for r in readrows(datapath(c, split)):
            for p, k in zip(r["packets"], r["style"], strict=True):
                ident = key("heldout-fact", p)
                items[ident] = p
                if k == "hosted":
                    priority.add(ident)
    return items, sorted(items, key=lambda i: (i not in priority, key("hosted-order", i)))


def run():
    token = os.environ["OPENROUTER_API_KEY"]
    items, order = corpus()
    folder = LOCAL / "hosted"
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    log = []
    for f in sorted(folder.glob("*.json")):
        row = json.loads(f.read_bytes())
        log.append(row)
        for i, s in row.get("accepted", {}).items():
            records.setdefault(i, s)
    stop = threading.Event()
    auth = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}

    def call(batch, attempt):
        body = {
            "model": ROUTE["slug"],
            "provider": {
                "order": [ROUTE["provider"]],
                "only": [ROUTE["provider"]],
                "allow_fallbacks": False,
                "quantizations": [ROUTE["quantization"]],
            },
            "temperature": 0,
            "reasoning": {"enabled": False},
            "max_tokens": 1750,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps([items[i] for i in batch], separators=(",", ":"))},
            ],
            "usage": {"include": True},
        }
        ident = key(body, attempt)
        path = folder / (ident + ".json")
        if path.exists():
            return json.loads(path.read_bytes())
        row = {
            "hash": ident,
            "attempt": attempt,
            "batch": batch,
            "request": body,
            "utc_epoch": time.time(),
            "accepted": {},
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(), headers=auth
        )
        try:
            with urllib.request.urlopen(req, timeout=110) as response:
                data = json.load(response)
            row.update(
                id=data.get("id"), model=data.get("model"), provider=data.get("provider"), usage=data.get("usage", {})
            )
            if data.get("error"):
                row["http"] = int(data["error"].get("code", 500))
            else:
                row["http"] = 200
                reply = (data["choices"][0]["message"].get("content") or "").strip()
                row["reply"] = reply
                if str(row["provider"]).lower() != "deepinfra":
                    raise ValueError("provider mismatch")
                clean = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", reply)
                try:
                    phrases = json.loads(clean)
                except json.JSONDecodeError:
                    phrases = []
                if isinstance(phrases, list) and len(phrases) == len(batch):
                    row["accepted"] = {i: t for i, t in zip(batch, phrases, strict=True) if verified(items[i], t)}
        except urllib.error.HTTPError as e:
            row["http"] = e.code
            with contextlib.suppress(ValueError, TypeError):
                row["error"] = json.loads(e.read()).get("error", {}).get("message", "")[:300]
        except (OSError, ValueError, KeyError, IndexError) as e:
            row.update(http=0, error=type(e).__name__)
        if row.get("http") in (401, 402, 403):
            stop.set()
        if row.get("http") == 429:
            time.sleep(5)
        write(path, row)
        return row

    def worker(batch):
        out = []
        for attempt in range(3):
            if stop.is_set() or not batch:
                break
            row = call(batch, attempt)
            out.append(row)
            batch = [i for i in batch if i not in row["accepted"]]
            if batch:
                time.sleep(1 + attempt)
        return out

    todo = [i for i in order if i not in records]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for j, group in enumerate(pool.map(worker, [todo[i : i + 12] for i in range(0, len(todo), 12)])):
            for row in group:
                for i, t in row["accepted"].items():
                    records.setdefault(i, t)
            if j % 30 == 0:
                print("Held-out facts accepted", len(records), "/", len(items), flush=True)  # noqa: T201
    log = [json.loads(f.read_bytes()) for f in sorted(folder.glob("*.json"))]
    for row in log:
        for i, t in row["accepted"].items():
            records.setdefault(i, t)
    assert all(verified(items[i], s) for i, s in records.items())
    lines(OUT / "hosted-calls.jsonl.gz", log)
    lines(OUT / "heldout-paraphrases.jsonl.gz", ({"fact_hash": i, "text": t} for i, t in sorted(records.items())))
    summary = {
        "facts": len(items),
        "accepted": len(records),
        "calls": len(log),
        "status": dict(Counter(str(x.get("http")) for x in log)),
        "cost_usd": sum(float((r.get("usage") or {}).get("cost") or 0) for r in log),
        "missing_usage_on_success": sum(
            r.get("http") == 200 and (r.get("usage") or {}).get("cost") is None for r in log
        ),
        "provider": ROUTE["provider"],
        "training_rows_sent": 0,
    }
    write(OUT / "hosted-summary.json", summary)
    print(summary, flush=True)  # noqa: T201


if __name__ == "__main__":
    run()
