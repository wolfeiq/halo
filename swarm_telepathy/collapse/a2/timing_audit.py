"""Audit free-text serialization on the locked development cohort. No change to B0."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from ..common import checked, save_rows, write
from ..world import Episode
from . import OUT
from .feasibility import PARTS, PLAN, read
from .planner import INTENTS, plan, replay


def inspect(entry):
    split = entry["split"]
    name = entry["site"]
    h, items = read(split, name, entry["source"])
    reports = []
    for mid in entry["ids"]:
        r = items[mid]
        t = r["task"]
        baseline = r["plan"]
        sizes = [
            len(c["question"].encode())
            for c in baseline["actions"]
            if c["action"] == "ask" and c["question"] not in INTENTS
        ]
        if not sizes:
            continue
        e = Episode(h["site"], t, h["banks"], h["deck"])
        other = plan(e, standard_questions_only=True)
        if other:
            assert other["tick"] >= baseline["tick"] and replay(e, other)
        reports.append(
            {
                "id": mid,
                "split": split,
                "site": name,
                "lengths": sizes,
                "tick": baseline["tick"],
                "deadline": t["deadline"],
                "decisions": baseline["decisions"],
                "limit": t["decision_limit"],
                "standard": other,
            }
        )
    return reports


def run():
    registered = json.loads((OUT / "feasibility-summary.json").read_bytes())
    entries = json.loads(checked(PLAN, registered["cohort"]))["files"]
    result = {s: Counter() for s in PARTS}
    with ProcessPoolExecutor(max_workers=9) as pool:
        data = [r for group in pool.map(inspect, entries) for r in group]
    for r in data:
        c = result[r["split"]]
        c["custom"] += 1
        c["over_240"] += int(max(r["lengths"]) > 240)
        c["max_bytes"] = max(c["max_bytes"], max(r["lengths"]))
        other = r["standard"]
        if not other:
            c["infeasible"] += 1
        elif other["tick"] == r["tick"]:
            c["same_tick"] += 1
        else:
            c["later"] += 1
    save_rows(OUT / "question-diagnostic.jsonl.gz", data)
    write(OUT / "question-diagnostic.json", result)
    print(result)  # noqa: T201


if __name__ == "__main__":
    run()
