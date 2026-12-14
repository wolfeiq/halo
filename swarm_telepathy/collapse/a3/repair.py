"""One authorized held-out radio repair only."""

import json
from collections import Counter
from hashlib import sha256

from ..a2.generate import derive
from ..a2.planner import plan
from ..a2.radio import banned
from ..common import checked, encoded, rows, save_rows, write
from ..language import frames, group
from ..router import connect
from ..world import Episode
from . import KEY, MODEL, NAME, NEW, OUT, PRIOR, REG, SPLIT, A


def run():
    checked(PRIOR / "MANIFEST.sha256", A["evidence_2_manifest_sha256"])
    start = json.loads((PRIOR / "ledger-start.json").read_bytes())["row"] + sum(
        json.loads((PRIOR / "ledger/summary.json").read_bytes())["shards"]
    )
    source = PRIOR / "pending" / SPLIT / (NAME + ".pending.jsonl.gz")
    stream = rows(source)
    h = next(stream)
    items = list(stream)
    assert h["incomplete"] and KEY not in h["banks"][MODEL]
    s = h["site"]
    slot = frames(s, SPLIT)[KEY]
    kept, review, missing = group(s, SPLIT, MODEL, [(KEY, slot)], banned(SPLIT, NAME), amendment3=True)
    records = []
    bill = Counter()
    with connect() as db:
        for i, cid, arm, body, status, maximum, amount, raw, beg, end in db.execute(
            "SELECT rowid,* FROM calls WHERE rowid>? AND arm in ('gen_a','check') ORDER BY rowid", (start,)
        ):
            response = json.loads(raw)
            response.pop("user_id", None)
            if "error" in response:
                response["error"].pop("metadata", None)
            records.append(
                {
                    "row": i,
                    "id": cid,
                    "arm": arm,
                    "status": status,
                    "request": json.loads(body),
                    "response": response,
                    "cost_or_reserve": amount,
                    "maximum": maximum,
                    "started": beg,
                    "ended": end,
                }
            )
            bill[arm] += amount
    save_rows(OUT / "language-attempts.jsonl.gz", records)
    write(OUT / "repair.json", {"amendment": REG, "events": review, "unresolved": missing, "billed": bill})
    print("attempts", len(review), "unresolved", missing, "cost", sum(bill.values()), flush=True)  # noqa: T201
    if missing:
        raise RuntimeError("Registered generation exhausted. No seal.")
    h["banks"][MODEL][KEY] = kept[KEY]
    del h["incomplete"]
    h["bank_sha256"] = sha256(encoded(h["banks"])).hexdigest()
    changes = []
    added = []
    for row in items:
        if "pending_radio" not in row:
            continue
        assert row.pop("pending_radio") == KEY
        t = row["task"]
        added.append(t["id"])
        t.update(deadline=10**6, energy=10**6)
        solution = plan(Episode(s, t, h["banks"], h["deck"]))
        if not solution:
            raise RuntimeError("Unplannable pending slot")
        derive(t, solution)
        if t["energy"] > 230:
            changes.append([SPLIT, NAME, t["id"], solution["tick"], t["energy"]])
        row["plan"] = solution
    assert len(added) == 39 and added == [r[2] for r in json.loads((PRIOR / "pending-slots.json").read_bytes())]
    save_rows(NEW, [h, *items])
    write(OUT / "filled.json", {"added": added, "battery_increases": changes})
    print("Completed slots", len(added))  # noqa: T201


if __name__ == "__main__":
    run()
