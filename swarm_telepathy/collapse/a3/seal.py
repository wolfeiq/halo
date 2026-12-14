"""Only the committed A2 rosters plus the A3 repair can enter fitting and scoring."""

import json
from collections import Counter
from hashlib import sha256

from ..a2 import address, panels
from ..a2.feasibility import sha
from ..audit import fetch, revised
from ..common import PROTOCOL, checked, encoded, rows, write
from ..language import frames
from ..router import LIMIT, connect
from . import KEY, MODEL, NAME, NEW, OUT, PRIOR, REG, SEAL, SPLIT, A


def path(split, name):
    return NEW if (split, name) == (SPLIT, NAME) else address(split, name)


def receipt():
    target = PRIOR / "MANIFEST.sha256"
    for line in checked(target, A["evidence_2_manifest_sha256"]).decode().splitlines():
        h, rel = line.split("  ", 1)
        checked(PRIOR / rel, h)
    f = json.loads((PRIOR / "feasibility-summary.json").read_bytes())
    summary = json.loads((PRIOR / "construction-check.json").read_bytes())
    assert f["passed"] and len(f["checks"]) == 5 and all(f["checks"].values())
    assert summary["unresolved"] == [[SPLIT, NAME, MODEL, KEY]] and summary["pending"] == 39
    assert f["cohort"] == sha(PRIOR / "feasibility-cohort.json")
    assert json.loads((PRIOR / "human-status.json").read_bytes())["status"] == "unevaluated"
    report = json.loads((OUT / "repair.json").read_bytes())
    assert report["amendment"] == REG and not report["unresolved"] and 1 <= len(report["events"]) <= 5
    assert all(KEY in ev["reject"] for ev in report["events"][:-1])
    history = rows(PRIOR / "pending" / SPLIT / (NAME + ".pending.jsonl.gz"))
    base = next(history)
    current = rows(NEW)
    header = next(current)
    item = header["banks"][MODEL][KEY]
    assert item["frame"] == frames(base["site"], SPLIT)[KEY] and not revised(item["frame"], item["text"])
    assert item["origin"] == report["events"][-1]["request"] and item["check"] == report["events"][-1]["check"]
    added = json.loads((OUT / "filled.json").read_bytes())
    training = next(rows(address("train", NAME)))["banks"]
    assert item["text"].strip().casefold() not in {
        v["text"].strip().casefold() for b in training.values() for v in b.values()
    }
    with connect() as db:
        assert any(
            q["meaning"] == item["frame"]["meaning"] and response == item["text"]
            for q, response in fetch(db, item["origin"])
        )
        assert any(
            q["received"] == item["text"] and type(v) is int and q["meanings"].get(str(v)) == item["frame"]["meaning"]
            for q, v in fetch(db, item["check"])
        )
        assert db.execute("select amount from tally where id=1").fetchone()[0] <= LIMIT
    base["banks"][MODEL][KEY] = item
    del base["incomplete"]
    base["bank_sha256"] = sha256(encoded(base["banks"])).hexdigest()
    assert base == header
    same = 0
    changed = []
    for old, new in zip(history, current, strict=True):
        if "pending_radio" not in old:
            assert old == new
            same += 1
        else:
            assert old["pending_radio"] == KEY
            t = new["task"]
            assert all(t[k] == v for k, v in old["task"].items())
            assert new["plan"]["tick"] <= t["deadline"] <= t["energy"]
            assert len(new["plan"]["actions"]) + 4 == t["decision_limit"]
            changed.append(t["id"])
    assert changed == added["added"] and len(changed) == 39 and same == 261
    counts = Counter()
    seen = set()
    files = {}
    for split, name in panels():
        p = path(split, name)
        stream = rows(p)
        h = next(stream)
        assert h["site"]["name"] == name and h["split"] == split and not h.get("incomplete")
        ids = []
        for row in stream:
            t = row["task"]
            assert "plan" in row and t["id"] not in seen and t["site"] == name and t["split"] == split
            ids.append(t["id"])
            seen.add(t["id"])
        assert len(ids) == h["n"]
        files[f"{split}/{name}"] = sha(p)
        counts[split] += len(ids)
    assert counts == dict(
        train=24000, validation=3200, **{"test-iid": 4800, "test-new-site": 2400, "test-new-generator": 2400}
    )
    assert len(files) == 72 and len(seen) == 36800
    total = json.loads((PRIOR / "ledger/summary.json").read_bytes())["cumulative"] + sum(report["billed"].values())
    write(
        SEAL,
        {
            "protocol": PROTOCOL,
            "amendment": REG,
            "parent": A["amendment_2_sha256"],
            "files": files,
            "counts": counts,
            "cohort": f["cohort"],
            "checks": f["checks"],
            "human": "unevaluated",
            "battery_increases": summary["increased"] + len(added["battery_increases"]),
            "language_usd": total,
            "language_evidence": sha(OUT / "language-attempts.jsonl.gz"),
            "repair": sha(OUT / "repair.json"),
            "filled": sha(OUT / "filled.json"),
            "verified_surfaces": sum(summary["surfaces"].values()) + 1,
        },
    )
    print("Seal", sha(SEAL), counts, total)  # noqa: T201


def require_seal(expected):
    seal = json.loads(checked(SEAL, expected))
    if seal["amendment"] != REG or seal["protocol"] != PROTOCOL or not all(seal["checks"].values()):
        raise RuntimeError("Invalid seal")
    for s, n in panels():
        checked(path(s, n), seal["files"][s + "/" + n])
    return seal


def records(split, name, seal):
    p = path(split, name)
    checked(p, seal["files"][split + "/" + name])
    stream = rows(p)
    return next(stream), list(stream)


def load(split, name, seal):
    h, rr = records(split, name, seal)
    return h, [r["task"] for r in rr]


if __name__ == "__main__":
    receipt()
