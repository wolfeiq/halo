"""Preseal replay on the registered development populations only."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256

from ..common import FRAMES, KINDS, RULES, checked, rows, save_rows, write
from ..controls import REROUTE, WAIT, ignore, oracle
from ..world import Episode
from . import OUT, REG, address
from .planner import replay, target

PLAN = OUT / "feasibility-cohort.json"
PARTS = ("train", "validation")
SITES = tuple(f"{k}-a2{i}" for k in KINDS for i in range(4))
SEED = "collapse-v1/a2/train/"
ARMS = ("B0", "B0-routine", "B1")
REPAIR = "B0-wait-repair"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(split, name, expected):
    if split not in PARTS or name not in SITES:
        raise ValueError("Development only")
    p = address(split, name)
    checked(p, expected)
    stream = rows(p)
    h = next(stream)
    items = list(stream)
    assert h["amendment"] == REG and h["site"]["name"] == name and h["split"] == split
    assert len(items) == h["n"] == (1500 if split == "train" else 200)
    assert all(r["task"]["split"] == split and r["task"]["site"] == name for r in items)
    return h, {r["task"]["id"]: r for r in items}


def select(items, ordinal):
    cells = defaultdict(list)
    for mid, r in items.items():
        t = r["task"]
        cells[t["frame"], t["rule"]].append((sha256((SEED + mid).encode()).hexdigest(), mid))
    ids = []
    for i, frame in enumerate(FRAMES):
        for j, rule in enumerate(RULES):
            cell = cells[frame, rule]
            assert len(cell) == 75
            ids.extend(mid for _, mid in sorted(cell)[: 6 + int(j == (ordinal + i) % 4)])
    return ids


def freeze():
    entries = []
    seen = set()
    for split in PARTS:
        frame_counts = Counter()
        rule_counts = Counter()
        for ordinal, name in enumerate(SITES):
            path = address(split, name)
            expected = sha(path)
            _, items = read(split, name, expected)
            ids = select(items, ordinal) if split == "train" else list(items)
            assert len(ids) == (125 if split == "train" else 200)
            assert not seen.intersection(ids)
            seen.update(ids)
            frame_counts.update(items[i]["task"]["frame"] for i in ids)
            rule_counts.update(items[i]["task"]["rule"] for i in ids)
            entries.append({"split": split, "site": name, "source": expected, "ids": ids})
        n = 2000 if split == "train" else 3200
        assert frame_counts == dict.fromkeys(FRAMES, n // 5) and rule_counts == dict.fromkeys(RULES, n // 4)
    assert len(seen) == 5200
    write(PLAN, {"amendment": REG, "seed": SEED, "files": entries})
    print("Cohort", sha(PLAN))  # noqa: T201


def wait_repair(e):
    # Diagnostic only. Preserve kit, direction, clearance and greedy service.
    original, action = oracle(e)
    if original["action"] == "ask":
        return original
    node, _ = target(e, len(e.served))
    tmp = copy(e)
    spare = e.task["decision_limit"] - e.steps - (2 - len(e.served))
    for delay, first, armed in sorted(
        [(6 * i, i > 0, e.safe_route) for i in range(spare + 1)]
        + [(6 * i + 4, i > 0, True) for i in range(spare) if not e.safe_route]
    ):
        tmp.clock = e.clock + 1 + delay
        trail, legs = tmp.route(node, armed)
        if trail and all(not tmp.danger(n, t) for n, t, _ in legs):
            if first:
                return WAIT
            return REROUTE if delay else action
    return WAIT


def play(h, r, arm, relief=False):
    t = r["task"]
    if relief:
        t = dict(t, deadline=t["energy"])
    e = Episode(h["site"], t, h["banks"], h["deck"])
    start = e.clock
    if arm == "B0":
        actions = r["plan"]["actions"]
        valid = replay(e, r["plan"])
        if not valid and e.reason == "success":
            raise ValueError("Replay tick or count mismatch")
    else:
        actions = []
        while not e.reason:
            if arm == "B0-routine":
                action = oracle(e)[0]
            elif arm == REPAIR:
                action = wait_repair(e)
            elif arm == "B1":
                action = ignore(e.view())
            else:
                raise ValueError("Unknown arm")
            actions.append(action)
            e.step(action)
    rec = dict(
        **e.score(),
        arm=arm,
        start=start,
        deadline=t["deadline"],
        energy=t["energy"],
        decision_limit=t["decision_limit"],
        optimal=r["plan"]["tick"],
        remaining=e.battery["carrier"],
        actions=actions,
        entries=e.entries,
        services=[x for x in e.events if x["event"] == "service"],
    )
    if not relief:
        rec.update(joint_expiry=e.reason == "expired" and e.battery["carrier"] == 0, deadline_rescue=False)
        if e.reason == "expired" and e.battery["carrier"] > 0 and arm != "B0":
            audit = play(h, r, arm, True)
            if actions != audit["actions"][: len(actions)]:
                raise ValueError("Changed prefix")
            rec.update(deadline_rescue=audit["success"], at_battery_limit=audit)
    return rec


def location(entry, repair):
    return OUT / ("repair" if repair else "feasibility") / entry["split"] / (entry["site"] + ".jsonl.gz")


def per_file(args):
    entry, repair = args
    h, items = read(entry["split"], entry["site"], entry["source"])
    dest = location(entry, repair)
    save_rows(dest, (play(h, items[mid], arm) for mid in entry["ids"] for arm in ((REPAIR,) if repair else ARMS)))
    return sha(dest)


def summarize(entries, repair):
    data = defaultdict(Counter)
    for entry in entries:
        split = entry["split"]
        ids = entry["ids"]
        arms = (REPAIR,) if repair else ARMS
        records = list(rows(location(entry, repair)))
        assert len(records) == len(ids) * len(arms)
        for i, r in enumerate(records):
            assert (r["mission"], r["arm"]) == (ids[i // len(arms)], arms[i % len(arms)])
            if r["success"]:
                assert r["served"] == 2 and r["safe"] and r["ticks"] >= r["optimal"] and r["ticks"] <= r["deadline"]
            for field in ("all", "site/" + r["site"].split("-")[0], "rule/" + r["rule"]):
                c = data[split + "/" + r["arm"] + "/" + field]
                c["n"] += 1
                c["success"] += int(r["success"])
                c["reason/" + r["reason"]] += 1
                c["deadline_rescue"] += int(r["deadline_rescue"])
                c["joint_expiry"] += int(r["joint_expiry"])
    return dict(data)


def run(expected):
    plan = json.loads(checked(PLAN, expected))
    assert plan["amendment"] == REG
    entries = plan["files"]
    with ProcessPoolExecutor(max_workers=9) as pool:
        hashes = list(pool.map(per_file, [(e, False) for e in entries]))
        data = summarize(entries, False)
        checks = {}
        for split, n in zip(PARTS, (2000, 3200), strict=True):
            for arm in ARMS:
                c = data[split + "/" + arm + "/all"]
                assert c["n"] == n
                print(split, arm, c, flush=True)  # noqa: T201
            checks[split + "/B0"] = data[split + "/B0/all"]["success"] == n
            checks[split + "/B1"] = 10 * data[split + "/B1/all"]["success"] < n
        checks["validation/B0-routine"] = data["validation/B0-routine/all"]["success"] >= 2720
        write(
            OUT / "feasibility-summary.json",
            {
                "amendment": REG,
                "cohort": expected,
                "checks": checks,
                "passed": all(checks.values()),
                "stats": data,
                "hashes": hashes,
            },
        )
        if not checks["validation/B0-routine"]:
            hashes = list(pool.map(per_file, [(e, True) for e in entries]))
            diagnostics = summarize(entries, True)
            write(
                OUT / "wait-diagnostic.json",
                {"amendment": REG, "cohort": expected, "stats": diagnostics, "hashes": hashes},
            )
            for split in PARTS:
                print(split, REPAIR, diagnostics[split + "/" + REPAIR + "/all"])  # noqa: T201
        print("PASS" if all(checks.values()) else "STOP", checks)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort")
    args = parser.parse_args()
    if args.cohort:
        run(args.cohort)
    else:
        freeze()
