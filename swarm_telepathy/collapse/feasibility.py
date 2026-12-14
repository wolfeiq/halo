"""CPU-only, pre-seal feasibility check for Amendment 1. No test readers or fitting."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .amendment import AMENDMENT, DEST, STUDY, check_human
from .common import FRAMES, KINDS, OUT, PROTOCOL, RULES, rows, save_rows, write
from .controls import ignore, oracle
from .seal import address, episode, sha
from .sites import shortest

PARTS = ("train", "validation")
SITES = tuple(f"{k}-{i}" for k in KINDS for i in range(4))
PLAN = DEST / "feasibility-cohort.json"
BATTERY = 230


def source(split, name, expected):
    if split not in PARTS or name not in SITES:
        raise ValueError("Only training and validation allowed")
    path = address(split, name)
    if sha(path) != expected:
        raise ValueError("Input file changed")
    stream = rows(path)
    header = next(stream)
    tasks = list(stream)
    assert header["protocol"] == PROTOCOL and header["site"]["name"] == name
    assert len(tasks) == header["n"] == (1500 if split == "train" else 200)
    assert all(t["split"] == split and t["site"] == name for t in tasks)
    return header, tasks


def select(tasks, site_ordinal):
    def priority(t):
        return hashlib.sha256((STUDY["B"]["train"]["seed"] + t["id"]).encode()).hexdigest(), t["id"]

    result = []
    for i, frame in enumerate(FRAMES):
        for j, rule in enumerate(RULES):
            cell = [t for t in tasks if (t["frame"], t["rule"]) == (frame, rule)]
            assert len(cell) == 75
            result.extend(sorted(cell, key=priority)[: 6 + int(j == (site_ordinal + i) % 4)])
    assert len(result) == 125 and len({t["id"] for t in result}) == 125
    return result


def freeze():
    check_human()
    manifest = {line.split("  ", 1)[1]: line[:64] for line in (OUT / "MANIFEST.sha256").read_text().splitlines()}
    seen = set()
    entries = []
    for split in PARTS:
        frame_counts = Counter()
        rule_counts = Counter()
        for ordinal, name in enumerate(SITES):
            path = address(split, name)
            expected = manifest[path.relative_to(OUT).as_posix()]
            _, tasks = source(split, name, expected)
            chosen = select(tasks, ordinal) if split == "train" else tasks
            ids = [t["id"] for t in chosen]
            assert len(set(ids)) == len(ids) and not seen.intersection(ids)
            seen.update(ids)
            frame_counts.update(t["frame"] for t in chosen)
            rule_counts.update(t["rule"] for t in chosen)
            entries.append({"split": split, "site": name, "source": expected, "ids": ids})
        n = 2000 if split == "train" else 3200
        assert frame_counts == dict.fromkeys(FRAMES, n // 5) and rule_counts == dict.fromkeys(RULES, n // 4)
    assert len(seen) == 5200
    write(PLAN, {"amendment": AMENDMENT, "files": entries})
    return sha(PLAN)


def relaxed_bound(e):
    # Optimistic bound, separate from the scored run. Ignore gas, later flooding,
    # temporary warnings, extra maneuvers and every clearance cost.
    forbidden = {e.task["floor"], e.task["flood"]}
    if e.task["barrier"]:
        forbidden.add(e.hazard_node)
    node = 0
    minimum = e.clock + 2 * (1 + 6)
    for who in e.task["order"]:
        dest = e.site["fixtures"][e.people[who]["index"]]["node"]
        distance, trail = shortest(e.grid, node, dest, forbidden)
        if not trail:
            return None
        minimum += 2 * distance
        node = dest
    return minimum


def play(h, t, arm):
    e = episode(h, t)
    start = e.clock
    actions = []
    while not e.reason:
        a = oracle(e)[0] if arm == "B0" else ignore(e.view())
        actions.append(a)
        e.step(a)
    return dict(
        **e.score(),
        deadline=t["deadline"],
        arm=arm,
        actions=actions,
        remaining=e.battery["carrier"],
        initial_tick=start,
        services=[r for r in e.events if r["event"] == "service"],
    )


def paired(h, t):
    result = {k: t[k] for k in ("id", "site", "split", "index", "frame", "rule", "deadline")}
    result["kind"] = h["site"]["kind"]
    result["optimistic_ticks"] = relaxed_bound(episode(h, t))
    for arm in ("B0", "B1"):
        record = play(h, t, arm)
        expired = record["reason"] == "expired"
        assert record["ticks"] <= t["deadline"] <= BATTERY
        if expired:
            assert record["ticks"] == t["deadline"]
        projected = record
        if expired and t["deadline"] < BATTERY:
            # This copy never enters a roster, scored result, or model input cache.
            projected = play(h, {**t, "deadline": BATTERY}, arm)
            assert projected["actions"][: len(record["actions"])] == record["actions"]
            assert projected["ticks"] >= t["deadline"]
            if projected["success"]:
                assert projected["ticks"] > t["deadline"]
        if projected["success"]:
            assert result["optimistic_ticks"] is not None and result["optimistic_ticks"] <= projected["ticks"]
        record["deadline_rescue"] = bool(expired and projected["success"])
        record["joint_expiry"] = expired and not record["remaining"]
        record["at_battery_limit"] = {
            k: projected[k] for k in ("success", "ticks", "reason", "actions", "served", "violations")
        }
        result[arm] = record
    assert result["B0"]["initial_tick"] == result["B1"]["initial_tick"]
    return result


def file_path(split, name):
    return DEST / "feasibility" / split / (name + ".jsonl.gz")


def run_file(entry):
    split = entry["split"]
    name = entry["site"]
    header, tasks = source(split, name, entry["source"])
    indexed = {t["id"]: t for t in tasks}
    path = file_path(split, name)
    save_rows(path, (paired(header, indexed[mid]) for mid in entry["ids"]))
    return split, name, sha(path)


def run(expected, workers):
    check_human()
    if sha(PLAN) != expected:
        raise ValueError("Cohort checksum mismatch")
    cohort = json.loads(PLAN.read_bytes())
    if cohort["amendment"] != AMENDMENT or freeze() != expected:
        raise ValueError("Unregistered cohort")
    output = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, name, file_sha in pool.map(run_file, cohort["files"]):
            output[f"{split}/{name}"] = file_sha
            print("Paired CPU run", split, name, flush=True)  # noqa: T201
    write(DEST / "feasibility-files.json", {"files": output, "cohort": expected, "amendment": AMENDMENT})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.cohort:
        run(args.cohort, args.workers)
    else:
        print(freeze())  # noqa: T201
