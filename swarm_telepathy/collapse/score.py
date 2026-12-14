"""Paired scoring and non-selective subgroups. Refuse incomplete or mispaired gates."""

import csv
import io
import sys
from collections import Counter

import numpy as np

from .a3 import OUT
from .a3.seal import load, require_seal
from .common import FRAMES, RULES, P, rows, save_rows, write
from .seal import episode
from .tasks import result, tests

SEEDS = [f"B3-{s}" for s in P["seeds"]["training"]]
HOSTED = ["B5-large_a", "B5-large_b"]
ARMS = ["B0", "B0-routine", "B1", "B2", *SEEDS, "B4-base", "B4-C-F0-s3", *HOSTED]


def signflip(diff):
    units = np.rint(np.asarray(diff) * 3).astype(np.int32)
    assert np.allclose(units / 3, diff)
    observed = abs(units.sum())
    b = 0
    random = np.random.Generator(np.random.PCG64(P["seeds"]["permutation"]))
    for _ in range(100):
        signs = 2 * random.integers(0, 2, size=(1000, len(units)), dtype=np.int8) - 1
        b += int((np.abs(signs @ units) >= observed).sum())
    return (b + 1) / 100001


def compare(values, roster):
    for k in ("B0", "B2", *SEEDS, *HOSTED):
        if k not in values:
            return {"status": "indeterminate", "missing": sorted({"B0", "B2", *SEEDS, *HOSTED} - values.keys())}
    assert len(roster) == 2400 and all(len(v) == 2400 for v in values.values())
    v = {k: np.asarray(z, dtype=float) for k, z in values.items()}
    v["B3"] = np.mean([v[k] for k in SEEDS], axis=0)

    def best(arms):
        return min(arms, key=lambda k: (-round(v[k].mean(), 12), k))

    small = best(["B2", "B3"])
    large = best(HOSTED)
    diff = v[large] - v[small]
    margin = float(diff.mean())
    room = float((v["B0"] - v[small]).mean())
    p = signflip(diff)

    def gains(key, items):
        return {label: float(diff[[t[key] == label for t in roster]].mean()) for label in items}

    frames = gains("frame", FRAMES)
    rules = gains("rule", RULES)
    passed = [
        room >= 0.2 - 1e-12,
        margin >= 0.1 - 1e-12 and p < 0.05,
        sum(g > 1e-12 for g in frames.values()) >= 3 and all(g > 1e-12 for g in rules.values()),
    ]
    return {
        "status": "pass" if all(passed) else "fail",
        "comparator": small,
        "hosted": large,
        "headroom": room,
        "advantage": margin,
        "paired_p": p,
        "frame_gains": frames,
        "rule_gains": rules,
        "passes": passed,
    }


def stats(arm, part, kind, key, records):
    failed = Counter(x["reason"] for x in records)
    violations = Counter(y for x in records for y in x["violations"])
    return dict(
        arm=arm,
        split=part,
        group=kind,
        value=key,
        n=len(records),
        **{
            k: sum(r[k] for r in records)
            for k in ("success", "safe", "served", "wrong", "hazard_entries", "bytes", "ticks", "questions", "wait")
        },
        **{k: violations[k] for k in RULES},
        **{k: failed[k] for k in ("unsafe", "expired", "format", "decision cap")},
    )


def replicate(header, t, r):
    e = episode(header, t)
    history = []
    for move in r["actions"]:
        history.append({"view": e.view(), "action": move})
        e.step(move)
    assert all(value == r[k] for k, value in e.score().items())
    return {
        "task": t,
        "decisions": history,
        "messages": e.air,
        "world": e.events,
        "routes": e.routes,
        "score": e.score(),
    }


def analyze(sha):
    seal = require_seal(sha)
    sheet = []
    missing = {}
    by_part = {}
    cases = []
    v = {}
    for part in dict.fromkeys(s for s, n in tests()):
        panels = [(s, n) for s, n in tests() if s == part]
        source = {n: load(s, n, seal) for s, n in panels}
        tasks = [t for h, group in source.values() for t in group]
        scores = {}
        for arm in ARMS:
            gaps = [n for s, n in panels if not result(arm, s, n).exists()]
            if gaps:
                missing[part + "/" + arm] = gaps
                continue
            entries = [r for s, n in panels for r in rows(result(arm, s, n))]
            for t, r in zip(tasks, entries, strict=True):
                assert t["id"] == r["mission"] and r["reason"] and all(t[k] == r[k] for k in ("rule", "frame", "site"))
                assert r["success"] == (r["served"] == 2 and r["safe"] and r["ticks"] <= t["deadline"])
            scores[arm] = entries
            for key, labels in (("all", ["all"]), ("frame", FRAMES), ("rule", RULES), ("site", list(source))):
                for label in labels:
                    selected = [r for r in entries if key == "all" or r[key] == label]
                    sheet.append(stats(arm, part, key, label, selected))
            if part == "test-new-site":
                for success in (True, False):
                    for t, r in zip(tasks, entries, strict=True):
                        if r["success"] == success:
                            cases.append(dict(arm=arm, **replicate(source[t["site"]][0], t, r)))
                            break
        if all(seed in scores for seed in SEEDS):
            for example in [r for r in sheet if r["split"] == part and r["arm"] == SEEDS[0]]:
                subset = [
                    r
                    for r in sheet
                    if r["arm"] in SEEDS and all(r[k] == example[k] for k in ("split", "group", "value"))
                ]
                assert len(subset) == 3
                sheet.append(
                    {
                        k: (
                            "B3"
                            if k == "arm"
                            else x
                            if isinstance(x, str) or k == "n"
                            else sum(r[k] for r in subset) / 3
                        )
                        for k, x in example.items()
                    }
                )
        by_part[part] = {a: sum(r["success"] for r in rr) for a, rr in scores.items()}
        if part == "test-new-site":
            v = {a: [r["success"] for r in rr] for a, rr in scores.items()}
            verdict = compare(v, tasks)
    if not sheet:
        raise ValueError("No complete arms")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=sheet[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(sheet)
    (OUT / "metrics.csv").write_bytes(buf.getvalue().encode())
    save_rows(OUT / "examples.jsonl.gz", cases)
    write(OUT / "gate.json", {"gate": verdict, "counts": by_part, "incomplete": missing})
    print(verdict, by_part)  # noqa: T201


if __name__ == "__main__":
    analyze(sys.argv[1])
