"""Tabulate the amended CPU runs. This analysis does not execute any policy."""

import csv
import io
import json
import math
from collections import Counter, defaultdict

from .amendment import AMENDMENT, DEST
from .common import KINDS, RULES, rows, write, write_once
from .feasibility import BATTERY, PARTS, PLAN, SITES, file_path, source
from .seal import sha


def cut_category(header, t):
    # Independent unweighted connectivity check, using only permanent obstacles.
    graph = defaultdict(set)
    for u, v, _, _ in header["site"]["edges"]:
        if [u, v] != t["closure"]:
            graph[u].add(v)
            graph[v].add(u)
    fixtures = header["site"]["fixtures"]
    barriers = {t["floor"], t["flood"]}
    if t["barrier"]:
        barriers.add(fixtures[header["site"]["sop"]["threshold"]]["node"])
    goals = {fixtures[header["deck"][card]["index"]]["node"] for card in t["people"]}
    if goals & barriers:
        return "blocked_destination"
    reached = {0}
    todo = [0]
    while todo:
        added = graph[todo.pop()] - barriers - reached
        todo.extend(added)
        reached.update(added)
    return "connected" if goals <= reached else "cut_route"


def audited():
    proof = json.loads((DEST / "feasibility-files.json").read_bytes())
    assert proof["amendment"] == AMENDMENT and proof["cohort"] == sha(PLAN)
    groups = defaultdict(list)
    for entry in json.loads(PLAN.read_bytes())["files"]:
        part = entry["split"]
        name = entry["site"]
        if part not in PARTS or name not in SITES:
            raise ValueError("Non-development file")
        path = file_path(part, name)
        assert sha(path) == proof["files"][f"{part}/{name}"]
        header, tasks = source(part, name, entry["source"])
        for r, mid in zip(rows(path), entry["ids"], strict=True):
            t = tasks[r["index"]]
            assert t["id"] == mid == r["id"]
            assert all(t[k] == r[k] for k in ("deadline", "site", "split", "frame", "rule"))
            assert r["kind"] == header["site"]["kind"]
            r["connectivity"] = cut_category(header, t)
            assert (r["optimistic_ticks"] is None) == (r["connectivity"] != "connected")
            for arm in ("B0", "B1"):
                d = r[arm]
                projected = d["at_battery_limit"]
                assert d["mission"] == mid and d["arm"] == arm
                assert (
                    d["success"]
                    == (d["reason"] == "success")
                    == (d["safe"] and d["served"] == 2 and d["ticks"] <= r["deadline"])
                )
                assert d["ticks"] + d["remaining"] == BATTERY
                assert d["deadline_rescue"] == (not d["success"] and projected["success"])
                assert d["success"] == (projected["success"] and projected["ticks"] <= r["deadline"])
            groups[part].append(r)
    assert {s: len(g) for s, g in groups.items()} == {"train": 2000, "validation": 3200}
    assert len({r["id"] for g in groups.values() for r in g}) == 5200
    return groups


def ratio(a, b):
    return round(a / b, 8) if b else None


def metric(group, arm):
    n = len(group)
    counts = Counter(r[arm]["reason"] for r in group)
    failures = n - counts["success"]
    rescues = sum(r[arm]["deadline_rescue"] for r in group)
    joint = sum(r[arm]["joint_expiry"] for r in group)
    assert counts["unsafe"] + counts["expired"] + counts["decision cap"] == failures
    return {
        "n": n,
        "success": counts["success"],
        "rate": ratio(counts["success"], n),
        "failures": failures,
        "expired": counts["expired"],
        "expiry_share_of_failures": ratio(counts["expired"], failures),
        "joint_expiry": joint,
        "unsafe": counts["unsafe"],
        "decision_cap": counts["decision cap"],
        "deadline_rescues": rescues,
        "deadline_share_of_failures": ratio(rescues, failures),
        "success_at_230": counts["success"] + rescues,
    }


def values(group):
    return sorted(r["B0"]["at_battery_limit"]["ticks"] for r in group if r["B0"]["at_battery_limit"]["success"])


def timing(group):
    times = values(group)
    n = len(group)
    p90 = math.ceil(9 * n / 10)
    connected = Counter(r["connectivity"] for r in group)
    long = sum((r["optimistic_ticks"] or 0) > BATTERY for r in group)
    cap = [r["B0"] for r in group if r["B0"]["reason"] == "decision cap"]
    return {
        "n": n,
        "deadline_for_90pct_all": times[p90 - 1] if len(times) >= p90 else None,
        "required": p90,
        "max_success": len(times),
        "max_rate": ratio(len(times), n),
        "noncompletion": n - len(times),
        "finish_quantiles_successes_only": {
            f"p{i}": times[math.ceil(i * len(times) / 100) - 1] for i in [10, 25, 50, 75, 90, 95, 100]
        }
        if times
        else {},
        "disconnected": n - connected["connected"],
        "blocked_destination": connected["blocked_destination"],
        "cut_route": connected["cut_route"],
        "minimum_over_battery": long,
        "optimistic_max": connected["connected"] - long,
        "ends_in_wait": sum(d["actions"][-1]["action"] == "wait" for d in cap),
        "expiry_destinations": dict(
            Counter(r["B0"]["at_battery_limit"]["reason"] for r in group if r["B0"]["reason"] == "expired")
        ),
        "projected_endings": dict(Counter(r["B0"]["at_battery_limit"]["reason"] for r in group)),
    }


def table(path, data):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    write_once(DEST / path, stream.getvalue().encode())


def summarize():
    populations = audited()
    stats = []
    curve = []
    timings = {}
    for part, records in populations.items():
        for key, labels in (("all", ["all"]), ("kind", KINDS), ("rule", RULES), ("site", SITES)):
            for label in labels:
                group = [r for r in records if key == "all" or r[key] == label]
                for arm in ("B0", "B1"):
                    stats.append(dict(split=part, group=key, stratum=label, arm=arm, **metric(group, arm)))
                if key == "site":
                    continue
                timings[f"{part}/{label}"] = timing(group)
                hist = Counter(values(group))
                running = 0
                deadlines = Counter(r["deadline"] for r in group)
                for tick in range(BATTERY + 1):
                    running += hist[tick]
                    curve.append(
                        {
                            "split": part,
                            "group": key,
                            "stratum": label,
                            "tick": tick,
                            "n": len(group),
                            "registered_deadline_count": deadlines[tick],
                            "oracle_completions": hist[tick],
                            "cumulative_completions": running,
                            "feasible_share": ratio(running, len(group)),
                        }
                    )
    table("metrics.csv", stats)
    table("deadlines.csv", curve)
    overall = {f"{m['split']}/{m['arm']}": m for m in stats if m["group"] == "all"}
    successes = overall["validation/B0"]["success"]
    report = {
        "amendment": AMENDMENT,
        "cohort": sha(PLAN),
        "gate": {"successes": successes, "required": 2240, "n": 3200, "stop": successes < 2240},
        "overall": overall,
        "timing": timings,
    }
    write(DEST / "feasibility-summary.json", report)
    return report


if __name__ == "__main__":
    summarize()
