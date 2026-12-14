"""Evaluate the registered placements on precisely the v2 open cohort."""

import csv
import gzip
from collections import Counter, defaultdict
from functools import lru_cache

from swarm_telepathy.delivery_data import _closed_grid
from swarm_telepathy.delivery_env import COMPASS, distances_to
from swarm_telepathy.recovery_pair.controller import frame
from swarm_telepathy.recovery_pair.survey import DEPART, INSPECT, MOVE, SETTLE, Map, sources
from swarm_telepathy.recovery_pair.survey import RESULT as V2

from .common import PROTOCOL, save

POINTS = ("departure", "midpoint", "dock")
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))
EXT = PROTOCOL["stage0"]["extensions"]


def route(grid, start, field):
    p = tuple(start)
    cells = [p]
    while field[p]:
        p = next((p[0] + r, p[1] + c) for r, c in DIRS if field.get((p[0] + r, p[1] + c)) == field[p] - 1)
        cells.append(p)
    return cells


@lru_cache(maxsize=16384)
def costs(first, direction, target, tick):
    return tuple(
        len(frame(k, v, t, i)) + 2
        for i, (k, v, t) in enumerate(
            (("recheck", first, tick), ("bearing", direction, tick + 1), ("reply", target, tick + 2)), 3
        )
    )


def run():
    with gzip.open(V2 / "geometry-cases.csv.gz", "rt") as file:
        allow = {r["registration_hash"] for r in csv.DictReader(file) if r["cohort"] in ("training", "development")}
    assert len(allow) == 45844
    totals = defaultdict(Counter)
    n = 0
    two = 0
    for _, cases in sources():
        for case in cases:
            g = Map(case)
            if g.key not in allow:
                continue
            allow.remove(g.key)
            n += 1
            cfg, m = case["settings"], case["map_row"]
            grid = _closed_grid(m["prior"], m["update"]) if cfg["changed"] else m["prior"]
            docks = {b["bay"]: b["cell"] for b in cfg["bays"].values()}
            fields = {k: distances_to(grid, v) for k, v in docks.items()}
            bearing = COMPASS[cfg["target_direction"]]
            for first in g.names:
                wrong = first != g.target
                path = route(grid, m["start"], fields[first])
                length = len(path) - 1
                for point in POINTS:
                    moves = {"departure": 0, "midpoint": length // 2, "dock": length}[point]
                    taken = DEPART + moves * MOVE + (INSPECT if point == "dock" else 0)
                    remaining = fields[g.target][path[moves]]
                    end = taken + 3 + remaining * MOVE + (0 if point == "dock" and not wrong else INSPECT) + SETTLE
                    sizes = costs(first, bearing, g.target, taken)
                    for ext in EXT:
                        dl = g.deadline + ext
                        charged = min(3, max(0, dl - taken)) if moves <= g.budget else 0
                        delivered = int(moves + remaining <= g.budget and end <= dl)
                        baseline = int(
                            not wrong and length <= g.budget and DEPART + length * MOVE + INSPECT + SETTLE <= dl
                        )
                        if point == "dock" and wrong and ext == 0:
                            two += int(moves + remaining <= g.budget and end - 1 <= dl)
                        for policy, fire in (("always_" + point, True), ("oracle_" + point, wrong), ("never", False)):
                            if policy == "never" and point != "departure":
                                continue
                            c = totals[policy, ext, wrong]
                            c["n"] += 1
                            c["delivered"] += delivered if fire else baseline
                            c["ticks"] += charged if fire else 0
                            c["bytes"] += sum(sizes[:charged]) if fire else 0
    assert not allow and n == 45844
    table = []
    for (policy, ext, wrong), c in sorted(totals.items()):
        table.append(dict(policy=policy, extension=ext, wrong=wrong, **c))
    mixed = []
    for policy, ext in sorted({(p, e) for p, e, _ in totals}):
        correct, wrong = (totals[policy, ext, w] for w in (False, True))
        for kind, (num, den) in PROTOCOL["stage0"]["weight_wrong"].items():
            values = {
                k: (1 - num / den) * correct[k] / correct["n"] + num / den * wrong[k] / wrong["n"]
                for k in ("delivered", "ticks", "bytes")
            }
            mixed.append(
                dict(policy=policy, extension=ext, kind=kind, **values, expected_deliveries=n * values["delivered"])
            )
    advanced = [
        p
        for p in POINTS[:-1]
        if (totals["oracle_" + p, 0, True]["delivered"] - totals["oracle_dock", 0, True]["delivered"]) / (3 * n)
        >= 0.10
    ]
    save(
        "geometry.json",
        {"n": n, "wrong_n": 3 * n, "two_tick_dock": two, "advanced": advanced, "counts": table, "weighted": mixed},
    )
    print("Geometry", n, two, advanced, flush=True)  # noqa: T201


if __name__ == "__main__":
    run()
