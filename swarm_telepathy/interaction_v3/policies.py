"""Evaluate the locked grid policies with common disturbances and byte-level wire logs."""

import argparse
import json
import math
from collections import Counter, defaultdict

from swarm_telepathy.delivery_data import _closed_grid
from swarm_telepathy.delivery_env import STATIONS, distances_to
from swarm_telepathy.recovery_pair.controller import wire
from swarm_telepathy.recovery_pair.survey import Map

from .common import RESULT, key, rows, save, save_rows
from .geometry import route
from .native_hooks import marker_flip

NOISE = ("clean", "absent", "present", "combined")
BASE = "dock_timestamp"


class Mission:
    def __init__(self, c, obs):
        self.c, self.obs, self.g = c, obs, Map(c)
        m, cfg = c["map_row"], c["settings"]
        self.root = tuple(m["start"])
        self.grid = _closed_grid(m["prior"], m["update"]) if cfg["changed"] else m["prior"]
        self.fields = {b["bay"]: distances_to(self.grid, b["cell"]) for b in cfg["bays"].values()}
        self.paths = {dock: route(self.grid, self.root, field) for dock, field in self.fields.items()}
        self.initial = {}
        for i, (acq, val) in enumerate(obs["packets"]):
            wire(self.initial, 45 + i, "bearing", val, acq)
        wire(self.initial, 47, "dispatch", obs["first"])
        self.prefix = key(c["case_id"], self.initial, obs["dispatch_prompt_hash"], obs["dispatch"][0])

    def trial(self, arm, noise, threshold=0, *, trajectory=None):
        obs, g = self.obs, self.g
        first = goal = obs["first"]
        here = self.root
        rad = {"wire": list(self.initial["wire"])}
        basebytes = sum(p["bytes"] for p in rad["wire"])
        count = 0
        events = []
        tick = 48
        moves = 0
        rejected = []
        visits = Counter()

        def move(path):
            nonlocal tick, moves, here
            needed = len(path) - 1
            allowed = min(needed, g.budget - moves, (g.deadline - tick) // 30)
            if trajectory is not None:
                trajectory.extend((tick + 30 * j, *path[j]) for j in range(1, allowed + 1))
            tick += 30 * allowed
            moves += allowed
            here = path[allowed]
            if allowed < needed and moves < g.budget:
                tick = g.deadline
            return allowed == needed

        def exchange(point, mode):
            nonlocal tick, count
            count += 1
            check = obs["checks"].get(point)
            if check is None and tick + 3 <= g.deadline:
                raise RuntimeError(("missing measurement", point, tick, obs["case"]))
            if check:
                assert check["tick"] == tick
            # A partial exchange can terminate before an answer is available.
            for k, value in (
                ("recheck", first),
                ("bearing", check["bearing"] if check else None),
                (
                    "reply",
                    (
                        first
                        if mode == "resend"
                        else STATIONS[max(range(4), key=check["response"][0].__getitem__)]
                        if mode == "dock_frozen"
                        else check["rule"]
                    )
                    if check
                    else None,
                ),
            ):
                if tick >= g.deadline:
                    return None
                if value is None:
                    # Only possible for a partial fresh scout turn; caller must supply that observation.
                    raise RuntimeError(("partial sample unavailable", point, obs["case"], tick))
                wire(rad, tick, k, value)
                tick += 1
            return rad["wire"][-1]["value"]

        def finish(reason):
            total = sum(pkt["bytes"] for pkt in rad["wire"])
            return {
                "case": obs["case"],
                "kind": obs["kind"],
                "arm": arm,
                "noise": noise,
                "prefix": self.prefix,
                "delivered": reason == "settled",
                "reason": reason,
                "tick": tick,
                "moves": moves,
                "requests": count,
                "unnecessary": count * int(first == g.target),
                "wire_bytes": total,
                "extra_bytes": total - basebytes,
                "visits": events,
                "wire": rad["wire"],
            }

        if "_" in arm and arm.split("_")[0] in ("always", "confidence"):
            style, point = arm.split("_")
            fire = style == "always" or max(obs["dispatch"][0]) < threshold
            if fire:
                prefix = self.paths[first]
                length = (len(prefix) - 1) // 2 if point == "midpoint" else 0
                if not move(prefix[: length + 1]):
                    return finish("enroute deadline or move budget")
                goal = exchange(point, "timestamp")
                if goal is None:
                    return finish("deadline during exchange")
        while goal:
            path = route(self.grid, here, self.fields[goal])
            if not move(path):
                return finish("enroute deadline or move budget")
            if tick + 9 > g.deadline:
                tick = g.deadline
                return finish("deadline during inspection")
            tick += 9
            actual = goal == g.target
            kind = "absent" if actual else "present"
            visits[goal] += 1
            flip = noise in (kind, "combined") and marker_flip(obs["case"], goal, visits[goal], kind)
            detected = bool(actual) ^ flip
            events.append({"dock": goal, "tick": tick, "truth": actual, "detected": detected, "ordinal": visits[goal]})
            if detected:
                if tick + 105 > g.deadline:
                    tick = g.deadline
                    return finish("settlement deadline")
                tick += 105
                return finish("settled" if actual else "wrong-dock release")
            rejected.append(goal)
            if arm == "oneway":
                return finish("one-way rejection")
            answer = None
            if not count and len(rejected) == 1 and arm in (BASE, "dock_frozen", "resend"):
                answer = exchange("dock", arm)
                if answer is None:
                    return finish("deadline during exchange")
            remaining = set(g.names) - set(rejected)
            goal = (
                answer if answer in remaining else g.choose(goal, remaining, tick, g.deadline) if remaining else None
            )
        return finish("search exhausted")


def load_missions(split):
    cases = rows(split + "-roster.jsonl.gz")
    obs = rows(split + "-adapted.jsonl.gz")
    result = []
    for c, r in zip(cases, obs, strict=True):
        assert c["case_id"] == r["case"]
        result.append(Mission(c, r))
    return result


def calibrate():
    missions = load_missions("calibration")
    advanced = json.loads((RESULT / "geometry.json").read_bytes())["advanced"]
    all_scores = {}
    chosen = {}
    for point in advanced:
        off = [m.trial("confidence_" + point, "combined", 0) for m in missions]
        on = [m.trial("confidence_" + point, "combined", 1.01) for m in missions]
        scores = []
        for i in range(102):
            subset = [
                a if max(m.obs["dispatch"][0]) < i / 100 else b for m, a, b in zip(missions, on, off, strict=True)
            ]
            scores.append(
                {
                    "threshold": i / 100,
                    "deliveries": sum(r["delivered"] for r in subset),
                    "requests": sum(r["requests"] for r in subset),
                }
            )
        chosen[point] = min(scores, key=lambda r: (-r["deliveries"], r["requests"], r["threshold"]))["threshold"]
        all_scores[point] = scores
    save("thresholds.json", {"n": len(missions), "selected": chosen, "sweep": all_scores})
    print("Frozen calibration thresholds", chosen, flush=True)  # noqa: T201


def paired(gains, losses):
    n = gains + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)


def evaluate():
    thresholds = json.loads((RESULT / "thresholds.json").read_bytes())["selected"]
    missions = load_missions("stage2")
    policies = ["oneway", BASE, "dock_frozen", "solo", "resend"] + [
        kind + "_" + point for point in thresholds for kind in ("always", "confidence")
    ]
    panel = []
    for m in missions:
        for noise in NOISE:
            control = m.trial(BASE, noise)
            for arm in policies:
                trial = m.trial(arm, noise, thresholds.get(arm.split("_")[-1], 0))
                assert trial["wire"][:3] == control["wire"][:3] and trial["prefix"] == control["prefix"]
                trial.update(
                    lost=int(control["delivered"] and not trial["delivered"]),
                    gained=int(trial["delivered"] and not control["delivered"]),
                )
                panel.append(trial)
    save_rows("stage2-paired-traces.jsonl.gz", panel)
    summary = defaultdict(Counter)
    for r in panel:
        for kind in ("all", r["kind"]):
            cnt = summary[kind, r["noise"], r["arm"]]
            cnt["n"] += 1
            for key_ in (
                "delivered",
                "tick",
                "moves",
                "requests",
                "unnecessary",
                "wire_bytes",
                "extra_bytes",
                "lost",
                "gained",
            ):
                cnt[key_] += r[key_]
    table = [
        dict(kind=k, noise=n, arm=a, p_exact=paired(c["gained"], c["lost"]), **c)
        for (k, n, a), c in sorted(summary.items())
    ]
    winner = min(
        [r for r in table if r["kind"] == "all" and r["noise"] == "combined"],
        key=lambda r: (-r["delivered"], r["wire_bytes"], r["arm"]),
    )
    save("stage2-summary.json", {"winner": winner, "table": table})
    print("Selected native arm", winner, flush=True)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["calibrate", "evaluate"])
    calibrate() if parser.parse_args().step == "calibrate" else evaluate()
