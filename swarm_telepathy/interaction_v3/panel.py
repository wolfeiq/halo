"""Generate and score only role-visible prompts on the registered panels."""

import itertools
import re

from swarm_telepathy.delivery_env import COMPASS, STATIONS, DeliveryEnv
from swarm_telepathy.recovery_pair.control_grid import SYSTEM
from swarm_telepathy.recovery_pair.signals import noise, radio_text
from swarm_telepathy.recovery_pair.survey import Map

from .common import key, rows, save_rows
from .geometry import POINTS

CHART = re.compile(r"((?:(?:AHEAD|RIGHT|BEHIND|LEFT)=(?:AMBER|COBALT|JADE|IVORY)(?:; )?){4})")


def permute(text):
    system, user = text
    (chart,) = CHART.findall(user)
    parts = chart.split("; ")
    assert len(set(parts)) == 4
    return [(system, user.replace(chart, "; ".join(p))) for p in itertools.permutations(parts)]


def scout(case, tick, retake):
    sim = DeliveryEnv(case["map_row"], case["settings"], prompt_version="v3")
    system, user = [m["content"] for m in sim.observe()["messages"]]
    err = noise(case["seed"], None if retake else case["sign"]) if case["kind"] == "conflict" else 0
    user = user.replace("tick 45", f"tick {tick}")
    return system, re.sub(
        r"cluster is ([-+\d.]+) degrees",
        lambda m: f"cluster is {((float(m[1]) + err + 180) % 360) - 180:+.1f} degrees",
        user,
    )


def initial(case, bearing):
    cfg = case["settings"]
    stale = (0, COMPASS[cfg["first_dir"]])
    if case["kind"] == "stale":
        packets = [stale, stale]
    else:
        packets = [stale, (45, bearing)] if case["seed"] % 3 == 0 else [(45, bearing), stale]
    if case["kind"] == "ordinary":
        sim = DeliveryEnv(case["map_row"], cfg, prompt_version="v3")
        sim.step(bearing)
        prompt = tuple(m["content"] for m in sim.observe()["messages"])
    else:
        prompt = (SYSTEM, radio_text(cfg, packets))
    return packets, prompt


def predicted(menu, p):
    return menu[p.index(max(p))]


def panel(rt, split):
    cases = list(rows(split + "-roster.jsonl.gz"))
    models = ("adapted", "original", "timestamp") if split == "stage1" else ("adapted",)
    scouts = [(i, scout(c, 45, False)) for i, c in enumerate(cases) if c["kind"] != "stale"]
    pred = {
        i: predicted(COMPASS, p)
        for (i, _), p in zip(scouts, rt.score("adapted", "scout", [s for _, s in scouts]), strict=True)
    }
    observations = [initial(c, pred.get(i)) for i, c in enumerate(cases)]
    if split == "stage1":
        # The ordinary v2 renderer internally iterates compass order. Anchor the
        # permutation study to the entries as serialized in its canonical roster.
        for i, (case, (packets, (system, user))) in enumerate(zip(cases, observations, strict=True)):
            (registered_chart,) = CHART.findall(radio_text(case["settings"], packets))
            (rendered_chart,) = CHART.findall(user)
            assert set(registered_chart.split("; ")) == set(rendered_chart.split("; "))
            observations[i] = (packets, (system, user.replace(rendered_chart, registered_chart)))
    for model in models:
        results = []
        first_probs = []
        for start in range(0, len(cases), 64):
            block = observations[start : start + 64]
            if model == "timestamp":
                for i, (pk, _) in enumerate(block, start):
                    dock = cases[i]["settings"]["bays"][max(pk, key=lambda x: x[0])[1]]["bay"]
                    first_probs.append([[float(x == dock) for x in STATIONS]] * 24)
            else:
                prompts = [p for _, msg in block for p in (permute(msg) if split == "stage1" else [msg])]
                values = rt.score(model, "explorer", prompts)
                width = len(prompts) // len(block)
                first_probs.extend(values[i : i + width] for i in range(0, len(values), width))
        requests = []
        for i, (c, (pk, msg), probs) in enumerate(zip(cases, observations, first_probs, strict=True)):
            first = predicted(STATIONS, probs[0])
            g = Map(c)
            length = g.d["start", first]
            result = {
                "case": c["case_id"],
                "kind": c["kind"],
                "model": model,
                "target": g.target,
                "deadline": g.deadline,
                "packets": pk,
                "first": first,
                "dispatch": probs,
                "dispatch_prompt_hash": key(model, "explorer", msg),
                "checks": {},
            }
            results.append(result)
            for point in ("dock",) if split == "stage1" else POINTS:
                if split == "stage1" and first == g.target:
                    continue
                moves = {"departure": 0, "midpoint": length // 2, "dock": length}[point]
                tick = 48 + 30 * moves + 9 * (point == "dock")
                if moves > g.budget or tick + 3 > g.deadline:
                    continue
                requests.append((i, point, tick, scout(c, tick + 1, True)))
        sc = rt.score("adapted", "scout", [r[3] for r in requests])
        to_score = []
        for (i, point, tick, _), prob in zip(requests, sc, strict=True):
            c, res = cases[i], results[i]
            bearing = predicted(COMPASS, prob)
            cfg = c["settings"]
            pk = [*res["packets"], (tick + 1, bearing)]
            rule = cfg["bays"][bearing]["bay"]
            record = {"tick": tick, "bearing": bearing, "rule": rule}
            res["checks"][point] = record
            if point == "dock":
                msg = (SYSTEM, radio_text(cfg, pk, res["first"]))
                record["prompt_hash"] = key(model, "explorer", msg)
                if model == "timestamp":
                    record["response"] = [[float(s == rule) for s in STATIONS]] * 24
                else:
                    to_score.append((record, msg))
        for start in range(0, len(to_score), 64):
            block = to_score[start : start + 64]
            expanded = [p for _, m in block for p in (permute(m) if split == "stage1" else [m])]
            vals = rt.score(model, "explorer", expanded)
            width = len(expanded) // len(block)
            for j, (rec, _) in enumerate(block):
                rec["response"] = vals[j * width : (j + 1) * width]
        save_rows(split + "-" + model + ".jsonl.gz", results)
        print("Saved", split, model, len(results), flush=True)  # noqa: T201


if __name__ == "__main__":
    import sys

    from .inference import Runtime

    rt = Runtime()
    for split in sys.argv[1:]:
        if split == "stage3":
            from .regimes import inference

            inference(rt)
        else:
            panel(rt, split)
