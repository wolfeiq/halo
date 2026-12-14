"""Cross-check every grid delivery with the grid environment and archived one-cell route controller."""

import argparse
import gzip
import json
import runpy

from swarm_telepathy.delivery_env import DeliveryEnv
from swarm_telepathy.unaided_registration import encoded, write_once

from .control_grid import ARMS, JOBS, choose, model_grid, native_case, panel
from .controller import search
from .replay import read, rows
from .survey import CACHE, RESULT


def episode(row, radio, arm, prepare_turn, learned_moves):
    sim = DeliveryEnv(row["map_row"], row["settings"], prompt_version="v1")
    destination = radio["first"]
    # Model role turns and their prompts are in the paired radio receipt.
    sim.step(dict(radio["initial"])[max(t for t, _ in radio["initial"])])
    sim.step(destination)
    sim.tick = 48
    registry = {v["bay"]: v["cell"] for v in row["settings"]["bays"].values()}
    visited = [sim.cell]
    rejected = []
    actions = []
    events = []
    while sim.tick < sim.deadline:
        if sim.cell != tuple(registry[destination]):
            if sim.done:
                break
            obs = sim.observe()
            turn = prepare_turn("carrier", obs["messages"], visited, {})
            allowed = turn["allowed_actions"]
            action = (
                choose("carrier", turn["messages"], allowed)[0] if learned_moves and len(allowed) > 1 else allowed[0]
            )
            tick = sim.tick
            sim.step(action)
            actions.append([tick, action, *sim.cell])
            visited.append(sim.cell)
            if sim.cell != tuple(registry[destination]):
                continue
            # The stock grid auto-terminates on dock entry. Keep the actual grid
            # step, then apply the registered inspection and recovery at entry.
            sim.tick = min(tick + 30, sim.deadline)
        sim.tick += 9
        if sim.tick > sim.deadline:
            break
        events.append([sim.tick, "inspect", destination])
        if destination == radio["target"]:
            settled = sim.tick + 105
            if settled <= sim.deadline:
                events.append([settled, "settled", destination])
                return dict(delivered=True, actions=actions, events=events)
            break
        if arm == "oneway" or sim.moves >= sim.move_budget:
            break
        rejected.append(destination)
        answer = None
        if len(rejected) == 1 and arm != "search":
            if radio["reached"]:
                assert radio["fresh"][0] == sim.tick + 1
                events.append([sim.tick, "request", destination])
                sim.tick += 12 if arm == "drop" else 3
                answer = {"recheck": radio["learned"], "timestamp": radio["rule"], "resend": radio["first"]}.get(arm)
                events.append([sim.tick, "timeout" if arm == "drop" else "reply", answer])
        if sim.tick >= sim.deadline:
            break
        if answer in registry and answer not in rejected:
            destination = answer
        else:
            destination = search(sim._grid, sim.cell, registry, rejected, sim.tick, sim.deadline)[0]
        if destination is None:
            break
        sim._station = destination
        sim.done = False
        sim.success = False
        sim.reason = None
    return dict(delivered=False, actions=actions, events=events)


def main(tooling):
    source = CACHE / "native/ordinary/oneway/native_carrier.py"
    prepare = runpy.run_path(str(source), run_name="swarm_telepathy.archived_native_carrier")["prepare_turn"]
    if tooling:
        cases = []
        seen = []
        for kind, arms in JOBS.items():
            c = read(CACHE / "native" / kind / arms[0] / "cases.json")[0]
            assert c == native_case(kind)
            r = model_grid(c, kind, 1)
            seen.append(r)
            cases.append((c, r, arms))
        write_once(RESULT / "tooling-grid-native-order.json", encoded(seen))
        sub = "tooling"
    else:
        stored = rows(RESULT / "grid-traces.jsonl")
        cases = [(c, r, ARMS) for (_, c, _), r in zip(panel(), stored, strict=True)]
        sub = "panel"
    with gzip.open(RESULT / f"grid-{sub}-steps.jsonl.gz", "wt", encoding="utf-8") as out:
        count = 0
        for c, r, arms in cases:
            assert c["case_id"] == r["case"]
            for arm in arms:
                e = episode(c, r, arm, prepare, tooling)
                assert e["delivered"] == r["runs"][arm], (c["case_id"], r["kind"], arm, e, r)
                out.write(json.dumps(dict(case=r["case"], kind=r["kind"], arm=arm, **e), separators=(",", ":")) + "\n")
                count += 1
    print("Validated step-by-step grid rollouts", sub, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tooling", action="store_true")
    a = p.parse_args()
    main(a.tooling)
