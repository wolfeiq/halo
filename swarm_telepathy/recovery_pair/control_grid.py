"""Matched grid tooling panel for delayed evidence, conflicting bearings and lost replies."""

import argparse
import copy
import hashlib
import json
import re
import urllib.request

from swarm_telepathy.delivery_env import COMPASS, STATIONS, DeliveryEnv
from swarm_telepathy.unaided_registration import encoded, write_once

from .prepare import layout
from .signals import noise, radio_text
from .survey import CACHE, REPO, RESULT, Map

POLICY = "4f9cc27344400f286fa2b6649e75aa1934c86feff67defef21f9764f9bb0e063"
ARMS = ("oneway", "search", "resend", "timestamp", "recheck", "drop")
JOBS = {
    "ordinary": ("oneway", "recheck"),
    "stale": ("search", "resend", "timestamp", "recheck", "drop"),
    "conflict": ("resend", "timestamp", "recheck"),
    "long": ("search", "drop"),
}
SYSTEM = "You operate the explorer radio relay. Reply with exactly one receiving station name: AMBER, COBALT, JADE, or IVORY."


def native_case(kind):
    c = layout()
    # Two predeclared variants of the previous tooling map. Each has a new
    # walkable border connected to the western or eastern public aisle.
    east = kind in {"conflict", "long"}
    grid = c["map_row"]["prior"]
    r = 4 if east else 3
    col = 8 if east else 0
    grid[r] = grid[r][:col] + "." + grid[r][col + 1 :]
    cfg = c["settings"]
    cfg["wall_heights_m"].pop(f"{r},{col}")
    cfg["first_dir"] = 3
    cfg["deadline_step"] = 825 if kind == "long" else 405
    seed = 642122227 if east else 642122224
    cid = "delivery-" + str(seed)
    c.update(case_id=cid, geometry_id=cid, seed=seed)
    cfg.update(geometry_id=cid, seed=seed)
    c["map_row"]["map_id"] = cid
    return c


def panel():
    rows = [json.loads(l) for l in (REPO / ".cache/unaided-navigation-v1/open/K6-dev.jsonl").read_bytes().splitlines()]

    def order(row):
        return hashlib.sha256(("recovery-controls-v2/" + row["case_id"]).encode()).hexdigest()

    pools = {}
    for row in sorted(rows, key=order):
        cfg = row["settings"]
        pools.setdefault((cfg["bays"][COMPASS[cfg["target_direction"]]]["bay"], cfg["changed"]), []).append(row)
    result = []
    for kind, n in (("ordinary", 192), ("stale", 48), ("conflict", 48)):
        for key in sorted(pools):
            for i in range(n // 8):
                result.append((kind, pools[key].pop(0), 1 if i % 2 == 0 else -1))
    return result


def choose(role, messages, allowed):
    b = json.dumps(dict(role=role, messages=messages, allowed_actions=list(allowed))).encode()
    q = urllib.request.Request("http://127.0.0.1:18637/choose", data=b, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=240) as r:
        v = json.load(r)
    assert v["policy_sha256"] == POLICY and v["action"] in allowed
    return v["action"], v["prompt_sha256"]


def model_grid(row, kind, sign):
    cfg = row["settings"]
    sim = DeliveryEnv(row["map_row"], cfg, prompt_version="v3")
    measured = sim.observe()["messages"]
    prompts = []

    def scout(t, error):
        msg = copy.deepcopy(measured)
        s = msg[-1]["content"].replace("tick 45", f"tick {t}")
        pattern = r"cluster is ([+\-\d.]+) degrees"
        s = re.sub(pattern, lambda m: f"cluster is {((float(m[1]) + error + 180) % 360) - 180:+.1f} degrees", s)
        msg[-1]["content"] = s
        a, h = choose("scout", msg, COMPASS)
        prompts.append([t, "scout", a, h])
        return a

    stale = (0, COMPASS[cfg["first_dir"]])
    if kind in {"stale", "long"}:
        initial = [stale, stale]
    else:
        bearing = scout(45, noise(row["seed"], sign) if kind == "conflict" else 0)
        sim.step(bearing)
        initial = [stale, (45, bearing)] if row["seed"] % 3 == 0 else [(45, bearing), stale]

    def explorer(packets, rej=None):
        text = radio_text(cfg, packets, rej)
        if kind == "ordinary" and not rej:
            messages = sim.observe()["messages"]
        else:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        a, h = choose("explorer", messages, STATIONS)
        prompts.append([None, "explorer", a, h])
        return a

    first = explorer(initial)
    g = Map(row)
    oracle, _, inspects, _ = g.trial(first, g.deadline, "oracle")
    reached = bool(inspects) and first != g.target and inspects[0] + 3 < g.deadline
    later = None
    learned = None
    rule = None
    if reached:
        tick = inspects[0] + 1
        later = (tick, scout(tick, noise(row["seed"], None) if kind == "conflict" else 0))
        packets = [*initial, later]
        learned = explorer(packets, first)
        rule = cfg["bays"][max(packets, key=lambda x: x[0])[1]]["bay"]
    runs = {}
    for arm in ARMS:
        if arm == "oneway" and first != g.target:
            runs[arm] = False
        else:
            answer = {"resend": first, "timestamp": rule, "recheck": learned}.get(arm)
            # request, sampled report, reply; lost reply forces 12 ticks from request
            cost = 12 if arm == "drop" else 3
            runs[arm] = g.trial(first, g.deadline, arm, answer, cost)[0]
    return dict(
        case=row["case_id"],
        kind=kind,
        sign=sign,
        deadline=g.deadline,
        target=g.target,
        first=first,
        initial=initial,
        fresh=later,
        rule=rule,
        learned=learned,
        reached=reached,
        oracle=oracle,
        runs=runs,
        prompts=prompts,
    )


def register():
    roster = [dict(kind=k, id=r["case_id"], sign=s, deadline=r["settings"]["deadline_step"]) for k, r, s in panel()]
    data = dict(
        grid=roster,
        native={k: dict(case=native_case(k), arms=a) for k, a in JOBS.items()},
        protocol="engineering, post-rejection fresh acquisition; stale cached tick-0 repeated before first dispatch; conflict first azimuth +/-60 deg. Second sample seeded uniform +/-10 deg only under conflict. Reserve 3 ticks for every live reply, 12 for a lost one. One request then common search fallback. Ordinary uses the stock two reports. No fitting. Compare whole panels.",
        grid_proxy="Live frozen scout/explorer, shortest paths, 30 ticks per move, 9 per inspection, 105 for delivery, first departure 48. Map-only oracle has a two-tick immediate correct reply.",
        scope="Development-only engineering panel drawn from archived open K6-dev. Separate from preregistered confirmation and full S/N recipes.",
    )
    write_once(RESULT / "controls-registration.json", encoded(data))
    print(
        "Registered",
        len(roster),
        "grid cases and",
        sum(map(len, JOBS.values())),
        "native cases per engine",
        flush=True,
    )


def evaluate():
    register()
    cache = CACHE / "grid"
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    # Tooling cases first so native execution always follows its matched grid check.
    for kind, row, sign in [*((k, native_case(k), 1) for k in JOBS), *panel()]:
        p = cache / (kind + "-" + row["case_id"] + ".json")
        if not p.exists():
            write_once(p, encoded(model_grid(row, kind, sign)))
        records.append(json.loads(p.read_bytes()))
        if len(records) == len(JOBS):
            write_once(RESULT / "tooling-grid.json", encoded(records))
        if len(records) % 24 == 0:
            print("Grid complete", len(records), flush=True)
    write_once(RESULT / "grid-traces.jsonl", b"".join(encoded(row) for row in records[len(JOBS) :]))
    for kind in ("ordinary", "stale", "conflict"):
        rows = [r for r in records[len(JOBS) :] if r["kind"] == kind]
        print(kind, len(rows), {a: sum(r["runs"][a] for r in rows) for a in ARMS}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--register", action="store_true")
    if p.parse_args().register:
        register()
    else:
        evaluate()
