"""Allocate cluster-private layouts from open sources and protected digest indexes."""

import itertools
import json
import tarfile
from collections import Counter
from itertools import islice

from swarm_telepathy.delivery_data import _closed_grid, case_candidates, grid_footprint
from swarm_telepathy.delivery_env import COMPASS, STATIONS, distances_to
from swarm_telepathy.interaction_v3.roster import open_alcove, span
from swarm_telepathy.recovery_pair.control_grid import native_case
from swarm_telepathy.recovery_pair.prepare import layout
from swarm_telepathy.recovery_pair.survey import Map, sources
from swarm_telepathy.unaided_registration import checked, digest, variants

from .common import CLUSTERS, OUT, ROOT, V3, P, key, lines, readrows, rng, shard, write


def old():
    reg = json.loads((OUT.parent / "native-development-f01273d7/blind-cf0s3/preregistration.json").read_bytes())[
        "exclusions"
    ]
    inv = json.loads(
        checked(
            ROOT / ".cache/native-dev/joint-preparation-f01273d7/procedural-exclusions.json",
            reg["historical_inventory_sha256"],
        )
    )
    flat, seeds, native, bare = set(inv["footprints"]), set(inv["seeds"]), set(), set()
    with tarfile.open(ROOT / "swarm_telepathy/archive/packages/hard-delivery-v4.tar.gz") as a:
        data = a.extractfile("handoff-v4/gazebo/protected-footprints.json").read()
        assert digest(data) == reg["protected_native_sha256"]
        native.update(x for row in json.loads(data) for x in row["footprints"])
    for case in (layout(), native_case("ordinary"), native_case("conflict")):
        a, b = variants(case)
        flat.update(a)
        native.update(b)
    for _, cases in sources():
        for case in cases:
            assert case.get("split") not in ("blind", "test")
            m = case["map_row"]
            grid = m["prior"]
            bare.update(grid_footprint(g) for g in (grid, _closed_grid(grid, m["update"])))
            if span(grid) >= 8:
                a, b = variants(case)
                flat.update(a)
                native.update(b)
    for name in ("stage1", "calibration", "stage2", "stage3_train", "stage3_test", "gazebo", "isaac"):
        for c in readrows(V3 / (name + "-roster.jsonl.gz")):
            flat.update(c["footprints"])
            native.update(c["native_footprints"])
            seeds.add(c["seed"])
            m = c["map_row"]
            g = [row if i in range(1, 8) else "#" * 9 for i, row in enumerate(m["prior"])]
            g = ["#" + row[1:8] + "#" for row in g]
            bare.update(grid_footprint(v) for v in (g, _closed_grid(g, m["update"])))
    return flat, native, seeds, bare


def choices(c, category):
    own = set(P["cells"]["training"][c])
    held = set(P["cells"]["held_from_all_training_and_validation"])
    return sorted(own if category == "seen" else held if category == "unseen" else set(range(54)) - own - held)


def run():
    flat, native, seeds, bare = old()
    start = [len(s) for s in (flat, native, bare)]
    slacks = []
    for line in (ROOT / ".cache/unaided-navigation-v1/open/K6-dev.jsonl").read_bytes().splitlines():
        m = Map(json.loads(line))
        slacks.append(m.deadline - (162 + 30 * m.d["start", m.target]))
    schedules = [
        (c, split, groups)
        for c in CLUSTERS
        for split, groups in (
            ("train", {"seen": 512}),
            ("val", {"seen": 64, "other": 64}),
            ("test", {"seen": 88, "other": 88, "unseen": 80}),
            ("delivery", {"seen": 88, "other": 88, "unseen": 80}),
        )
    ]
    schedules += [(e, "native", {"other": 2, "unseen": 2, "ordinary": 2}) for e in ("gazebo", "isaac")]
    manifest = []
    for who, split, groups in schedules:
        result = []
        for group, n in groups.items():
            c = who if who in CLUSTERS else "D"
            available = choices(c, group) if group != "ordinary" else [0]
            cellseq = []
            while len(cellseq) < n:
                batch = available.copy()
                rng("trust-v1/cells", who, split, group, len(cellseq)).shuffle(batch)
                cellseq.extend(batch)
            combinations = list(itertools.product(STATIONS, (False, True)))
            assignments = (combinations * ((n + 7) // 8))[:n]
            if n == 2:
                assignments = [(STATIONS[0], False), (STATIONS[1], True)]
            rng("trust-v1/gates", who, split, group).shuffle(assignments)
            directions = (list(range(4)) * ((n + 3) // 4))[:n]
            rng("trust-v1/truth", who, split, group).shuffle(directions)
            for slot, (cell, (target, closed), direction) in enumerate(
                zip(cellseq[:n], assignments, directions, strict=True)
            ):
                for attempt in range(2000):
                    seed = int(key("trust-v1/layout", who, split, group, slot, attempt)[:13], 16)
                    if seed in seeds:
                        continue
                    for case in islice(
                        case_candidates("train" if split == "train" else "development", direction, seed=seed), 8
                    ):
                        m = case["map_row"]
                        raw = m["prior"].copy()
                        bi = {grid_footprint(g) for g in (raw, _closed_grid(raw, m["update"]))}
                        if len(bi) != 2 or not bare.isdisjoint(bi) or not open_alcove(case):
                            continue
                        a, b = variants(case)
                        if len(set(a)) != 2 or len(set(b)) != 2 or not flat.isdisjoint(a) or not native.isdisjoint(b):
                            continue
                        floor = _closed_grid(m["prior"], m["update"]) if closed else m["prior"]
                        border = next(
                            (i, j)
                            for i in range(9)
                            for j in range(9)
                            if (i not in range(1, 8) or j not in range(1, 8)) and floor[i][j] == "."
                        )
                        if border not in distances_to(floor, m["start"]):
                            continue
                        break
                    else:
                        continue
                    break
                else:
                    raise RuntimeError("No compatible new layout")
                bare.update(bi)
                flat.update(a)
                native.update(b)
                seeds.add(seed)
                cfg = case["settings"]
                cfg["changed"] = closed
                actual = cfg["bays"][COMPASS[cfg["target_direction"]]]["bay"]
                for bay in cfg["bays"].values():
                    bay["bay"] = {actual: target, target: actual}.get(bay["bay"], bay["bay"])
                g = Map(case)
                cfg["deadline_step"] = 162 + 30 * g.d["start", target] + slacks[seed % len(slacks)]
                if split == "native":
                    rr = rng("trust-v1/geometry", seed)
                    cfg.update(
                        geometry_id=case["case_id"],
                        anchor=[4, 4],
                        scout_heading=(cfg["base_heading"] + cfg["turn_clockwise_quarters"]) % 4,
                        beacon_center_z_m=round(rr.uniform(1.40, 1.87), 3),
                        gate_state="CLOSED" if closed else "OPEN",
                        wall_heights_m={
                            f"{i},{j}": round(rr.uniform(0.69, 1.09), 3)
                            for i, row in enumerate(m["prior"])
                            for j, ch in enumerate(row)
                            if ch == "#"
                        },
                    )
                case.update(cluster=c, split_name=split, stratum=group, cell=cell, slot=slot, kind=group)
                result.append(case)
                manifest.append(
                    {
                        "owner": who,
                        "split": split,
                        "stratum": group,
                        "slot": slot,
                        "case": case["case_id"],
                        "cell": cell,
                        "full": a,
                        "native": b,
                        "interior": sorted(bi),
                    }
                )
            if n % 8 == 0:
                assert set(Counter(assignments).values()) == {n // 8}
        lines(shard(who, split), result)
        print("Committed local roster", who, split, len(result), flush=True)  # noqa: T201
    assert len(manifest) == 4620
    lines(OUT / "footprint-commitments.jsonl.gz", manifest)
    write(
        OUT / "footprint-audit.json",
        {
            "cases": len(manifest),
            "initial_index_sizes": start,
            "distinct_new_hashes": [len(x) - s for x, s in zip((flat, native, bare), start, strict=True)],
            "sealed_files_opened": 0,
            "new_minimum_span": 8,
            "protected_maximum_span": 7,
        },
    )


if __name__ == "__main__":
    run()
