"""Generate and audit open rosters without reading sealed roster contents."""

import json
import random
import tarfile
from collections import Counter
from itertools import islice

from swarm_telepathy.delivery_data import _closed_grid, case_candidates
from swarm_telepathy.delivery_env import COMPASS, STATIONS
from swarm_telepathy.recovery_pair.control_grid import native_case
from swarm_telepathy.recovery_pair.prepare import layout
from swarm_telepathy.recovery_pair.survey import Map
from swarm_telepathy.unaided_registration import checked, digest, encoded, variants

from .common import KINDS, PROTOCOL, REPO, key, save, save_rows


def span(grid):
    cells = [(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "."]
    return max(max(col) - min(col) + 1 for col in zip(*cells, strict=True))


def open_alcove(case):
    m = case["map_row"]
    grid = m["prior"]
    for i in range(1, 8):
        for r, c, nr, nc in ((0, i, 1, i), (8, i, 7, i), (i, 0, i, 1), (i, 8, i, 7)):
            if grid[nr][nc] != "." or [nr, nc] == m["update"]:
                continue
            changed = list(grid)
            changed[r] = grid[r][:c] + "." + grid[r][c + 1 :]
            if min(span(g) for g in (changed, _closed_grid(changed, m["update"]))) >= 8:
                m["prior"] = changed
                return True
    return False


def run():
    old = REPO / "swarm_telepathy/results/native-development-f01273d7/blind-cf0s3/preregistration.json"
    hashes = json.loads(old.read_bytes())["exclusions"]
    joint = REPO / ".cache/native-dev/joint-preparation-f01273d7/procedural-exclusions.json"
    historical = json.loads(checked(joint, hashes["historical_inventory_sha256"]))
    seen, native, seeds = set(historical["footprints"]), set(), set(historical["seeds"])
    with tarfile.open(REPO / "swarm_telepathy/archive/packages/hard-delivery-v4.tar.gz") as arc:
        data = arc.extractfile("handoff-v4/gazebo/protected-footprints.json").read()
        assert digest(data) == hashes["protected_native_sha256"]
        native.update(h for row in json.loads(data) for h in row["footprints"])
    # All old procedural rows are 9x9 with an all-wall border, hence span <= 7
    # even after translation/rotation/reflection. Register the nonstandard v1/v2 fixtures explicitly.
    for case in (layout(), native_case("ordinary"), native_case("conflict")):
        p, o = variants(case)
        seen.update(p)
        native.update(o)
    old_sizes = [len(seen), len(native)]
    k6 = REPO / ".cache/unaided-navigation-v1/open/K6-dev.jsonl"
    slack = []
    for line in k6.read_bytes().splitlines():
        g = Map(json.loads(line))
        slack.append(g.deadline - (162 + 30 * g.d["start", g.target]))
    populations = PROTOCOL["population"]
    panels = [(s, list(zip(KINDS, populations[s], strict=True))) for s in ("stage1", "calibration", "stage2")]
    panels += [(s, list(zip("ABCD", populations[s], strict=True))) for s in ("stage3_train", "stage3_test")]
    panels += [(s, list(zip(KINDS, populations["native_each"], strict=True))) for s in ("gazebo", "isaac")]
    audit = {}
    manifest = []
    for split, groups in panels:
        rows = []
        for k, (kind, n) in enumerate(groups):
            group = []
            for slot in range(n):
                for attempt in range(2000):
                    seed = int(key("interaction-v3/layout", split, kind, slot, attempt)[:13], 16)
                    if seed in seeds:
                        continue
                    for case in islice(
                        case_candidates(
                            "train" if split == "stage3_train" else "development", slot + k * 2, seed=seed
                        ),
                        8,
                    ):
                        if not open_alcove(case):
                            continue
                        p, o = variants(case)
                        if len(set(p)) == 2 and len(set(o)) == 2 and seen.isdisjoint(p) and native.isdisjoint(o):
                            break
                    else:
                        continue
                    break
                else:
                    raise RuntimeError("No unique footprint")
                seen.update(p)
                native.update(o)
                seeds.add(seed)
                cfg, m = case["settings"], case["map_row"]
                cfg["changed"] = bool((slot // 4 + slot % 2) % 2) if n > 2 else bool(slot)
                actual = cfg["bays"][COMPASS[cfg["target_direction"]]]["bay"]
                desired = STATIONS[(slot + slot // 4 + k * 2) % 4]
                for b in cfg["bays"].values():
                    b["bay"] = {actual: desired, desired: actual}.get(b["bay"], b["bay"])
                g = Map(case)
                cfg["deadline_step"] = 162 + 30 * g.d["start", desired] + slack[seed % len(slack)]
                rng = random.Random(seed)
                cfg.update(
                    split=case["split"],
                    geometry_id=case["case_id"],
                    anchor=[4, 4],
                    scout_heading=(cfg["base_heading"] + cfg["turn_clockwise_quarters"]) % 4,
                    beacon_center_z_m=round(rng.uniform(1.40, 1.87), 3),
                    wall_heights_m={
                        f"{i},{j}": round(rng.uniform(0.69, 1.09), 3)
                        for i, row in enumerate(m["prior"])
                        for j, ch in enumerate(row)
                        if ch == "#"
                    },
                    gate_state="CLOSED" if cfg["changed"] else "OPEN",
                )
                case.update(
                    panel=split,
                    kind=kind,
                    slot=slot,
                    sign=1 if slot % 2 == 0 else -1,
                    footprints=p,
                    native_footprints=o,
                )
                group.append(case)
                manifest.append(
                    [split, kind, slot, case["case_id"], p, o, cfg["changed"], desired, cfg["deadline_step"]]
                )
            tally = Counter(r["settings"]["bays"][COMPASS[r["settings"]["target_direction"]]]["bay"] for r in group)
            assert sum(r["settings"]["changed"] for r in group) == n // 2
            assert n < 4 or set(tally.values()) == {n // 4}
            rows.extend(group)
        save_rows(split + "-roster.jsonl.gz", rows)
        audit[split] = {"n": len(rows), "sha256": digest(b"".join(encoded(row) for row in rows))}
        print(split, len(rows), flush=True)  # noqa: T201
    save_rows("roster-manifest.jsonl.gz", manifest)
    save(
        "roster-audit.json",
        {
            "panels": audit,
            "historical_sizes": old_sizes,
            "prior_index_hashes": hashes,
            "protected_generator_max_walkable_span": 7,
            "new_minimum_span": 8,
            "sealed_border_sha256": key(["#"] * 32),
            "new_border_signature_sha256": key(["#"] * 31 + ["."]),
            "distinct_new_grid_hashes": len(seen) - old_sizes[0],
            "distinct_new_native_hashes": len(native) - old_sizes[1],
        },
    )


if __name__ == "__main__":
    run()
