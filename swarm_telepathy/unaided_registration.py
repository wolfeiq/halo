"""Allocate the unaided carrier study on CPU and publish hash commitments to the blind files."""

import argparse
import hashlib
import io
import json
import random
import secrets
import tarfile
from collections import Counter
from itertools import islice
from pathlib import Path

from .delivery_confirmation_layouts import reference_budget
from .delivery_data import _closed_grid, case_candidates, case_footprints
from .delivery_loop_layouts import slack_schedule
from .delivery_procedural import _configure_case

PROTOCOL = "561e1d54d81bc6f0ba99266660668d33af20d0eb60b5224fc08a69397bf61c33"
ROLES = ("AMBER", "COBALT", "IVORY", "JADE")
BEARINGS = ("NORTH", "EAST", "SOUTH", "WEST")
BLIND = {"BG", "BN-gazebo", "BN-isaac"}
NATIVE = {"ND", "smoke", "BN-gazebo", "BN-isaac"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return data


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing registration differs for {path.name}")
        return
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_bytes(data)
    temp.replace(path)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def native_footprint(grid):
    forms = []
    rows = tuple(map(tuple, grid))
    for _ in range(4):
        forms.extend("".join("".join(row[::step]) for row in rows) for step in (1, -1))
        rows = tuple(zip(*rows[::-1], strict=True))
    return digest(min(forms).encode())


def variants(case):
    pair = case_footprints(case)
    grid = case["map_row"]["prior"]
    closed = _closed_grid(grid, case["map_row"]["update"])
    return pair, (native_footprint(grid), native_footprint(closed))


def history(repo, native_cache):
    previous = repo / "swarm_telepathy/results/native-development-f01273d7/blind-cf0s3"
    reg = read(previous / "preregistration.json")
    joint = native_cache / "joint-preparation-f01273d7"
    protected = json.loads(
        checked(joint / "procedural-exclusions.json", reg["exclusions"]["historical_inventory_sha256"])
    )
    seen = set(protected["footprints"])
    seeds = set(protected["seeds"])
    native = set()
    with tarfile.open(repo / "swarm_telepathy/archive/packages/hard-delivery-v4.tar.gz") as arc:
        data = arc.extractfile("handoff-v4/gazebo/protected-footprints.json").read()
        if digest(data) != reg["exclusions"]["protected_native_sha256"]:
            raise ValueError("Protected native inventory differs")
        native.update(h for row in json.loads(data) for h in row["footprints"])
        for name in ("handoff-v4/gazebo/layouts.json", "handoff-v4/isaac/maps.json"):
            for row in json.load(arc.extractfile(name)):
                for grid in (row["prior"], _closed_grid(row["prior"], row["update"])):
                    native.add(native_footprint(grid))

    def mark(case):
        flat, oriented = variants(case)
        seen.update(flat)
        native.update(oriented)
        seeds.add(case["seed"])

    receipt = read(joint / "training-input-receipt.json")
    for name in ("first-update-preview.jsonl", "train_cases.jsonl", "development_cases.jsonl"):
        for line in checked(joint / name, receipt["hashes"][name]).splitlines():
            mark(json.loads(line))
    grid_registration = read(previous / "grid-registration.json")
    with tarfile.open(repo / grid_registration["archive"]) as arc:
        data = arc.extractfile(grid_registration["roster_member"]).read()
        if digest(data) != grid_registration["roster_sha256"]:
            raise ValueError("Prior grid roster differs")
        for line in data.splitlines():
            mark(json.loads(line))
    for pattern in (
        "*/cases.json",
        "*/fresh-cases.json",
        "*/verified/preflight/cases.json",
        "*/route/smoke/cases.json",
        "*/smoke/cases.json",
    ):
        for p in native_cache.glob(pattern):
            for case in read(p):
                mark(case)
    # The first native smoke set lives outside native_cache in the original workspace.
    # It is also present in the checksummed, portable original trials archive.
    stage = previous.parent / "native-trials"
    pieces = sorted(stage.glob("evidence.tar.xz.part-*"))
    with tarfile.open(fileobj=io.BytesIO(b"".join(p.read_bytes() for p in pieces))) as arc:
        for member in arc.getmembers():
            if member.name.endswith("/cases.json"):
                for case in json.load(arc.extractfile(member)):
                    mark(case)
    for eng, h in reg["native_roster_sha256"].items():
        for case in json.loads(checked(previous / f"{eng}-cases.json", h)):
            mark(case)
    for key, actual in (
        ("excluded_geometry_footprints", len(seen)),
        ("excluded_native_footprints", len(native)),
        ("excluded_seeds", len(seeds)),
    ):
        if actual < reg["exclusions"][key]:
            raise ValueError(f"Incomplete historical inventory for {key}: {actual}")
    return seen, native, seeds


def allocation(name, count, slacks, secret, occupied):
    seen, native, seeds = occupied
    train = name.startswith(("X+-", "N-"))
    native_run = name in NATIVE
    split = "train" if train else "test" if name in BLIND else "development"
    if native_run:
        profile = [(None, None)] * count
    else:
        tight = count // 2 if name == "S6" else count if train or name == "K6-tight" else 0
        profile = slack_schedule(tight, count - tight, slacks, 61122026)
    rows = []
    audit = []
    for slot, (slack_kind, slack) in enumerate(profile):
        for attempt in range(2048):
            seed = int(digest(f"{secret}/{name}/{slot}/{attempt}".encode())[:15], 16)
            if seed in seeds:
                continue
            for case in islice(case_candidates(split, slot, seed=seed), 8):
                if not native_run and not _configure_case(case, slot % 2 == 1, 1):
                    continue
                pair, oriented = variants(case)
                if len(set(pair)) == 2 and seen.isdisjoint(pair) and native.isdisjoint(oriented):
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Exhausted seed probes in {name}")
        case.update(footprints=sorted(pair), geometry_sha256=pair[0], split_slot=name)
        settings = case["settings"]
        dock = settings["bays"][BEARINGS[settings["target_direction"]]]["bay"]
        if native_run:
            # Cycle nominal dock labels independently of geometry, conserving the registry's bijection.
            target = ROLES[slot % 4]
            for bay in settings["bays"].values():
                if bay["bay"] == target:
                    bay["bay"] = dock
                elif bay["bay"] == dock:
                    bay["bay"] = target
            dock = target
            rng = random.Random(f"native-dev-fixtures-{seed}")
            settings.update(
                split=split,
                geometry_id=case["case_id"],
                anchor=[4, 4],
                scout_heading=(settings["base_heading"] + settings["turn_clockwise_quarters"]) % 4,
                beacon_center_z_m=round(rng.uniform(1.40, 1.87), 3),
                wall_heights_m={
                    f"{i},{j}": round(rng.uniform(0.69, 1.09), 3)
                    for i, row in enumerate(case["map_row"]["prior"])
                    for j, s in enumerate(row)
                    if s == "#"
                },
                gate_state="CLOSED" if settings["changed"] else "OPEN",
            )
            case["native_footprints"] = list(oriented)
        elif slack_kind == "dev":
            settings["deadline_step"] += slack - 54
            case["complexity"]["deadline_slack_ticks"] += slack - 54
        result = reference_budget(case, deadline_buffer_ticks=0 if native_run else 18)
        if not native_run and result["slack_ticks"] != slack:
            raise ValueError("Expert slack mismatch")
        if not native_run:
            case["slack_profile"] = slack_kind
        audit.append((int(settings["changed"]), dock))
        seen.update(pair)
        native.update(oriented)
        seeds.add(seed)
        rows.append(case)
    closed = sum(v for v, _ in audit)
    docks = dict(Counter(d for _, d in audit))
    if name != "smoke" and closed * 2 != count:
        raise ValueError(f"Gate balance differs in {name}")
    if native_run and count % 4 == 0 and set(docks.values()) != {count // 4}:
        raise ValueError("Native dock balance differs")
    return rows, {"count": count, "closed": closed, "expert_delivered": count, "docks": docks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    study = root / "swarm_telepathy/results/unaided-navigation-v1"
    checked(study / "protocol-unaided-v1.json", PROTOCOL)
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    key = cache / "sealed" / "allocation.key"
    if not key.exists():
        write_once(key, secrets.token_bytes(32))
    secret = key.read_bytes().hex()
    occupied = history(root, root / ".cache/native-dev")
    initial = [len(v) for v in occupied]
    initial_hashes = [digest(encoded(sorted(v))) for v in occupied]
    with tarfile.open(root / "swarm_telepathy/results/carrier-navigation-v5/layouts.tar.xz") as arc:
        slacks = json.load(arc.extractfile("layout-audit.json"))["development_slack_ticks"]
    names = [
        ("S6", 256),
        ("K6-dev", 384),
        ("K6-tight", 384),
        ("BG", 192),
        ("ND", 12),
        ("BN-gazebo", 48),
        ("BN-isaac", 48),
        ("smoke", 3),
    ]
    names.extend((f"{arm}-s{s}-r{r}", 256) for r in range(1, 7) for s in (1, 2, 3) for arm in ("X+", "N"))
    report = {}
    for name, count in names:
        rows, record = allocation(name, count, slacks, secret if name in BLIND else PROTOCOL, occupied)
        data = b"".join(encoded(row) for row in rows)
        write_once(cache / ("sealed" if name in BLIND else "open") / (name + ".jsonl"), data)
        report[name] = dict(**record, sha256=digest(data))
        print(f"{name}: {count} registered", flush=True)  # noqa: T201
    added = sum(v["count"] for v in report.values())
    if [len(v) - n for v, n in zip(occupied, initial, strict=True)] != [2 * added, 2 * added, added]:
        raise ValueError("Cross-roster duplicate")
    write_once(
        study / "roster-registration.json",
        encoded(
            {
                "protocol_sha256": PROTOCOL,
                "rosters": report,
                "prior_counts": dict(zip(("grid_footprints", "native_footprints", "seeds"), initial, strict=True)),
                "prior_inventory_sha256": initial_hashes,
                "prior_overlap": 0,
                "between_roster_overlap": 0,
                "expert_verified": added,
            }
        ),
    )


if __name__ == "__main__":
    main()
