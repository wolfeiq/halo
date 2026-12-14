"""Build the unaided-study result tables from checksummed grid and certified native missions."""

import argparse
import gzip
import hashlib
import json
import shutil
import statistics
import tarfile
from collections import Counter
from pathlib import Path

from .unaided_analysis import blind_panel, wilson
from .unaided_native import CACHE, STUDY
from .unaided_native_metrics import analyze
from .unaided_native_panel import BLIND_ORDER, DEV_ORDER
from .unaided_registration import checked, read


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive, receipt, target):
    if sha(archive) != receipt["sha256"]:
        raise ValueError(f"Grid evidence archive differs: {archive}")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as src:
        manifest = json.load(src.extractfile("files.sha256.json"))
        if set(src.getnames()) != set(manifest) | {"files.sha256.json"} or len(manifest) != receipt["files"]:
            raise ValueError("Grid evidence file list differs")
        for entry in src.getmembers():
            if entry.name == "files.sha256.json":
                continue
            path = (target / entry.name).resolve()
            if not entry.isfile() or not path.is_relative_to(target.resolve()):
                raise ValueError(f"Unexpected grid evidence member: {entry.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                tmp = path.with_suffix(path.suffix + ".partial")
                with src.extractfile(entry) as inp, tmp.open("wb") as out:
                    shutil.copyfileobj(inp, out)
                if sha(tmp) != manifest[entry.name]:
                    raise ValueError(f"Corrupt grid evidence member: {entry.name}")
                tmp.replace(path)
            elif sha(path) != manifest[entry.name]:
                raise ValueError(f"Existing grid evidence member differs: {entry.name}")


def grid_rows(path, cases):
    result = []
    with gzip.open(path, "rt", encoding="utf-8") as src:
        for line in src:
            ep = json.loads(line)
            case = cases[ep["case_id"]]
            settings = case["settings"]
            dock = settings["bays"][("NORTH", "EAST", "SOUTH", "WEST")[settings["target_direction"]]]["bay"]
            radios = ep["trace"][:2]
            if [r["role"] for r in radios] != ["scout", "explorer"] or any(
                r["dispatch_source"] != "frozen-radio" or r["action"] != r["policy_action"] for r in radios
            ):
                raise ValueError(f"Scored grid radio substitution on {ep['case_id']}")
            carrier = ep["trace"][2:]
            dispatch = radios[1]["action"]
            if ep["delivered"]:
                failure = "delivered"
            elif dispatch != dock:
                failure = "communication"
            elif ep["first_deviation"] is not None:
                failure = "navigation"
            else:
                failure = ep["reason"]
            result.append(
                {
                    **{
                        k: ep[k]
                        for k in (
                            "case_id",
                            "delivered",
                            "carrier_attempts",
                            "progress_moves",
                            "loop",
                            "revisits",
                            "known_blocked",
                            "junction_errors",
                            "first_deviation",
                            "terminal_tick",
                            "deadline",
                        )
                    },
                    "authorized": dock,
                    "dispatched": dispatch,
                    "failure_class": failure,
                    "geometry_sha256": case["geometry_sha256"],
                    "terminal_reason": ep["reason"],
                    "junction_decisions": sum(t["legal_exits"] >= 2 for t in carrier),
                    "reversals": sum(t["oscillation"] for t in carrier),
                }
            )
    if len(result) != len(cases) or {r["case_id"] for r in result} != cases.keys():
        raise ValueError(f"Incomplete or duplicated grid panel at {path}")
    return result


def summarize(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty panel")
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "delivered",
            "carrier_attempts",
            "progress_moves",
            "revisits",
            "loop",
            "reversals",
            "known_blocked",
            "junction_errors",
            "junction_decisions",
        )
    }
    steps = [r["first_deviation"] for r in rows if r["first_deviation"] is not None]
    totals.update(
        n=len(rows),
        first_deviation_seen=len(steps),
        median_first_deviation=statistics.median(steps) if steps else None,
        progress_rate=totals["progress_moves"] / totals["carrier_attempts"] if totals["carrier_attempts"] else None,
        wilson_95=wilson(totals["delivered"], len(rows)),
        outcomes=dict(Counter(r["failure_class"] for r in rows)),
    )
    if "clear_move_holds" in rows[0]:
        for k in ("clear_move_holds", "release_confirmation_failure", "contact_samples", "obstacle_contact_samples"):
            totals[k] = sum(r[k] for r in rows)
    return totals


def verified_roster(source, name):
    h = read(STUDY / "roster-registration.json")["rosters"][name]["sha256"]
    return {r["case_id"]: r for r in map(json.loads, checked(source / (name + ".jsonl"), h).splitlines())}


def write_record(stream, panel, env, condition, rows):
    for row in rows:
        record = {"panel": panel, "environment": env, "condition": condition, **row}
        stream.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode())


def collect_outputs(output):
    pick = read(STUDY / "carrier-pick.json")
    lock = read(STUDY / "final-unaided-lock.json")
    if lock["carrier_sha256"] != pick["adapter_sha256"]:
        raise ValueError("Final lock and adopted carrier disagree")
    local = CACHE / "exported"
    for label in ("training", "blind"):
        receipt = read(CACHE / f"export-{label}-receipt.json")
        unpack(output / "grid-evidence" / receipt["archive"], receipt, local / label)
    train, blind = local / "training", local / "blind"
    panels = {"selection": {}, "confirmation": {}, "native_development": {}, "blind": {}}
    curves, fits, tests, native_times, worker_times = {}, {}, {}, {}, {}
    archive = output / "per-mission.jsonl.gz"
    with archive.open("wb") as sink, gzip.GzipFile(filename="", mode="wb", fileobj=sink, mtime=0) as stream:

        def score_grid(panel, name, cond, path):
            receipt = read(path / "receipt.json")
            if sha(path / "missions.jsonl.gz") != receipt["trace_sha256"]:
                raise ValueError(f"Grid trace hash mismatch: {path}")
            cases = verified_roster(CACHE / "sealed" if name == "BG" else train / "open", name)
            rows = grid_rows(path / "missions.jsonl.gz", cases)
            stats = summarize(rows)
            if (stats["delivered"], stats["n"]) != (receipt["delivered"], receipt["scheduled"]):
                raise ValueError(f"Grid aggregate mismatch: {path}")
            panels[panel].setdefault(name, {})[cond] = stats
            write_record(stream, name, "grid", cond, rows)
            return rows

        for arm in ("X+", "N"):
            for seed in range(1, 4):
                name = f"{arm}-s{seed}"
                folder = train / name
                rounds = sorted(folder.glob("round-*"), key=lambda p: int(p.name.split("-")[-1]))
                curves[name] = []
                fits[name] = {}
                for number, checkpoint in enumerate([folder / "parent", *rounds]):
                    score_grid("selection", "S6", f"{name}-r{number}", checkpoint / "S6-raw")
                    rec = read(checkpoint / "S6-raw/receipt.json")
                    curves[name].append({k: rec[k] for k in ("delivered", "progress_rate", "adapter_sha256")})
                    if number:
                        fits[name][str(number)] = read(checkpoint / "fit/summary.json")
                selected = read(folder / "selected.json")
                if selected["round"] != max(range(1, len(curves[name])), key=lambda i: curves[name][i]["delivered"]):
                    raise ValueError(f"Selected round differs from the frozen rule: {name}")
                for panel in ("K6-dev", "K6-tight"):
                    for mode in ("raw", "mask", "guard"):
                        score_grid(
                            "confirmation", panel, name + "-" + mode, folder / "confirmation" / f"{panel}-{mode}"
                        )
        for control in ("cf0", "original", "ceiling"):
            for panel in ("K6-dev", "K6-tight"):
                for mode in ("ceiling",) if control == "ceiling" else ("raw", "mask", "guard"):
                    label = "ceiling" if mode == "ceiling" else control + "-" + mode
                    score_grid("confirmation", panel, label, train / "controls" / control / f"{panel}-{mode}")
        grid = {c: score_grid("blind", "BG", c, blind / "blind-grid" / c) for c in BLIND_ORDER}
        tests["BG"] = blind_panel(grid, 192)
        for stage, conds in (("development", DEV_ORDER), ("blind", BLIND_ORDER)):
            for engine in ("gazebo", "isaac"):
                panel = "ND" if stage == "development" else "BN-" + engine
                panel_id = "ND-" + engine if stage == "development" else panel
                rosters = verified_roster(CACHE / ("open" if stage == "development" else "sealed"), panel)
                sets = {}
                for cond in conds:
                    base = CACHE / stage / cond / engine
                    receipt = read(base / "receipt.json")
                    rows = []
                    for v in receipt["cases"]:
                        row = analyze(engine, base / v["job"], v["case_id"], v["score"])
                        if row["delivered"] != v["independent_certificate"]["certified_delivery"]:
                            raise ValueError("Physical scorer and independent certificate disagree")
                        row["geometry_sha256"] = rosters[v["case_id"]]["geometry_sha256"]
                        row["job"] = v["job"]
                        rows.append(row)
                    if len(rows) != len(rosters) or {r["case_id"] for r in rows} != rosters.keys():
                        raise ValueError(f"Incomplete native panel: {base}")
                    sets[cond] = rows
                    write_record(stream, panel, engine, cond, rows)
                    panels["blind" if stage == "blind" else "native_development"].setdefault(panel_id, {})[cond] = (
                        summarize(rows)
                    )
                    native_times[f"{stage}/{cond}/{engine}"] = receipt["seconds"]
                if stage == "blind":
                    tests[panel_id] = blind_panel(sets, 48)
    for group in (train, blind):
        for receipt in group.rglob("receipt.json"):
            v = read(receipt)
            if "wall_seconds" in v:
                if "H200" not in v["gpu"]:
                    raise ValueError("GPU receipt identifies unexpected hardware")
                k = receipt.relative_to(group).as_posix()
                if k in worker_times and worker_times[k] != v["wall_seconds"]:
                    raise ValueError("Overlapping grid worker receipts disagree")
                worker_times[k] = v["wall_seconds"]
    pilot = read(STUDY / "round-1-collection-check.json")["engineering_pilot"]["worker"]["wall_seconds"]
    return {
        "selected": pick,
        "panels": panels,
        "blind_tests": tests,
        "raw_claim_passed": all(t["primary_passed"] for t in tests.values()),
        "s6_curves": curves,
        "fit": fits,
        "h200_worker_seconds": worker_times,
        "excluded_pilot_h200_seconds": pilot,
        "h200_hours_including_pilot": (sum(worker_times.values()) + pilot) / 3600,
        "native_panel_seconds": native_times,
        "native_panel_hours": sum(native_times.values()) / 3600,
        "per_mission_file": archive.name,
        "per_mission_sha256": sha(archive),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Local output directory containing the two grid evidence archives")
    output = parser.parse_args().output
    result = collect_outputs(output)
    (output / "results.json").write_bytes(
        (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    )
