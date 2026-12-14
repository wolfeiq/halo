"""Allocate and verify the selection and training rosters for the carrier navigation study."""

import argparse
import hashlib
import json
from pathlib import Path

from .delivery_data import case_footprints, case_prompt_surface
from .delivery_procedural import ProceduralCases


def verify_layouts(cases, exclusions, *, count, closed_count=None):
    """Check both symmetric gate footprints, case seeds and the gate balance against the inventory."""
    footprints = set(exclusions["footprints"])
    seeds = set(exclusions["seeds"])
    closed = sum(case["settings"]["changed"] for case in cases)
    if len(cases) != count or (closed * 2 != count if closed_count is None else closed != closed_count):
        raise ValueError("Unexpected layout count or closed-gate fraction")
    for case in cases:
        open_gate, closed_gate = case_footprints(case)
        pair = {open_gate, closed_gate}
        if (
            len(pair) != 2
            or pair != set(case["footprints"])
            or open_gate != case["geometry_sha256"]
            or pair & footprints
            or case["seed"] in seeds
            or case["case_id"] != f"delivery-{case['seed']}"
        ):
            raise ValueError(f"Geometry or seed registration failed for {case['case_id']}")
        footprints.update(pair)
        seeds.add(case["seed"])


def extend_layout_inventory(inventory, cases, *, exclude_radio=False):
    """Add the verified cases to the hash-only inventory for subsequent allocations."""
    footprints = set(inventory["footprints"])
    seeds = set(inventory["seeds"])
    radio = set(inventory["radio"])
    for case in cases:
        footprints.update(case_footprints(case))
        seeds.add(case["seed"])
        if exclude_radio:
            radio.update(case_prompt_surface(case, verify_carrier=False)[0])
    return dict(
        inventory,
        seeds=sorted(seeds),
        footprints=sorted(footprints),
        radio=sorted(radio),
        fixed_case_count=inventory["fixed_case_count"] + len(cases),
    )


def _write(path, content):
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_rosters(history, output, *, selection_seed, train_seed, rl_seed):
    """Write all preallocated rosters, the conditional RL exclusions and auditable file hashes."""
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    occupied = history
    for group, seed, rounds, count in (
        ("selection", selection_seed, 1, 128),
        ("round", train_seed, 4, 256),
        ("rl", rl_seed, 4, 32),
    ):
        if group == "rl":
            _write(output / "rl-exclusions.json", json.dumps(occupied, indent=2, sort_keys=True) + "\n")
        allocator = ProceduralCases(occupied, seed=seed)
        for iteration in range(1, rounds + 1):
            batch = allocator.generate(update=iteration, count=count, difficulty=1)
            cases = batch["cases"]
            verify_layouts(cases, occupied, count=count)
            name = "selection" if group == "selection" else f"{group}-{iteration}"
            for case in cases:
                case["split_slot"] = name
                if group == "selection":
                    case["split"] = "development"
            radio = {key for case in cases for key in case_prompt_surface(case, verify_carrier=False)[0]}
            if radio.intersection(occupied["radio"]):
                raise ValueError(f"Fixed or selection radio prompt overlap on {name}")
            roster_hash = _write(
                output / f"{name}.jsonl", "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases)
            )
            records[name] = {
                "master_seed": seed,
                "update": iteration,
                "file_sha256": roster_hash,
                "case_count": count,
                "closed_gate_count": batch["audit"]["closed_cases"],
                "excluded_seed_count": len(occupied["seeds"]),
                "excluded_footprint_count": len(occupied["footprints"]),
                "unique_new_footprint_count": count * 2,
                "overlap_seed_count": 0,
                "overlap_footprint_count": 0,
                "overlap_registered_radio_count": 0,
            }
            occupied = extend_layout_inventory(occupied, cases, exclude_radio=group == "selection")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection-seed", required=True, type=int)
    parser.add_argument("--train-seed", required=True, type=int)
    parser.add_argument("--rl-seed", required=True, type=int)
    args = parser.parse_args()
    records = build_rosters(
        json.loads(args.history.read_bytes()),
        args.output,
        selection_seed=args.selection_seed,
        train_seed=args.train_seed,
        rl_seed=args.rl_seed,
    )
    proof = {"history_sha256": hashlib.sha256(args.history.read_bytes()).hexdigest(), "rosters": records}
    _write(args.output / "layout-audit.json", json.dumps(proof, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
