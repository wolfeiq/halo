"""Allocate the carrier loop study's selection, confirmation and matched training rosters."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .delivery_confirmation_layouts import DEV_SHA256, HISTORY_AUDIT_SHA256, build_prior_inventory, reference_budget
from .delivery_navigation_layouts import extend_layout_inventory, verify_layouts
from .delivery_procedural import ProceduralCases
from .evaluate import hash_file
from .mission_data import read_jsonl, write_jsonl

V3_AUDIT_SHA256 = "2c06b4ec5bf3198368a51852d2da66166d8883494c410e1df41fd5255c2103a4"
ROSTERS = (
    ("S4", "selection", 81012026, 128, 128, 81102026),
    ("K-dev", "confirmation", 81022026, 0, 384, 81112026),
    ("K-tight", "confirmation", 81032026, 384, 0, None),
    ("train-s1", "train", 81042026, 256, 0, None),
    ("train-s2", "train", 81052026, 256, 0, None),
    ("train-s3", "train", 81062026, 256, 0, None),
)


def _verify_hash(path, expected):
    if hash_file(path) != expected:
        raise ValueError(f"{path} differs from its registered digest")


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def extend_registered_inventory(inventory, directory, digest):
    """Load every registered case file, verify both gate footprints and advance the exclusion inventory."""
    receipt = directory / "layout-audit.json"
    _verify_hash(receipt, digest)
    for name, row in json.loads(receipt.read_bytes())["rosters"].items():
        path = directory / f"{name}.jsonl"
        _verify_hash(path, row["file_sha256"])
        prior = read_jsonl(path)
        verify_layouts(prior, inventory, count=row["case_count"], closed_count=row["closed_gate_count"])
        inventory = extend_layout_inventory(inventory, prior)
    return inventory


def _historical_inventory(v2, v3):
    return extend_registered_inventory(build_prior_inventory(v2), v3, V3_AUDIT_SHA256)


def slack_schedule(tight, empirical, slacks, seed):
    """Return each layout's slack profile and tick budget with exact empirical multiplicities."""
    if empirical % len(slacks):
        raise ValueError("Empirical count must be a multiple of the number of development cases")
    sampled = list(slacks) * (empirical // len(slacks))
    if sampled:
        random.Random(seed).shuffle(sampled)
    return [("tight", 54)] * tight + [("dev", value) for value in sampled]


def _register_case(case, name, split, profile, target):
    case.update(split_slot=name, split=split, slack_profile=profile)
    row = reference_budget(case, deadline_buffer_ticks=18)
    if row["slack_ticks"] != 54:
        raise ValueError(f"Unexpected procedural deadline on {case['case_id']}")
    if profile == "dev":
        case["settings"]["deadline_step"] += target - row["slack_ticks"]
        case["complexity"]["deadline_slack_ticks"] = target + 18
        row = reference_budget(case, deadline_buffer_ticks=18)
    if row["slack_ticks"] != target:
        raise ValueError(f"Expert replay missed its registered slack on {case['case_id']}")
    return dict(row, slack_profile=profile)


def build_loop_rosters(v2, v3, development, output):
    """Write all six disjoint case files with hashes, gate balances and replayed expert outcomes."""
    output.mkdir(parents=True, exist_ok=True)
    inventory = _historical_inventory(v2, v3)
    _verify_hash(development, DEV_SHA256)
    slacks = [reference_budget(case, deadline_buffer_ticks=18)["slack_ticks"] for case in read_jsonl(development)]
    proof = {
        "v2_audit_sha256": HISTORY_AUDIT_SHA256,
        "v3_audit_sha256": V3_AUDIT_SHA256,
        "development_sha256": DEV_SHA256,
        "development_slack_ticks": slacks,
        "deadline_buffer_ticks": 18,
        "prior_footprints": len(inventory["footprints"]),
        "prior_seeds": len(inventory["seeds"]),
        "rosters": {},
    }
    build_registered_rosters(output, inventory, ROSTERS, slacks, proof)


def build_registered_rosters(output, inventory, rosters, slacks, proof, *, update=1):
    """Allocate and replay gate-balanced rosters, persist their receipts, and return all occupied footprints."""
    expert = {}
    for name, split, seed, tight, empirical, slack_seed in rosters:
        schedule = slack_schedule(tight, empirical, slacks, slack_seed)
        allocator = ProceduralCases(inventory, seed=seed, first_update=update)
        cases = allocator.generate(update=update, count=len(schedule), difficulty=1)["cases"]
        verify_layouts(cases, inventory, count=len(schedule))
        rows = [
            _register_case(case, name, split, profile, target)
            for case, (profile, target) in zip(cases, schedule, strict=True)
        ]
        for profile in {row["slack_profile"] for row in rows}:
            part = [r for r in rows if r["slack_profile"] == profile]
            if 2 * sum(r["closed"] for r in part) != len(part):
                raise ValueError(f"{name} lost gate balance within {profile}")
        path = output / f"{name}.jsonl"
        write_jsonl(path, cases)
        proof["rosters"][name] = {
            "file_sha256": hash_file(path),
            "case_count": len(cases),
            "master_seed": seed,
            "slack_shuffle_seed": slack_seed,
            "closed_gate_count": sum(row["closed"] for row in rows),
            "gate_slack_counts": dict(
                Counter(f"{r['slack_profile']}-{'closed' if r['closed'] else 'open'}" for r in rows)
            ),
            "slack_histogram": dict(Counter(row["slack_ticks"] for row in rows)),
            "excluded_seed_count": len(inventory["seeds"]),
            "excluded_footprint_count": len(inventory["footprints"]),
            "overlap_seed_count": 0,
            "overlap_footprint_count": 0,
            "unique_new_footprint_count": len(cases) * 2,
            "expert_deliveries": len(rows),
        }
        expert[name] = rows
        inventory = extend_layout_inventory(inventory, cases)
    _save(output / "expert-audit.json", expert)
    proof["expert_audit_sha256"] = hash_file(output / "expert-audit.json")
    _save(output / "layout-audit.json", proof)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v2", "v3", "development", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    build_loop_rosters(args.v2, args.v3, args.development, args.output)


if __name__ == "__main__":
    main()
