"""Build held-out carrier confirmation rosters and disjoint DAgger training cases."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .delivery_data import case_prompt_surface
from .delivery_navigation_layouts import extend_layout_inventory, verify_layouts
from .delivery_procedural import ProceduralCases
from .delivery_route_audit import build_expert_panel
from .mission_data import read_jsonl, write_jsonl

HISTORY_AUDIT_SHA256 = "7a48e938b46ba2d0d0715df37124a4d1fed5778ab8db76499f1f2e5472c970ad"
DEV_SHA256 = "30efa6617746324fdaaad051d727c6bc597ccf98ea5a380cfa8c620479e1f510"


def _file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_digest(path, expected):
    if _file_sha256(path) != expected:
        raise ValueError(f"{path.name} differs from its registered digest")


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def build_prior_inventory(layouts):
    """Reconstruct v2 history and every later allocated roster from its registered receipt."""
    audit_path = layouts / "layout-audit.json"
    _verify_digest(audit_path, HISTORY_AUDIT_SHA256)
    audit = json.loads(audit_path.read_bytes())
    history = layouts / "history-exclusions.json"
    _verify_digest(history, audit["history_sha256"])
    inventory = json.loads(history.read_bytes())
    for name in ("selection", *(f"round-{n}" for n in range(1, 5)), *(f"rl-{n}" for n in range(1, 5))):
        record = audit["rosters"][name]
        path = layouts / f"{name}.jsonl"
        _verify_digest(path, record["file_sha256"])
        prior = read_jsonl(path)
        verify_layouts(prior, inventory, count=record["case_count"])
        inventory = extend_layout_inventory(inventory, prior, exclude_radio=name == "selection")
    return inventory


def reference_budget(case, *, deadline_buffer_ticks):
    """Replay the expert and return the closed- or open-graph path length and buffered slack."""
    record = build_expert_panel([case], deadline_buffer_ticks)[case["case_id"]]
    key = "closed_steps" if case["settings"]["changed"] else "open_steps"
    if case["complexity"][key] != record["expert_moves"]:
        raise ValueError(f"Expert disagrees with the graph distance for {case['case_id']}")
    return {"case_id": case["case_id"], **record}


def build_confirmation_rosters(args):
    """Write all five rosters and verify every reference mission before reporting their hashes."""
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    occupied = build_prior_inventory(args.prior_layouts)
    _verify_digest(args.development, DEV_SHA256)
    dev = read_jsonl(args.development)
    if len(dev) != 32 or any(case["split"] != "development" for case in dev):
        raise ValueError("The slack sample requires exactly 32 registered development missions")
    expert = {"development": [reference_budget(c, deadline_buffer_ticks=18) for c in dev]}
    dev_slacks = [row["slack_ticks"] for row in expert["development"]]
    sampled_slacks = dev_slacks * 4
    random.Random(args.slack_seed).shuffle(sampled_slacks)
    proof = {
        "prior_audit_sha256": HISTORY_AUDIT_SHA256,
        "dev_file_sha256": DEV_SHA256,
        "dev_slack_shuffle_seed": args.slack_seed,
        "deadline_buffer_ticks": 18,
        "prior_footprints": len(occupied["footprints"]),
        "prior_seeds": len(occupied["seeds"]),
        "rosters": {},
    }
    earlier_v3_radio = set()
    for seed, names, count, quarters in (
        (args.tight_seed, ("C-tight",), 128, 2),
        (args.confirmation_dev_seed, ("C-dev",), 128, 2),
        (args.replicate_seed, ("D-1s2",), 256, 2),
        (args.gate_mix_seed, ("E-1", "E-2"), 256, 3),
    ):
        allocator = ProceduralCases(occupied, seed=seed)
        for update, name in enumerate(names, 1):
            cases = allocator.generate(update=update, count=count, difficulty=1, closed_quarters=quarters)["cases"]
            verify_layouts(cases, occupied, count=count, closed_count=count * quarters // 4)
            held_out = name.startswith("C-")
            rows = []
            for slot, case in enumerate(cases):
                case.update(split_slot=name, split="confirmation" if held_out else "train")
                if name == "C-dev":
                    original = reference_budget(case, deadline_buffer_ticks=18)
                    case["settings"]["deadline_step"] += sampled_slacks[slot] - original["slack_ticks"]
                    case["complexity"]["deadline_slack_ticks"] = sampled_slacks[slot] + 18
                row = reference_budget(case, deadline_buffer_ticks=18)
                if row["slack_ticks"] != (sampled_slacks[slot] if name == "C-dev" else 54):
                    raise ValueError(f"Buffered slack mismatch for {case['case_id']}")
                rows.append(row)
            path = output / f"{name}.jsonl"
            write_jsonl(path, cases)
            radio = {key for c in cases for key in case_prompt_surface(c, verify_carrier=False)[0]}
            proof["rosters"][name] = {
                "file_sha256": _file_sha256(path),
                "case_count": count,
                "master_seed": seed,
                "update": update,
                "closed_gate_count": count * quarters // 4,
                "excluded_seed_count": len(occupied["seeds"]),
                "excluded_footprint_count": len(occupied["footprints"]),
                "unique_new_footprint_count": count * 2,
                "overlap_seed_count": 0,
                "overlap_footprint_count": 0,
                "slack_histogram": dict(Counter(row["slack_ticks"] for row in rows)),
                "expert_deliveries": len(rows),
                "distinct_reachable_radio_prompts": len(radio),
                "overlap_prior_registered_radio_count": len(radio.intersection(occupied["radio"])),
                "overlap_earlier_v3_radio_count": len(radio & earlier_v3_radio),
            }
            expert[name] = rows
            earlier_v3_radio.update(radio)
            occupied = extend_layout_inventory(occupied, cases)
    _save(output / "expert-audit.json", expert)
    proof["expert_audit_sha256"] = _file_sha256(output / "expert-audit.json")
    _save(output / "layout-audit.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-layouts", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for name in ("tight", "confirmation-dev", "slack", "replicate", "gate-mix"):
        parser.add_argument(f"--{name}-seed", required=True, type=int)
    build_confirmation_rosters(parser.parse_args())


if __name__ == "__main__":
    main()
