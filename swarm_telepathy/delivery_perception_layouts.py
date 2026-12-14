"""Allocate the carrier perception and optimization study's verified disjoint layouts."""

import argparse
import json
from pathlib import Path

from .delivery_confirmation_layouts import DEV_SHA256, HISTORY_AUDIT_SHA256, build_prior_inventory, reference_budget
from .delivery_loop_layouts import V3_AUDIT_SHA256, build_registered_rosters, extend_registered_inventory
from .evaluate import hash_file
from .mission_data import read_jsonl

V4_AUDIT_SHA256 = "51f7031004b933f22ff733d4dbdb82188a4bf64aa0f71783c7fe81656005c29e"
ROSTERS = (
    ("PR", "probe", 91012026, 300, 0, None),
    ("S5", "selection", 91022026, 128, 128, 91102026),
    ("K5-dev", "confirmation", 91032026, 0, 384, 91112026),
    ("K5-tight", "confirmation", 91042026, 384, 0, None),
)


def build_perception_rosters(v2, v3, v4, development, output):
    """Register PR, selection and confirmation cases against all historical geometry."""
    inventory = extend_registered_inventory(build_prior_inventory(v2), v3, V3_AUDIT_SHA256)
    inventory = extend_registered_inventory(inventory, v4, V4_AUDIT_SHA256)
    if hash_file(development) != DEV_SHA256:
        raise ValueError("Development roster differs from its registered digest")
    slacks = [reference_budget(c, deadline_buffer_ticks=18)["slack_ticks"] for c in read_jsonl(development)]
    proof = {
        "v2_audit_sha256": HISTORY_AUDIT_SHA256,
        "v3_audit_sha256": V3_AUDIT_SHA256,
        "v4_audit_sha256": V4_AUDIT_SHA256,
        "development_sha256": DEV_SHA256,
        "development_slack_ticks": slacks,
        "deadline_buffer_ticks": 18,
        "prior_footprints": len(inventory["footprints"]),
        "prior_seeds": len(inventory["seeds"]),
        "rosters": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    exclusions = build_registered_rosters(output, inventory, ROSTERS, slacks, proof)
    path = output / "stage4-exclusions.json"
    path.write_text(json.dumps(exclusions, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    proof["stage4_exclusions_sha256"] = hash_file(path)
    (output / "layout-audit.json").write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v2", "v3", "v4", "development", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    build_perception_rosters(args.v2, args.v3, args.v4, args.development, args.output)


if __name__ == "__main__":
    main()
