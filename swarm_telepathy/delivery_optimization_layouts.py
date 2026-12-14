"""Allocate globally disjoint procedural update rosters for matched carrier optimization budgets."""

import argparse
import json
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from .delivery_loop_layouts import build_registered_rosters, extend_registered_inventory
from .evaluate import hash_file

STREAMS = (
    ("R-s1", 92012026, 64),
    ("X-s1", 92022026, 256),
    ("R-s2", 92032026, 64),
    ("X-s2", 92042026, 256),
    ("R-s3", 92052026, 64),
    ("X-s3", 92062026, 256),
)


def build_optimization_rosters(stage0, output, updates, stage0_sha256):
    """Allocate R and X geometries in stable update order and publish each complete wave's receipt last."""
    if updates < 1:
        raise ValueError("Provide at least one update")
    if hash_file(stage0 / "layout-audit.json") != stage0_sha256:
        raise ValueError("Stage-zero registration digest differs")
    prior = json.loads((stage0 / "layout-audit.json").read_bytes())["stage4_exclusions_sha256"]
    path = stage0 / "stage4-exclusions.json"
    if hash_file(path) != prior:
        raise ValueError("Optimization exclusion inventory differs from the frozen stage-zero receipt")
    inventory = json.loads(path.read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".allocation.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        for update in range(1, updates + 1):
            receipts = output / f"wave-{update}"
            audit = receipts / "layout-audit.json"
            if audit.is_file():
                proof = json.loads(audit.read_bytes())
                if (proof["previous_sha256"], proof["update"]) != (prior, update):
                    raise ValueError("Existing optimization rosters do not match the previous wave")
                inventory = extend_registered_inventory(inventory, receipts, hash_file(audit))
                for name, row in proof["rosters"].items():
                    if hash_file(output / f"{name}.jsonl") != row["file_sha256"]:
                        raise ValueError(f"{name} delivery file differs from its receipt")
            else:
                rosters = [(f"{label}-u{update}", "train", seed, n, 0, None) for label, seed, n in STREAMS]
                proof = {
                    "previous_sha256": prior,
                    "update": update,
                    "stage0_audit_sha256": stage0_sha256,
                    "deadline_buffer_ticks": 18,
                    "prior_seeds": len(inventory["seeds"]),
                    "prior_footprints": len(inventory["footprints"]),
                    "rosters": {},
                }
                with TemporaryDirectory(dir=output) as temp:
                    directory = Path(temp)
                    inventory = build_registered_rosters(directory, inventory, rosters, [54], proof, update=update)
                    receipts.mkdir(exist_ok=True)
                    for name, *_ in rosters:
                        roster = directory / f"{name}.jsonl"
                        destination = output / roster.name
                        roster.replace(destination)
                        # A wave is reproducible and self-contained while controllers read flat roster names.
                        linked = receipts / roster.name
                        linked.unlink(missing_ok=True)
                        linked.hardlink_to(destination)
                    (directory / "expert-audit.json").replace(receipts / "expert-audit.json")
                    (directory / "layout-audit.json").replace(audit)
            prior = hash_file(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", required=True, type=int)
    parser.add_argument("--stage0-sha256", required=True)
    args = parser.parse_args()
    build_optimization_rosters(args.stage0, args.output, args.updates, args.stage0_sha256)


if __name__ == "__main__":
    main()
