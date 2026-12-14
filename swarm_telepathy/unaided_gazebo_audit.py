"""Read the recorded Gazebo joint snapshots and verify release against native simulation time."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from gz.msgs.serialized_map_pb2 import SerializedStepMap

from .gazebo_release import confirmed_release, inspect_pair


def audit_job(job):
    events = [
        json.loads(line[len(b"V4_OUTCOME ") :])
        for line in (job / "native.log").read_bytes().splitlines()
        if line.startswith(b"V4_OUTCOME ")
    ]
    result = []
    for row in events:
        cid = row["layout_id"]
        probe = job / cid / "post-score-lift.json"
        after = json.loads(probe.read_bytes()) if probe.is_file() else None
        reads = dict(row["joint_reads"])
        if after is not None:
            reads["probe"] = after["joint_after_lift"]
        for receipt in reads.values():
            buf = gzip.decompress((job / receipt["snapshot"]).read_bytes())
            assert hashlib.sha256(buf).hexdigest() == receipt["sha256"]
            state = SerializedStepMap.FromString(buf)
            assert receipt["sim_ns"] == state.stats.sim_time.sec * 10**9 + state.stats.sim_time.nsec
            assert (
                receipt["entity_count"] == len(state.state.entities)
                and receipt["iterations"] == state.stats.iterations
            )
            pair = inspect_pair(state, receipt["carrier"], receipt["payload"])
            assert all(pair[k] == receipt[k] for k in pair)
        if row["success"]:
            deadline = row["mission_start_sim_ns"] + round(row["deadline_step"] / 60 * 1e9 / 2e6) * 2_000_000
            assert confirmed_release(reads["before"], reads["verdict"], row["release_commands"][0]["sim_ns"], deadline)
            assert (
                row["requested_station"] == row["receiving_station"]
                and row["pickup_lift_m"] > 0.15
                and row["physical_evidence"]["goal_error_m"] < 0.13
            )
        result_probe = "unavailable"
        if after is not None:
            dz = after["carrier_after"][2] - after["carrier_before"][2]
            follows = dz >= 0.12 and abs(after["crate_after"][2] - after["crate_before"][2] - dz) <= 0.025
            free = dz >= 0.12 and math.dist(after["crate_after"], after["crate_before"]) <= 0.025
            result_probe = "separated" if free else "followed" if follows else "ambiguous"
            if "verdict" in reads:
                assert reads["verdict"]["joint_entities"] == reads["probe"]["joint_entities"]
                assert (free and not reads["probe"]["joint_entities"]) or (
                    follows and reads["probe"]["joint_entities"]
                )
            if row["success"]:
                assert free
        result.append(
            {"case_id": cid, "success": row["success"], "snapshots": len(reads), "post_score_probe": result_probe}
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = {}
    for path in sorted(args.root.rglob("scorecard.json")):
        if path.parent.parent.name != "learned_team" or path.parent.parent.parent.name != "gazebo":
            continue
        rows = audit_job(path.parent)
        expected = json.loads(path.read_bytes())["cases"]
        if {r["case_id"]: r["verified_delivery"] for r in expected} != {r["case_id"]: r["success"] for r in rows}:
            raise ValueError(f"Native delivery count differs in {path}")
        records[path.parent.relative_to(args.root).as_posix()] = rows
    if not records:
        raise ValueError("No Gazebo terminal records found")
    args.output.write_bytes((json.dumps(records, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
