"""Pair grid development outcomes against the warm start by case and geometry."""

import argparse
import json
from pathlib import Path

from .delivery_evaluation import wilson_delivery_interval


def _index(report):
    episodes = report["episodes"]
    index = {row["case_id"]: row for row in episodes}
    if not episodes or len(index) != len(episodes):
        raise ValueError("Mission comparison requires nonempty, unique case IDs")
    if any(row["split"] != "development" or type(row["delivered"]) is not bool for row in episodes):
        raise ValueError("Pair development episodes with Boolean delivery outcomes")
    return index


def compare_missions(baseline, candidate):
    """Return all paired case outcomes and the Wilson interval on the candidate delivery rate."""
    old, new = _index(baseline), _index(candidate)
    if old.keys() != new.keys():
        raise ValueError("Mission comparison requires matching development IDs")
    pairs = []
    for case_id in sorted(old):
        a, b = old[case_id], new[case_id]
        if a["geometry_sha256"] != b["geometry_sha256"]:
            raise ValueError(f"Geometry differs for paired case {case_id}")
        pairs.append(
            {
                "case_id": case_id,
                "geometry_sha256": a["geometry_sha256"],
                "baseline_delivered": a["delivered"],
                "candidate_delivered": b["delivered"],
                "baseline_reason": a["reason"],
                "candidate_reason": b["reason"],
            }
        )
    n = len(pairs)
    k = sum(row["candidate_delivered"] for row in pairs)
    return {
        "cases": n,
        "deliveries": k,
        "delivery_rate": k / n,
        "wilson_95": wilson_delivery_interval(k, n),
        "recovered": [r["case_id"] for r in pairs if r["candidate_delivered"] and not r["baseline_delivered"]],
        "regressed": [r["case_id"] for r in pairs if r["baseline_delivered"] and not r["candidate_delivered"]],
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pairs = compare_missions(json.loads(args.baseline.read_bytes()), json.loads(args.candidate.read_bytes()))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(pairs, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
