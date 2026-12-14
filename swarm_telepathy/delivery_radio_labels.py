"""Audit radio answers using only the text available to the policy."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .mission_data import read_jsonl

COMPASS = ("NORTH", "EAST", "SOUTH", "WEST")
FRAME = ("AHEAD", "RIGHT", "BEHIND", "LEFT")


def decode_report(text):
    """Return the command implied by the rounded, printed sensor reading or the radio packet and chart."""
    heading = re.search(r"chassis compass reads (\w+)\.", text)
    if heading:
        offset = re.search(r"turntable points (\d+) degrees (clockwise|counterclockwise)", text)
        reading = re.search(r"cluster is ([+\-\d.]+) degrees", text)
        angle = 90 * COMPASS.index(heading[1]) + int(offset[1]) * (1 if offset[2] == "clockwise" else -1)
        return "scout", COMPASS[math.floor((angle - float(reading[1]) + 45) / 90) % 4]
    packets = re.findall(r"acquired tick (\d+), mast compass (\w+)", text)
    if packets:
        _, bearing = max((int(tick), name) for tick, name in packets)
        chart = re.search(r"same mast faces (\w+)", text)[1]
        stations = dict(re.findall(r"(AHEAD|RIGHT|BEHIND|LEFT)=(AMBER|COBALT|IVORY|JADE)", text))
        return "explorer", stations[FRAME[(COMPASS.index(bearing) - COMPASS.index(chart)) % 4]]
    if "loaded rescue carrier" in text or "grid" in text.lower():
        return None
    raise ValueError("Unrecognized role observation")


def audit(path):
    counts = defaultdict(Counter)
    discrepancies = []
    for row in read_jsonl(path):
        messages = row["messages"]
        if "carrier" in messages[0]["content"].lower():
            continue
        role, decoded = decode_report(messages[1]["content"])
        target = row.get("target_action", messages[-1]["content"])
        counts[role]["examples"] += 1
        counts[role]["correct"] += decoded == target
        if decoded != target:
            discrepancies.append({"messages": messages[:2], "target": target, "decoded": decoded})
    return {"by_role": dict(counts), "discrepancies": discrepancies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = {path.name: audit(path) for path in args.files}
    args.out.write_text(json.dumps(reports, indent=2) + "\n")
    if any(report["discrepancies"] for report in reports.values()):
        raise SystemExit("Some radio labels conflict with policy-visible observations")


if __name__ == "__main__":
    main()
