"""Recompute movement metrics by replaying the archived v1 development traces."""

import argparse
import json
from pathlib import Path

from .delivery_navigation_eval import replay_navigation
from .mission_data import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = read_jsonl(args.cases)
    for source in sorted(args.scores.glob("*/summary.json")):
        summary = json.loads(source.read_bytes())
        out = args.output / source.parent.name
        out.mkdir(exist_ok=True, parents=True)
        for mode in ("full", "correct"):
            result = json.loads((source.parent / f"{mode}.json").read_bytes())
            version = summary["protocol"]
            replay_navigation(cases, result, source_version=version, panel_version=version, build_panel=False)
            (out / f"{mode}.json").write_text(json.dumps(result, indent=2) + "\n")
            summary[mode] = result["summary"]
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
