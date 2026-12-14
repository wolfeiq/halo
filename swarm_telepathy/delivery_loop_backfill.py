"""Replay v3 trajectories to measure first deviations, oscillations and failure types."""

import argparse
import json
from pathlib import Path

from .delivery_navigation_eval import replay_navigation
from .evaluate import hash_file
from .mission_data import read_jsonl


def backfill(scores, layouts, dev, output, deadline_buffer_ticks):
    for score in sorted(scores.glob("*/*/*.json")):
        if score.stem not in ("correct", "full"):
            continue
        roster = score.parent.parent.name
        cases = dev if roster == "dev" else layouts / f"{roster}.jsonl"
        registration = json.loads((score.parent / "registration.json").read_text())
        if hash_file(cases) != registration["cases_sha256"]:
            raise ValueError(f"Case file digest differs for {score}")
        result = json.loads(score.read_text())
        version = registration["prompt_version"]
        replay_navigation(
            read_jsonl(cases),
            result,
            source_version=version,
            panel_version=version,
            deadline_buffer_ticks=deadline_buffer_ticks,
            build_panel=False,
        )
        for episode in result["episodes"]:
            del episode["decisions"]
        result["source_sha256"] = hash_file(score)
        result["cases_sha256"] = registration["cases_sha256"]
        destination = output / score.relative_to(scores)
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "layouts", "dev", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline-buffer-ticks", type=int, required=True)
    args = parser.parse_args()
    backfill(args.scores, args.layouts, args.dev, args.output, args.deadline_buffer_ticks)


if __name__ == "__main__":
    main()
