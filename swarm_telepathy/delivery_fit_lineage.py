"""Enumerate fit panels for every saved matched-budget carrier checkpoint."""

import argparse
import json
from pathlib import Path

from .delivery_dagger_data import write_json
from .evaluate import hash_file


def _read(path):
    return json.loads(path.read_bytes())


def checkpoint_fit_specs(anchor, budget, arm, *, through=None):
    """Resolve each persisted checkpoint and its cumulative supervised and RL visit sources."""
    prefix = "update-" if arm == "R" else "round-"
    previous = Path(anchor["adapter"])
    previous_digest = anchor["adapter_sha256"]
    if hash_file(previous / "adapter_model.safetensors") != previous_digest:
        raise ValueError("Fit anchor digest differs from its stored weights")
    sources = list(anchor["sources"])
    points = {}
    folders = sorted(budget.glob(prefix + "*"), key=lambda path: int(path.name.removeprefix(prefix)))
    if through is not None:
        folders = [p for p in folders if int(p.name.removeprefix(prefix)) <= through]
    for index, folder in enumerate(folders, 1 if arm == "R" else 2):
        number = int(folder.name.removeprefix(prefix))
        if number != index:
            raise ValueError("Missing or repeated budgeted training round")
        checkpoint = folder / "checkpoint"
        if not checkpoint.is_dir():
            if folder != folders[-1] or arm == "R":
                raise ValueError(f"Missing completed checkpoint {folder}")
            continue
        model_file = checkpoint / "adapter_model.safetensors"
        if arm == "R":
            receipt = _read(folder / "metrics.json")
            if (
                receipt["parent_adapter_sha256"] != previous_digest
                or receipt["identity"]["anchor_sha256"] != anchor["adapter_sha256"]
                or receipt["identity"]["selection_sha256"] != anchor["s5_sha256"]
                or receipt["identity"]["map_format"] != anchor["map_format"]
                or receipt["identity"]["route_plan"] != anchor["plan"]
                or receipt["update"] != number
            ):
                raise ValueError(f"RL fit ancestry differs from the update receipt at {folder}")
            digest = receipt["files"]["checkpoint/adapter_model.safetensors"]
            for name in ("cases.jsonl", "visits.jsonl"):
                if hash_file(folder / name) != receipt["files"][name]:
                    raise ValueError(f"RL fit source differs from the update receipt at {folder}")
            source = {"kind": "rl", "directory": str(folder)}
        else:
            receipt = _read(folder / "checkpoint-receipt.json")
            collection = _read(folder / "collection.json")
            if collection["parent_adapter_sha256"] != previous_digest or collection["round"] != number:
                raise ValueError(f"DAgger fit ancestry differs from the collection receipt at {folder}")
            digest = receipt["adapter_sha256"]
            source = {
                "kind": "dagger",
                "directory": str(folder),
                "behavior_adapter": str(previous),
                "behavior_sha256": previous_digest,
                "beta": collection["beta"],
                "map_format": collection["map_format"],
                "plan": collection["fair_route"],
            }
            expected = [Path(s["directory"]) for s in sources if s["kind"] == "dagger"] + [folder]
            exposures = _read(folder / "exposures.json")["aggregate_sources"]
            if expected != [Path(s["directory"]) for s in exposures] or any(
                hash_file(p / "collection.json") != r["collection_sha256"]
                for p, r in zip(expected, exposures, strict=True)
            ):
                raise ValueError("Fit source ancestry differs from the checkpoint's aggregate")
        if hash_file(model_file) != digest:
            raise ValueError(f"Fit checkpoint diverges from its receipt at {folder}")
        sources = [*sources, source]
        points[folder.name] = {**anchor, "adapter": str(checkpoint), "adapter_sha256": digest, "sources": sources}
        previous, previous_digest = checkpoint, digest
    if through is not None:
        requested = f"update-{through:04d}" if arm == "R" else f"round-{through}"
        if requested not in points:
            raise ValueError(f"No persisted checkpoint for fit point {requested}")
        return points, None
    selection = _read(budget / "selected.json")
    if selection["update"] == 0:
        alias = "anchor"
        chosen = anchor
    else:
        alias = f"update-{selection['update']:04d}" if arm == "R" else f"round-{selection['round']}"
        chosen = points[alias]
    if (
        chosen["adapter_sha256"] != selection["adapter_sha256"]
        or Path(chosen["adapter"]).resolve() != Path(selection["adapter_path"]).resolve()
    ):
        raise ValueError("Selected weights or directory disagree with the registered budget selection point")
    return points, alias


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor-spec", required=True, type=Path)
    p.add_argument("--budget", required=True, type=Path)
    p.add_argument("--arm", choices=("R", "X"), required=True)
    p.add_argument("--through", type=int, help="Verify through this saved update or round before final selection")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    points, alias = checkpoint_fit_specs(_read(args.anchor_spec), args.budget, args.arm, through=args.through)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, spec in points.items():
        write_json(args.output / (name + ".json"), spec)
    write_json(args.output / "index.json", {"selected": alias, "checkpoints": list(points)})
