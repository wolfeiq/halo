"""Run further aggregate DAgger to an inclusive H200 wall-time budget and select by S5."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .delivery_dagger_data import WARM_START_SHA256
from .delivery_score_resume import publish_score
from .evaluate import hash_file


def _read(path):
    return json.loads(path.read_bytes())


def _guard_score(path):
    score = _read(path)
    if not score["revisit_guard"] or not score["legal_mask"] or score["correct"]["missions"] != 256:
        raise ValueError("S5 checkpoint selection needs all 256 correct-dispatch missions with the guard")
    return score["correct"]


def _identity(args):
    return {
        "anchor_sha256": args.anchor_sha256,
        "anchor_collection_sha256": hash_file(args.anchor_collection / "collection.json"),
        "anchor_score_sha256": hash_file(args.anchor_score),
        "selection_sha256": hash_file(args.selection),
        "protocol_sha256": args.protocol_sha256,
        "budget_seconds": args.budget_seconds,
        "map_format": args.map_format,
        "route_plan": args.route_plan,
        "seed_number": args.seed_number,
    }


def _command(module, flags, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("DAgger compute budget exhausted")
    try:
        subprocess.run([sys.executable, "-m", module, *map(str, flags)], check=True, timeout=remaining)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("DAgger compute budget exhausted") from exc


def _durable(directory, digest, deadline):
    if directory is None:
        return
    directory.mkdir(exist_ok=True, parents=True)
    marker = directory / f"dagger-{digest}"
    marker.with_suffix(".waiting").touch()
    timeout = min(deadline, time.monotonic() + 300)
    while not marker.with_suffix(".ack").is_file():
        if time.monotonic() >= timeout:
            if time.monotonic() >= deadline:
                raise TimeoutError("DAgger compute budget exhausted while publishing checkpoint")
            raise RuntimeError("Checkpoint received no durable storage acknowledgement")
        time.sleep(0.25)


def _study(args, clock):
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    identity = _identity(args)
    path = root / "budget.json"
    if path.exists():
        if _read(path)["identity"] != identity:
            raise ValueError("Budget study inputs differ from the original registration")
        if (root / "selected.json").is_file():
            return
    else:
        publish_score(path, {"identity": identity, "started_unix": clock})
    start = clock if args.started_epoch is not None else _read(path)["started_unix"]
    remain = args.budget_seconds - (time.time() - start)
    deadline = time.monotonic() + remain
    if (
        hash_file(args.protocol) != args.protocol_sha256
        or hash_file(args.anchor / "adapter_model.safetensors") != args.anchor_sha256
    ):
        raise ValueError("Budgeted study protocol or anchor adapter checksum differs")
    anchor_score = _guard_score(args.anchor_score)
    if _read(args.anchor_score.parent / "registration.json")["cases_sha256"] != hash_file(args.selection):
        raise ValueError("Anchor score uses different selection cases")
    anchor_reg = _read(args.anchor_score.parent / "registration.json")
    if anchor_reg.get("adapter", anchor_reg.get("adapter_sha256")) != args.anchor_sha256:
        raise ValueError("Anchor S5 score uses different weights")
    selected = {
        "adapter_path": str(args.anchor),
        "adapter_sha256": args.anchor_sha256,
        "deliveries": anchor_score["deliveries"],
        "progress_rate": anchor_score["progress_rate"],
        "update": 0,
        "round": 1,
        "aggregate": [str(args.anchor_collection)],
    }
    common = ["--map-format", args.map_format, "--seed-index", args.seed_number, "--study", args.study]
    if args.route_plan:
        common.append("--plan")
    rounds = []
    aggregate = [args.anchor_collection]
    parent, parent_sha = args.anchor, args.anchor_sha256
    n = 0
    try:
        while (root / f"round-{n + 2}" / "completed.json").is_file() or time.monotonic() < deadline:
            n += 1
            cases_key = f"X-s{args.seed_number}-u{n}"
            cases = args.cases_dir / f"{cases_key}.jsonl"
            # Additional protected waves can be provisioned during an uninterrupted run.
            manifest = args.cases_dir / f"wave-{n}/layout-audit.json"
            if not manifest.is_file():
                raise FileNotFoundError(f"Budgeted DAgger needs registered wave {n} at {manifest}")
            meta = _read(manifest)["rosters"][cases_key]
            output = root / f"round-{n + 1}"
            fitting = [*common, "--round", n + 1, "--directory", output]
            ledger = {
                "round": n + 1,
                "wave": n,
                "units": 4 * n,
                "layouts": cases_key,
                "roster_sha256": meta["file_sha256"],
                "parent_sha256": parent_sha,
                "status": "collection",
                "s5_deliveries": None,
            }
            if (output / "completed.json").exists():
                info = _read(output / "completed.json")
                if info["parent_sha256"] != parent_sha or info["roster_sha256"] != meta["file_sha256"]:
                    raise ValueError("Persisted round belongs to a different roster or parent")
                rounds.append(info)
                parent, parent_sha = output / "checkpoint", info["adapter_sha256"]
                aggregate.append(output)
                if info["s5_deliveries"] is not None and info["s5_deliveries"] > selected["deliveries"]:
                    selected = info["candidate"]
                continue
            rounds.append(ledger)
            if not (output / "collection.json").exists():
                _command(
                    "swarm_telepathy.delivery_map_training",
                    [
                        "collect",
                        *fitting,
                        "--adapter",
                        parent,
                        "--adapter-sha256",
                        parent_sha,
                        "--cases",
                        cases,
                        "--cases-sha256",
                        meta["file_sha256"],
                    ],
                    deadline,
                )
            _durable(args.durability_dir, hash_file(output / "collection.json"), deadline)
            ledger["status"] = "fit"
            if not (output / "checkpoint-receipt.json").exists():
                _command(
                    "swarm_telepathy.delivery_map_training",
                    [
                        "train",
                        *fitting,
                        "--adapter",
                        args.study / "adapters/checkpoint-612",
                        "--adapter-sha256",
                        WARM_START_SHA256,
                        "--aggregate",
                        *aggregate,
                    ],
                    deadline,
                )
            ckpt = _read(output / "checkpoint-receipt.json")
            parent, parent_sha = output / "checkpoint", ckpt["adapter_sha256"]
            ledger["adapter_sha256"] = parent_sha
            _durable(args.durability_dir, parent_sha, deadline)
            aggregate.append(output)
            if (4 * n) // 5 > (4 * (n - 1)) // 5:
                ledger["status"] = "evaluation"
                evaluation = output / "S5-guard"
                if not (evaluation / "summary.json").exists():
                    flags = [
                        "--cases",
                        args.selection,
                        "--output",
                        evaluation,
                        "--adapter",
                        parent,
                        "--adapter-sha256",
                        parent_sha,
                        "--prompt-version",
                        "v3",
                        "--map-format",
                        args.map_format,
                        "--batch-size",
                        1,
                        "--mission-batch-size",
                        1,
                        "--modes",
                        "correct",
                        "--deadline-buffer-ticks",
                        18,
                        "--mask",
                        "--revisit-guard",
                    ]
                    if args.route_plan:
                        flags.extend(["--fair-route", "--route-plan"])
                    _command("swarm_telepathy.delivery_navigation_eval", flags, deadline)
                metric = _guard_score(evaluation / "summary.json")
                candidate = {
                    "adapter_path": str(parent),
                    "adapter_sha256": parent_sha,
                    "deliveries": metric["deliveries"],
                    "progress_rate": metric["progress_rate"],
                    "update": 4 * n,
                    "round": n + 1,
                    "aggregate": list(map(str, aggregate)),
                }
                ledger.update(s5_deliveries=candidate["deliveries"], candidate=candidate)
                if time.monotonic() >= deadline:
                    raise TimeoutError("S5 evaluation did not finish inside the registered budget")
                if candidate["deliveries"] > selected["deliveries"]:
                    selected = candidate
            ledger.update(status="complete", elapsed_seconds=time.time() - start)
            publish_score(output / "completed.json", ledger)
            publish_score(root / "rounds.json", rounds)
            _durable(args.durability_dir, hash_file(output / "completed.json"), deadline)
    except TimeoutError:
        if rounds and rounds[-1]["status"] != "complete":
            rounds[-1]["stopped_during"] = rounds[-1]["status"]
            rounds[-1]["status"] = "budget_exhausted"
    publish_score(root / "rounds.json", rounds)
    publish_score(
        root / "selected.json",
        {
            **selected,
            "budget_seconds": args.budget_seconds,
            "elapsed_seconds": time.time() - start,
            "protocol_sha256": args.protocol_sha256,
            "identity": identity,
        },
    )


def main():
    clock = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "anchor",
        "anchor-collection",
        "cases-dir",
        "selection",
        "anchor-score",
        "output",
        "protocol",
        "study",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--anchor-sha256", required=True)
    parser.add_argument("--seed-number", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--map-format", choices=("F0", "F1", "F2", "F3"), required=True)
    parser.add_argument("--budget-seconds", type=float, required=True)
    parser.add_argument(
        "--started-epoch", type=float, help="UNIX start adjusted for the total billed time across attempts"
    )
    parser.add_argument("--route-plan", action="store_true")
    parser.add_argument("--durability-dir", type=Path)
    args = parser.parse_args()
    if args.budget_seconds <= 0:
        parser.error("Use a positive inclusive compute budget")
    if args.started_epoch is not None and args.started_epoch > time.time():
        parser.error("--started-epoch must not be in the future")
    _study(args, args.started_epoch if args.started_epoch is not None else clock)


if __name__ == "__main__":
    main()
