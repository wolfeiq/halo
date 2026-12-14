"""Collect one DAgger rollout or train its aggregated carrier policy using Halo."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .delivery_dagger_data import (
    EXCLUSIONS_SHA256,
    FIXED_LOOP_ARMS,
    LAYOUT_SEED,
    MATCHED_ARMS,
    ORIGINAL_TRAIN_SHA256,
    PROMPTS,
    collect_visits,
    parent_adapter,
    round_dir,
    round_seed,
    takeover_probability,
    training_examples,
    write_json,
)
from .delivery_dagger_sft import build_chooser, train_checkpoint
from .delivery_data import build_memory_demonstrations, case_footprints
from .delivery_evaluation import ACTION_CLASSES
from .delivery_procedural import ProceduralCases
from .evaluate import hash_file
from .mission_data import read_jsonl, write_jsonl


def _allocate(args):
    if args.exclusions is None or hash_file(args.exclusions) != EXCLUSIONS_SHA256:
        raise ValueError("Supply the registered 312-case hash-only split exclusions")
    exclusions = json.loads(args.exclusions.read_bytes())
    allocator = ProceduralCases(exclusions, seed=LAYOUT_SEED)
    if args.round > 1:
        previous = round_dir(args.root, args.arm, args.round - 1)
        allocator.load_state_dict(json.loads((previous / "allocator.json").read_bytes()))
    package = allocator.generate(update=args.round, count=256, difficulty=1)
    if len({case["geometry_sha256"] for case in package["cases"]}) != 256 or any(
        case["geometry_sha256"] in exclusions["footprints"] for case in package["cases"]
    ):
        raise ValueError("Duplicate or excluded training geometry")
    package["audit"]["exclusions_file_sha256"] = EXCLUSIONS_SHA256
    return package, allocator.state_dict()


def registered_cases(path, expected, arm):
    if path is None or not expected or hash_file(path) != expected:
        raise ValueError("Supply the registered per-round training cases and their expected SHA-256")
    cases = read_jsonl(path)
    if len(cases) != 256 or any(case["split"] != "train" for case in cases):
        raise ValueError("Each fixed-loop round requires 256 registered training layouts")
    seeds = [case["seed"] for case in cases]
    footprints = set()
    for case in cases:
        shapes = case_footprints(case)
        if case["geometry_sha256"] != shapes[0] or sorted(shapes) != case["footprints"]:
            raise ValueError("Training layout geometry differs from its stored footprints")
        footprints.update(shapes)
    closed = sum(case["settings"]["changed"] for case in cases)
    expected_closed = 192 if arm in ("Dg", "E") else 128
    if len(set(seeds)) != 256 or len(footprints) != 512 or closed != expected_closed:
        raise ValueError("Training layout seeds, gate variant footprints or closed-gate balance differ")
    return {
        "cases": cases,
        "audit": {
            "cases": len(cases),
            "case_seeds": seeds,
            "unique_case_seeds": len(set(seeds)),
            "unique_gate_variant_footprints": len(footprints),
            "closed_cases": closed,
            "roster_sha256": expected,
            "deadline_buffer_ticks": 18,
        },
    }


def _collect(args, directory, adapter, digest):
    if directory.exists():
        raise FileExistsError(f"DAgger round already exists at {directory}")
    fixed_loop = args.arm in FIXED_LOOP_ARMS
    allocator = None
    if fixed_loop:
        package = registered_cases(args.cases, args.cases_sha256, args.arm)
    else:
        package, allocator = _allocate(args)
    choices = build_chooser(adapter, args.batch_size or 16, plan=args.arm.startswith("P-s"))
    seed = round_seed(args.arm, args.round)
    rows, episodes = collect_visits(package["cases"], choices, args.arm, args.round, seed)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "collected"
        stage.mkdir()
        write_jsonl(stage / "visits.jsonl", rows)
        if fixed_loop:
            copyfile(args.cases, stage / "cases.jsonl")
        else:
            write_jsonl(stage / "cases.jsonl", package["cases"])
        write_jsonl(stage / "episodes.jsonl", episodes)
        if allocator is not None:
            write_json(stage / "allocator.json", allocator)
        write_json(
            stage / "collection.json",
            {
                **package["audit"],
                "arm": args.arm,
                "parent_adapter_sha256": digest,
                "beta": takeover_probability(args.arm, args.round),
                "takeover_seed": seed,
                "expert_takeovers": sum(row["expert_takeover"] for row in rows),
                "visited": len(rows),
                "delivered": sum(e["delivered"] for e in episodes),
                "files": {p.name: hash_file(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(directory)


def _train(args, directory, adapter, digest):
    path = args.study / "sft_train.jsonl"
    if hash_file(path) != ORIGINAL_TRAIN_SHA256:
        raise ValueError("The original demonstration file differs from the balanced SFT study")
    originals = read_jsonl(path)
    source_rows = originals
    fixed_loop = args.arm in FIXED_LOOP_ARMS
    if PROMPTS[args.arm] != "v1":
        originals = build_memory_demonstrations(
            read_jsonl(args.study / "train_cases.jsonl"), originals, prompt_version=PROMPTS[args.arm]
        )
    aggregate = []
    for number in range(1, args.round + 1):
        previous = round_dir(args.root, args.arm, number)
        receipt = json.loads((previous / "collection.json").read_bytes())
        if receipt["arm"] != args.arm or receipt["beta"] != takeover_probability(args.arm, number):
            raise ValueError("Collection arm or takeover probability differs from registration")
        if receipt["parent_adapter_sha256"] != parent_adapter(args.study, args.root, args.arm, number)[1]:
            raise ValueError("Collection adapter differs from its scheduled rollout policy")
        path = previous / "visits.jsonl"
        if receipt["files"][path.name] != hash_file(path):
            raise ValueError("Collection hash changed after rollout")
        aggregate.extend(read_jsonl(path))
    examples, counts = training_examples(
        originals,
        aggregate,
        round_seed(args.arm, args.round),
        weight_disagreement=fixed_loop,
        plan=args.arm.startswith("P-s"),
    )
    if fixed_loop:
        radio = (*ACTION_CLASSES["scout"], *ACTION_CLASSES["explorer"])
        counts["byte_identical_original_radio_rows"] = sum(
            row["messages"][-1]["content"] in radio for row in originals
        )
        if (
            counts["byte_identical_original_radio_rows"] != 512
            or counts["original_unique_rows"] != 3670
            or counts["original_exposures_per_epoch"] != 9780
        ):
            raise ValueError("Original demonstration or exposure counts differ from the registered panel")
    if args.arm in MATCHED_ARMS:
        source_radio = {
            json.dumps(row["messages"], sort_keys=True)
            for row in source_rows
            if row["messages"][-1]["content"] in radio
        }
        trained_radio = set()
        exposures_hash = sha256()
        for role, prompt, target in examples:
            messages = [*prompt, {"role": "assistant", "content": target}]
            serialized = json.dumps(messages, sort_keys=True)
            exposures_hash.update((serialized + "\n").encode())
            if role in ("scout", "explorer"):
                trained_radio.add(serialized)
        if trained_radio != source_radio or len(source_radio) != 512:
            raise ValueError("Rendered training radio requests or assistant outputs differ from the original 512")
        counts["radio_messages_sha256"] = sha256(("\n".join(sorted(trained_radio)) + "\n").encode()).hexdigest()
        counts["ordered_training_messages_sha256"] = exposures_hash.hexdigest()
    write_json(directory / "exposures.json", counts)
    train_checkpoint(args, directory, adapter, digest, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "train"))
    parser.add_argument("--arm", choices=PROMPTS, required=True)
    parser.add_argument("--round", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--exclusions", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--cases-sha256")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.arm in MATCHED_ARMS and args.round != 1:
        parser.error("Matched P and C arms have one round")
    if (args.arm in ("Ds2", "Dg") and args.round != 1) or (args.arm == "E" and args.round > 2):
        parser.error("Ds2 and Dg have one round, and E has at most two")
    if args.arm not in FIXED_LOOP_ARMS and args.round > 3:
        parser.error("Arms A and B have only three rounds")
    if (
        args.arm in FIXED_LOOP_ARMS
        and args.command == "train"
        and (
            args.batch_size not in (None, 32)
            or args.epochs != 1
            or args.gradient_accumulation_steps != 1
            or args.learning_rate != 3e-5
        )
    ):
        parser.error("The fixed loop requires batch size 32, LR 3e-5 and one aggregate epoch")
    directory = round_dir(args.root, args.arm, args.round)
    adapter, digest = parent_adapter(args.study, args.root, args.arm, args.round, training=args.command == "train")
    if args.command == "collect":
        _collect(args, directory, adapter, digest)
    else:
        _train(args, directory, adapter, digest)


if __name__ == "__main__":
    main()
