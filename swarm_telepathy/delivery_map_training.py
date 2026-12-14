"""Collect, warm up and fit matched v5 map-format carrier policies with Halo."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .delivery_dagger import registered_cases
from .delivery_dagger_data import (
    FIXED_LOOP_BETAS,
    ORIGINAL_TRAIN_SHA256,
    PAIR_SEEDS,
    WARM_START_SHA256,
    collect_visits,
    training_examples,
    write_json,
)
from .delivery_dagger_sft import build_chooser, train_checkpoint
from .delivery_data import build_memory_demonstrations
from .delivery_evaluation import ACTION_CLASSES
from .delivery_map_training_data import carrier_observation, collection_health
from .evaluate import hash_file
from .mission_data import read_jsonl, write_jsonl


def _receipt(directory):
    receipt = json.loads((directory / "collection.json").read_bytes())
    for name in ("cases.jsonl", "visits.jsonl", "episodes.jsonl"):
        if hash_file(directory / name) != receipt["files"][name]:
            raise ValueError(f"Collection member {name} differs from its stored digest")
    if receipt["roster_sha256"] != receipt["files"]["cases.jsonl"]:
        raise ValueError("Collection roster differs from its registration")
    return receipt


def _collect(args, transform):
    if args.directory.exists():
        raise FileExistsError(args.directory)
    package = registered_cases(args.cases, args.cases_sha256, args.arm)
    choose = build_chooser(args.adapter, 16, plan=args.plan)
    beta = FIXED_LOOP_BETAS[min(args.round, len(FIXED_LOOP_BETAS)) - 1]
    seed = PAIR_SEEDS[args.seed_index - 1]
    visits, episodes = collect_visits(
        package["cases"], choose, args.arm, args.round, seed, transform=transform, beta=beta
    )
    with TemporaryDirectory(dir=args.directory.parent) as tmp:
        stage = Path(tmp) / "collected"
        stage.mkdir()
        copyfile(args.cases, stage / "cases.jsonl")
        write_jsonl(stage / "visits.jsonl", visits)
        write_jsonl(stage / "episodes.jsonl", episodes)
        write_json(
            stage / "collection.json",
            {
                **package["audit"],
                "arm": args.arm,
                "map_format": args.map_format,
                "fair_route": args.plan,
                "round": args.round,
                "parent_adapter_sha256": args.adapter_sha256,
                "beta": beta,
                "takeover_seed": seed,
                "expert_takeovers": sum(row["expert_takeover"] for row in visits),
                "visited": len(visits),
                "delivered": sum(row["delivered"] for row in episodes),
                "files": {p.name: hash_file(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(args.directory)


def _health(args):
    control = _receipt(args.reference_collection)
    plan = _receipt(args.directory)
    if (
        control["roster_sha256"] != plan["roster_sha256"]
        or control["takeover_seed"] != plan["takeover_seed"]
        or control.get("map_format", "F0") != plan["map_format"]
        or not plan["fair_route"]
        or control.get("fair_route", False)
    ):
        raise ValueError("Planning health requires matching C and P collections")
    result = collection_health(
        read_jsonl(args.directory / "visits.jsonl"),
        read_jsonl(args.reference_collection / "visits.jsonl"),
        [c["case_id"] for c in read_jsonl(args.directory / "cases.jsonl")],
    )
    result.update(
        plan_collection_sha256=hash_file(args.directory / "collection.json"),
        control_collection_sha256=hash_file(args.reference_collection / "collection.json"),
    )
    write_json(args.directory / "collection-health.json", result)


def _fit(args, transform):
    original_path = args.study / "sft_train.jsonl"
    if hash_file(original_path) != ORIGINAL_TRAIN_SHA256:
        raise ValueError("Original demonstration digest disagrees with the registered warm start")
    source = read_jsonl(original_path)
    originals = build_memory_demonstrations(read_jsonl(args.study / "train_cases.jsonl"), source, prompt_version="v3")
    sources = list(args.aggregate)
    local_receipt = args.directory / "collection.json"
    if local_receipt.is_file() and (args.directory / "visits.jsonl").is_file():
        sources.append(args.directory)
    if len({p.resolve() for p in sources}) != len(sources):
        raise ValueError("Aggregate repeats a collection")
    warmup = args.command == "warmup"
    if warmup and (not args.plan or args.round != 1 or sources or args.epochs != 1):
        raise ValueError("Route warmup requires original demonstrations only, in a single epoch")
    if len(sources) != (0 if warmup else args.round):
        raise ValueError("Supply the initial DAgger collection and every additional round in order")
    used_rosters = set()
    aggregate, lineage = [], []
    for number, directory in enumerate(sources, start=1):
        receipt = _receipt(directory)
        if (
            receipt["arm"] != args.arm
            or receipt.get("round", number) != number
            or receipt.get("map_format", "F0") != args.map_format
            or receipt.get("fair_route", False) != args.plan
            or receipt["takeover_seed"] != PAIR_SEEDS[args.seed_index - 1]
            or receipt["beta"] != FIXED_LOOP_BETAS[min(number, len(FIXED_LOOP_BETAS)) - 1]
            or receipt["roster_sha256"] in used_rosters
        ):
            raise ValueError("DAgger aggregate lineage differs from its registered seed, format, role, or round")
        used_rosters.add(receipt["roster_sha256"])
        if args.plan and number == 1:
            health = json.loads((directory / "collection-health.json").read_bytes())
            if not health["passed"] or health["plan_collection_sha256"] != hash_file(directory / "collection.json"):
                raise ValueError("Route-format collection must first pass its matched health check")
        if number == 1 and args.round == 1 and receipt["parent_adapter_sha256"] != args.adapter_sha256:
            raise ValueError("Initial collection and fit require identical parent weights")
        rows = read_jsonl(directory / "visits.jsonl")
        aggregate.extend(rows)
        lineage.append(
            {
                "directory": str(directory),
                "round": number,
                "collection_sha256": hash_file(directory / "collection.json"),
                "files": receipt["files"],
                "visited": len(rows),
            }
        )
    if (warmup or not args.plan or args.round > 1) and args.adapter_sha256 != WARM_START_SHA256:
        raise ValueError("This aggregate fits from the registered step-612 adapter")
    examples, counts = training_examples(
        originals,
        aggregate,
        PAIR_SEEDS[args.seed_index - 1],
        weight_disagreement=True,
        plan=args.plan,
        transform=transform,
    )
    radio = (*ACTION_CLASSES["scout"], *ACTION_CLASSES["explorer"])
    source_radio = {json.dumps(r["messages"], sort_keys=True) for r in source if r["messages"][-1]["content"] in radio}
    trained_radio, ordered = set(), sha256()
    for role, prompt, target in examples:
        rendered = json.dumps([*prompt, {"role": "assistant", "content": target}], sort_keys=True)
        ordered.update((rendered + "\n").encode())
        if role != "carrier":
            trained_radio.add(rendered)
    if (
        source_radio != trained_radio
        or len(trained_radio) != 512
        or len(source) != 3670
        or counts["original_exposures_per_epoch"] != 9780
    ):
        raise ValueError("Original exposures or rendered radio prompts and targets differ")
    counts.update(
        aggregate_sources=lineage,
        map_format=args.map_format,
        fair_route=args.plan,
        epochs=args.epochs,
        byte_identical_original_radio_rows=len(trained_radio),
        ordered_training_messages_sha256=ordered.hexdigest(),
        radio_messages_sha256=sha256(("\n".join(sorted(trained_radio)) + "\n").encode()).hexdigest(),
    )
    args.directory.mkdir(exist_ok=True, parents=True)
    if not local_receipt.is_file():
        write_json(
            local_receipt,
            {"warmup": warmup, "fit_only": True, "sources": lineage, "original_sha256": ORIGINAL_TRAIN_SHA256},
        )
    write_json(args.directory / "exposures.json", counts)
    train_checkpoint(args, args.directory, args.adapter, args.adapter_sha256, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "train", "warmup", "health"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--seed-index", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--map-format", choices=("F0", "F1", "F2", "F3"), required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--cases-sha256")
    parser.add_argument("--aggregate", type=Path, nargs="*", default=[])
    parser.add_argument("--reference-collection", type=Path)
    parser.add_argument("--epochs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.batch_size, args.learning_rate, args.gradient_accumulation_steps = 32, 3e-5, 1
    args.arm = f"{'P' if args.plan else 'C'}-s{args.seed_index}"
    if args.round < 1 or hash_file(args.adapter / "adapter_model.safetensors") != args.adapter_sha256:
        raise ValueError("Invalid training round or unverified parent adapter")
    args.directory.parent.mkdir(parents=True, exist_ok=True)
    transform = partial(carrier_observation, map_format=args.map_format, plan=args.plan)
    if args.command == "collect":
        _collect(args, transform)
    elif args.command == "health":
        if args.reference_collection is None:
            parser.error("--reference-collection is required for health")
        _health(args)
    else:
        _fit(args, transform)


if __name__ == "__main__":
    main()
