"""Write role-training recipes and assemble selected specialist adapters for deployment."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

from .delivery_gates import run_gate, validate_phase_gate

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ROLES = ("scout", "explorer", "carrier")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(checkpoints, output, sft_adapter=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    lineage = {}
    weight_file = "adapter_model.safetensors"
    config_file = "adapter_config.json"
    shared_reference = digest(sft_adapter / weight_file) if sft_adapter else None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        for role, checkpoint in zip(ROLES, checkpoints, strict=True):
            if checkpoint is None:
                if sft_adapter is None:
                    raise ValueError(f"{role}: specify a specialist checkpoint or --sft-adapter")
                source = sft_adapter
                record = {"sha256": shared_reference, "config_sha256": digest(source / config_file)}
                lineage[role] = {"stage": "sft", "sha256": shared_reference}
            else:
                metadata = checkpoint / "manifest.json"
                info = json.loads(metadata.read_bytes())
                if (info["model_name_or_path"], info["model_revision"]) != (MODEL, REVISION):
                    raise ValueError(f"{role}: unexpected parent weights")
                if info.get("train_roles") != [role]:
                    raise ValueError(f"{role}: expected a checkpoint from the matching specialist run")
                anchor = info["config_signature"]["initial_assets"]["reference"][weight_file]
                if shared_reference is not None and anchor != shared_reference:
                    raise ValueError(f"{role}: specialist checkpoint has a different SFT reference")
                shared_reference = anchor
                record = info["adapters"][role]
                source = (checkpoint / record["path"]).resolve()
                if not source.is_relative_to(checkpoint.resolve()):
                    raise ValueError(f"{role}: invalid checkpoint path")
                lineage[role] = {"stage": "specialist", "manifest_sha256": digest(metadata)}
            target = stage / "adapters" / role
            target.mkdir(parents=True)
            for name, key in ((config_file, "config_sha256"), (weight_file, "sha256")):
                shutil.copyfile(source / name, target / name)
                if digest(target / name) != record[key]:
                    raise ValueError(f"{role}: {name} differs from checkpoint")
            records[role] = {**record, "path": str(target.relative_to(stage))}
        (stage / "manifest.json").write_text(
            json.dumps(
                {
                    "model_name_or_path": MODEL,
                    "model_revision": REVISION,
                    "adapters": records,
                    "source_manifests": lineage,
                },
                indent=2,
            )
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bundle = commands.add_parser("assemble")
    bundle.add_argument("--sft-adapter", type=Path, help="Retain these warm-start weights for omitted roles")
    for role in ROLES:
        bundle.add_argument("--" + role, type=Path)
    bundle.add_argument("--output", required=True, type=Path)
    gate = commands.add_parser("gate")
    gate.add_argument("--phase", choices=("carrier", "joint"), required=True)
    gate.add_argument("--cases", required=True, type=Path)
    gate.add_argument("--sft-adapter", required=True, type=Path)
    gate.add_argument("--team", type=Path)
    gate.add_argument("--readiness", type=Path)
    gate.add_argument("--device", default="cuda")
    gate.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    gate.add_argument("--batch-size", type=int, default=16)
    gate.add_argument("--output", required=True, type=Path)
    recipe = commands.add_parser("recipe")
    recipe.add_argument("--role", choices=(*ROLES, "joint"), required=True)
    recipe.add_argument("--cases", required=True, type=Path)
    recipe.add_argument("--sft-adapter", required=True, type=Path)
    recipe.add_argument("--run-dir", required=True, type=Path)
    recipe.add_argument("--team", type=Path)
    recipe.add_argument("--readiness", type=Path)
    recipe.add_argument("--groups", type=int, default=128)
    recipe.add_argument("--samples", type=int, default=8)
    recipe.add_argument("--updates", type=int, default=64)
    recipe.add_argument("--seed", type=int, help="Override the distinct default seed for this training stage")
    args = parser.parse_args()
    if args.command == "gate":
        if not run_gate(args):
            raise SystemExit(1)
        return
    if args.command == "assemble":
        assemble([getattr(args, role) for role in ROLES], args.output, args.sft_adapter)
        return
    if args.groups < 1 or args.samples < 2 or args.updates < 1:
        parser.error("Choose positive groups and updates and at least two samples")
    config = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "role": args.role,
        "seed": args.seed if args.seed is not None else 1559 + (*ROLES, "joint").index(args.role),
        "cases": str(args.cases.resolve(strict=True)),
        "prompt_index": str((args.cases.parent / "prompt-index.json").resolve(strict=True)),
        "procedural_cases": True,
        "environment_kwargs": {"deadline_buffer_ticks": 18},
        "procedural_exclusions": str((args.cases.parent / "procedural-exclusions.json").resolve(strict=True)),
        "development_cases": str((args.cases.parent / "development_cases.jsonl").resolve(strict=True)),
        "evaluate_every": min(8, args.updates),
        "reference_adapter": str(args.sft_adapter.resolve(strict=True)),
        "output_dir": str(args.run_dir.resolve()),
        "groups_per_update": args.groups,
        "samples_per_group": args.samples,
        "updates": args.updates,
        "checkpoint_every": min(8, args.updates),
    }
    if args.role == "joint":
        if not (args.team and args.readiness):
            parser.error("Joint training requires --team and --readiness")
        config["readiness_receipt"] = str(args.readiness.resolve(strict=True))
        config["initial_adapters"] = {
            role: str((args.team / "adapters" / role).resolve(strict=True)) for role in ROLES
        }
    elif args.role == "carrier" and args.readiness and not args.team:
        config["readiness_receipt"] = str(args.readiness.resolve(strict=True))
    elif args.team or args.readiness or args.role == "carrier":
        parser.error("Carrier training requires --readiness; joint training requires --team and --readiness")
    if args.readiness:
        paths = {"reference": args.sft_adapter, **{r: Path(p) for r, p in config.get("initial_adapters", {}).items()}}
        weights = {
            r: {f: digest(path / f) for f in ("adapter_config.json", "adapter_model.safetensors")}
            for r, path in paths.items()
        }
        validate_phase_gate(
            json.loads(args.readiness.read_bytes()),
            phase=args.role,
            weights=weights,
            development_sha256=digest(Path(config["development_cases"])),
            panel_sha256=digest(args.cases.with_name("dev_decisions.jsonl")),
        )
    sys.stdout.write(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
