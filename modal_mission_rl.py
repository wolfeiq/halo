"""Merge mission SFT, train Halo Offline GRPO on team rewards, and pair-score."""

# Remote training imports and progress output are intentional.
# ruff: noqa: PLC0415, T201

import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic
from uuid import uuid4

import modal

WORKSPACE = Path("/workspace")
PERSISTENT = Path("/mnt/swarm")
PROJECT = WORKSPACE / "swarm_telepathy"
RECIPE = PROJECT / "mission-rl.yaml"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
VOLUME_NAME = "swarm-telepathy-runs"

app = modal.App("swarm-telepathy-mission-offline-grpo")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": (PERSISTENT / "hf").as_posix(),
            "HF_DATASETS_CACHE": (PERSISTENT / "hf/datasets").as_posix(),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(Path(__file__).with_name("swarm_telepathy"), PROJECT.as_posix(), ignore=["**/__pycache__/**"])
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(command, log_path):
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        print(shlex.join(command), flush=True)
        with subprocess.Popen(
            command,
            cwd=WORKSPACE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=2400,
    retries=0,
)
def merge_and_prepare(source, sft_run, max_groups_per_case=18):
    import yaml
    from transformers import AutoTokenizer

    from halo.checkpoint.tools.adapter_merge import merge_peft_adapter

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.data import read_rows
    from swarm_telepathy.render_check import verify_rows

    if not sft_run.startswith("mission-") or "/" in sft_run or "\\" in sft_run:
        raise ValueError("sft_run must be one mission SFT run directory")
    parent = PERSISTENT / "runs" / sft_run
    parent_provenance = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
    if parent_provenance["status"] != "adapter_reloaded_and_scored":
        raise RuntimeError("Mission SFT adapter must be saved, reloaded and paired-scored first")
    adapter = parent / "checkpoints/checkpoint-200"
    adapter_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (adapter_config.get("base_model_name_or_path"), adapter_config.get("revision")) != (MODEL, REVISION):
        raise RuntimeError("Mission SFT adapter does not target the pinned Qwen model")
    prepared = PERSISTENT / "runs" / f"missionrl-prep-{uuid4().hex[:12]}"
    prepared.mkdir(parents=True)
    merged = prepared / "sft-merged"
    manifest = prepared / "provenance.json"
    provenance = {
        "mode": "mission_counterfactual_offline_grpo_prep",
        "status": "started",
        "source": source,
        "sft_run": sft_run,
        "sft_adapter_sha256": {
            path.name: sha256(path)
            for path in (adapter / "adapter_config.json", adapter / "adapter_model.safetensors")
        },
    }
    started = monotonic()
    try:
        write_json(manifest, provenance)
        merge_peft_adapter(str(adapter), str(merged), streaming=True, base_revision=REVISION)
        if not (merged / "config.json").is_file() or not list(merged.glob("*.safetensors")):
            raise RuntimeError("Mission SFT merge did not produce a standalone model")
        provenance["merged_sha256"] = {path.name: sha256(path) for path in sorted(merged.glob("*.safetensors"))}
        data = prepared / "dataset"
        data.mkdir()
        train_cases = data / "train_cases.jsonl"
        shutil.copyfile(parent / "dataset/train_cases.jsonl", train_cases)
        fresh_cases = data / "fresh_cases.jsonl"
        shutil.copyfile(parent / "dataset/fresh_cases.jsonl", fresh_cases)
        generate = [
            sys.executable,
            "-m",
            "swarm_telepathy.mission_rl_data",
            "--cases",
            str(train_cases),
            "--out",
            str(data / "train.jsonl"),
            "--max-groups-per-case",
            str(max_groups_per_case),
        ]
        run(generate, prepared / "data.log")
        recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
        if (recipe["model_name_or_path"], recipe["model_revision"]) != (MODEL, REVISION):
            raise RuntimeError("Mission RL recipe no longer targets the pinned Qwen checkpoint")
        template = prepared / Path(recipe["chat_template"]).name
        shutil.copyfile(WORKSPACE / recipe["chat_template"], template)
        shutil.copyfile(RECIPE, prepared / "recipe.yaml")
        tokenizer = AutoTokenizer.from_pretrained(str(merged))
        prompt_max, completion_max = verify_rows(
            read_rows(data / "train.jsonl"), tokenizer, template.read_text(encoding="utf-8")
        )
        if prompt_max > recipe["max_prompt_length"] or completion_max > recipe["max_completion_length"]:
            raise RuntimeError(f"Mission RL token caps would clip {prompt_max}/{completion_max}")
        provenance["preflight"] = {"max_prompt_tokens": prompt_max, "max_completion_tokens": completion_max}
        provenance["dataset_sha256"] = {path.name: sha256(path) for path in sorted(data.glob("*.jsonl"))}
        provenance["sha256"] = {"recipe.yaml": sha256(prepared / "recipe.yaml"), template.name: sha256(template)}
        provenance["status"] = "prepared"
        return prepared.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=16384,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=5400,
    startup_timeout=1200,
    scaledown_window=2,
    retries=0,
)
def train_and_compare(source, prepared_run, training_seed=1559):
    import torch
    import yaml
    from safetensors.torch import load_file

    parent = PERSISTENT / "runs" / prepared_run
    parent_provenance = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
    if parent_provenance["status"] != "prepared":
        raise RuntimeError("Mission RL requires completed merge and data preflight")
    run_dir = PERSISTENT / "runs" / f"missionrl-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    recipe["seed"] = training_seed
    recipe["data_seed"] = training_seed
    recipe.update(
        model_name_or_path=str(parent / "sft-merged"),
        dataset=[str(parent / "dataset/train.jsonl")],
        output_dir=str(run_dir / "checkpoints"),
        chat_template=str(parent / "qwen3-4b-dispatch.jinja"),
    )
    recipe.pop("model_revision")
    effective = run_dir / RECIPE.name
    effective.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    train = ["halo", "launch", "grpo/offline", str(effective), "-n", "1"]
    manifest = run_dir / "provenance.json"
    provenance = {
        "mode": "mission_counterfactual_offline_grpo",
        "status": "started",
        "source": source,
        "prepared_run": prepared_run,
        "sft_run": parent_provenance["sft_run"],
        "merged_sha256": parent_provenance["merged_sha256"],
        "training_seed": training_seed,
        "dataset_sha256": parent_provenance["dataset_sha256"],
        "commands": {"train": train},
        "sha256": {effective.name: sha256(effective)},
    }
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], run_dir / "gpu.log")
        run(train, run_dir / "training.log")
        adapter = run_dir / "checkpoints" / f"checkpoint-{recipe['max_steps']}"
        state = json.loads((adapter / "trainer_state.json").read_text(encoding="utf-8"))
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        weights = adapter / "adapter_model.safetensors"
        tensors = load_file(weights)
        if state["global_step"] != recipe["max_steps"] or config["peft_type"] != "LORA":
            raise RuntimeError("Halo did not save the requested mission RL adapter")
        if not tensors or not all(torch.isfinite(tensor).all().item() for tensor in tensors.values()):
            raise RuntimeError("Mission RL adapter has missing or non-finite tensors")
        if not any(tensor.count_nonzero().item() for name, tensor in tensors.items() if ".lora_B." in name):
            raise RuntimeError("Mission RL LoRA B tensors are still zero")
        provenance["adapter"] = {
            "path": str(adapter.relative_to(run_dir)),
            "sha256": {path.name: sha256(path) for path in (adapter / "adapter_config.json", weights)},
        }
        provenance["status"] = "adapter_saved"
        write_json(manifest, provenance)
        volume.commit()
        score = [
            sys.executable,
            "-m",
            "swarm_telepathy.mission_evaluate",
            "--compare",
            "--adapter",
            str(adapter),
            "--cases",
            str(parent / "dataset/fresh_cases.jsonl"),
            "--model",
            str(parent / "sft-merged"),
            "--batch-size",
            "16",
            "--out",
            str(run_dir / "paired-fresh"),
        ]
        provenance["commands"]["score"] = score
        run(score, run_dir / "scoring.log")
        if not (run_dir / "paired-fresh/comparison.json").is_file():
            raise RuntimeError("Mission RL scorer did not write paired results")
        provenance["status"] = "adapter_reloaded_and_scored"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.local_entrypoint()
def main(sft_run: str, training_seed: int = 1559, max_groups_per_case: int = 18):
    if training_seed < 0 or max_groups_per_case < 1:
        raise ValueError("Training seed must be nonnegative and group cap positive")
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_mission_rl.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    prepared = merge_and_prepare.remote(source, sft_run, max_groups_per_case)
    result = train_and_compare.remote(source, prepared, training_seed)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
