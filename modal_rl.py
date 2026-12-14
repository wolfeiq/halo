"""Merge the Gate 0 SFT adapter, then run bounded Halo Offline GRPO on one H100."""

# Keep training imports in the image and send command output to Modal logs.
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
RECIPE = PROJECT / "offline-grpo.yaml"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
VOLUME_NAME = "swarm-telepathy-runs"

app = modal.App("swarm-telepathy-sft-to-grpo")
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
        print(shlex.join(command), file=log)
        with subprocess.Popen(
            command, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def adapter_at(checkpoints, step):
    adapter = checkpoints / f"checkpoint-{step}"
    state = json.loads((adapter / "trainer_state.json").read_text(encoding="utf-8"))
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if state["global_step"] != step or config["peft_type"] != "LORA":
        raise RuntimeError(f"Expected a Halo LoRA checkpoint at step {step}: {adapter}")
    weights = adapter / "adapter_model.safetensors"
    return adapter, {
        "adapter_config.json": sha256(adapter / "adapter_config.json"),
        "adapter_model.safetensors": sha256(weights),
    }


@app.function(
    image=image, cpu=4, memory=16384,
    volumes={PERSISTENT.as_posix(): volume}, timeout=1800, retries=0,
)
def merge_sft(source, source_run):
    from halo.checkpoint.tools.adapter_merge import merge_peft_adapter

    if not source_run.startswith("sft-") or "/" in source_run or "\\" in source_run:
        raise ValueError("source_run must be a single SFT run directory name")
    adapter, hashes = adapter_at(PERSISTENT / "runs" / source_run / "checkpoints", 200)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (adapter_config["base_model_name_or_path"], adapter_config.get("revision")) != (MODEL, REVISION):
        raise RuntimeError("The SFT adapter does not target the pinned Qwen model and revision")
    run_dir = PERSISTENT / "runs" / f"rl-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    merged = run_dir / "sft-merged"
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    manifest = run_dir / "provenance.json"
    provenance = {
        "mode": "sft_to_offline_grpo",
        "source": source,
        "source_run": source_run,
        "sft_adapter_sha256": hashes,
        "model": MODEL,
        "revision": REVISION,
        "status": "merging_sft",
    }
    started = monotonic()
    try:
        write_json(manifest, provenance)
        merge_peft_adapter(str(adapter), str(merged), streaming=True, base_revision=REVISION)
        if not (merged / "config.json").is_file() or not list(merged.glob("*.safetensors")):
            raise RuntimeError("The SFT adapter merge did not produce a standalone model")
        provenance["merged_sha256"] = {
            path.name: sha256(path) for path in sorted(merged.glob("*.safetensors"))
        }
        provenance["status"] = "sft_merged"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["merge_elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.function(
    image=image,
    gpu="H100",
    cpu=2,
    memory=12288,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=2400,
    startup_timeout=1200,
    scaledown_window=2,
    retries=0,
)
def train_and_compare(source, run_name, training_seed=1559, merged_run=""):
    import yaml
    from transformers import AutoTokenizer

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.data import EVAL_SEEDS, read_rows
    from swarm_telepathy.render_check import verify_rows

    run_dir = PERSISTENT / "runs" / run_name
    if merged_run:
        if not merged_run.startswith("rl-") or "/" in merged_run or "\\" in merged_run:
            raise ValueError("merged_run must be a single RL run directory name")
        interrupted_run = None
        if run_dir.exists():
            # Modal can restart a function after GPU preemption even with retries=0.
            # Keep the interrupted artifacts and train in a new directory.
            interrupted_run = run_name
            run_name = f"rl-{uuid4().hex[:12]}"
            run_dir = PERSISTENT / "runs" / run_name
        parent = PERSISTENT / "runs" / merged_run
        parent_provenance = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
        if "merged_sha256" not in parent_provenance:
            raise RuntimeError("The requested parent run has no completed SFT merge")
        run_dir.mkdir(parents=True)
        merged = parent / "sft-merged"
        provenance = {
            "mode": "sft_to_offline_grpo_repeat",
            "source_run": parent_provenance["source_run"],
            "merged_from": merged_run,
            "merged_sha256": parent_provenance["merged_sha256"],
            "model": MODEL,
            "revision": REVISION,
            "status": "sft_merged",
        }
        if interrupted_run:
            provenance["restarted_after_preemption"] = interrupted_run
    else:
        merged = run_dir / "sft-merged"
        provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    manifest = run_dir / "provenance.json"
    if provenance["status"] != "sft_merged":
        raise RuntimeError("Refusing GRPO without a completed SFT merge")
    provenance["training_source"] = source
    provenance["training_seed"] = training_seed
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    if (recipe["model_name_or_path"], recipe["model_revision"]) != (MODEL, REVISION):
        raise RuntimeError("The GRPO recipe no longer targets the pinned Qwen model")
    recipe["seed"] = training_seed
    recipe["data_seed"] = training_seed
    template = run_dir / Path(recipe["chat_template"]).name
    shutil.copyfile(WORKSPACE / recipe["chat_template"], template)
    shutil.copyfile(RECIPE, run_dir / "recipe.yaml")
    data = run_dir / "dataset"
    checkpoints = run_dir / "checkpoints"
    recipe.update(
        model_name_or_path=str(merged), dataset=[str(data / "train.jsonl")],
        output_dir=str(checkpoints), chat_template=str(template),
    )
    recipe.pop("model_revision")
    effective = run_dir / RECIPE.name
    effective.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    data_cmd = [
        sys.executable, "-m", "swarm_telepathy.data", "--out", str(data),
        "--train-scenes", "500", "--eval-scenes", "64",
    ]
    train = ["halo", "launch", "grpo/offline", str(effective), "-n", "1"]
    provenance["commands"] = {"data": data_cmd, "train": train}
    provenance["sha256"] = {
        "recipe.yaml": sha256(run_dir / "recipe.yaml"),
        effective.name: sha256(effective),
        template.name: sha256(template),
    }
    provenance["status"] = "started_grpo"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(data_cmd, run_dir / "data.log")
        provenance["dataset_sha256"] = {path.name: sha256(path) for path in sorted(data.glob("*.jsonl"))}
        tokenizer = AutoTokenizer.from_pretrained(str(merged))
        prompt_max, completion_max = verify_rows(
            read_rows(data / "train.jsonl"), tokenizer, template.read_text(encoding="utf-8")
        )
        if prompt_max > recipe["max_prompt_length"] or completion_max > recipe["max_completion_length"]:
            raise RuntimeError(f"GRPO token caps would clip {prompt_max}/{completion_max}")
        provenance["preflight"] = {
            "max_prompt_tokens": prompt_max, "max_completion_tokens": completion_max,
            "chat_template_sha256": sha256(template),
        }
        write_json(manifest, provenance)
        volume.commit()
        run(train, run_dir / "training.log")
        adapter, hashes = adapter_at(checkpoints, recipe["max_steps"])
        provenance["rl_adapter"] = {"path": str(adapter.relative_to(run_dir)), "sha256": hashes}
        provenance["status"] = "rl_adapter_saved"
        write_json(manifest, provenance)
        volume.commit()
        for shield in (False, True):
            label = "paired-fresh-shielded" if shield else "paired-fresh"
            score = [
                sys.executable, "-m", "swarm_telepathy.evaluate", "--compare", "--adapter", str(adapter),
                "--model", str(merged), "--split", "fresh", "--scenes", str(data / "fresh.jsonl"),
                "--seeds", *(str(seed) for seed in EVAL_SEEDS),
                "--protocols", "code", "text", "--loss", "0.5", "--budget", "6",
                "--batch-size", "8", "--out", str(run_dir / label),
            ]
            if shield:
                score.append("--grounding-shield")
            provenance["commands"]["score_shielded" if shield else "score"] = score
            run(score, run_dir / f"{label}.log")
            if not (run_dir / label / "comparison.json").is_file():
                raise RuntimeError(f"The paired scorer did not write {label}/comparison.json")
        provenance["status"] = "rl_adapter_reloaded_and_scored"
        return run_name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["grpo_elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.local_entrypoint()
def main(source_run: str = "sft-4e070143e6da", merged_run: str = "", training_seed: int = 1559):
    if training_seed < 0:
        raise ValueError("training_seed must be nonnegative")
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_rl.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    run_name = f"rl-{uuid4().hex[:12]}" if merged_run else merge_sft.remote(source, source_run)
    result = train_and_compare.remote(source, run_name, training_seed, merged_run)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
