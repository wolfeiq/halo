"""Bounded H100 scripted-expert warm-up and paired Gate 0 scoring."""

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
RECIPE = PROJECT / "sft-warmup.yaml"
RUN_TIMEOUT = 1800
VOLUME_NAME = "swarm-telepathy-runs"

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

app = modal.App("swarm-telepathy-sft-warmup")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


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


def saved_adapter(checkpoints, step):
    import torch
    from safetensors.torch import load_file

    adapter = checkpoints / f"checkpoint-{step}"
    state = json.loads((adapter / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] != step:
        raise RuntimeError(f"Expected a Halo checkpoint from step {step}, got {state['global_step']}")
    config_path = adapter / "adapter_config.json"
    weights_path = adapter / "adapter_model.safetensors"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["peft_type"] != "LORA":
        raise RuntimeError(f"Halo did not save a PEFT LoRA adapter at {adapter}")
    tensors = load_file(weights_path)
    if not tensors or not all(torch.isfinite(tensor).all().item() for tensor in tensors.values()):
        raise RuntimeError(f"Missing or non-finite LoRA weights at {weights_path}")
    if not any(tensor.count_nonzero().item() for name, tensor in tensors.items() if ".lora_B." in name):
        raise RuntimeError(f"LoRA B weights at {weights_path} are still zero after training")
    return adapter, {path.name: sha256(path) for path in (config_path, weights_path)}


@app.function(
    image=image,
    gpu="H100",
    cpu=2,
    memory=12288,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=RUN_TIMEOUT,
    startup_timeout=1200,
    scaledown_window=2,
    retries=0,
)
def train_and_compare(source):
    import yaml

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.data import EVAL_SEEDS

    run_dir = PERSISTENT / "runs" / f"sft-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume swarm-telepathy-runs: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    template = run_dir / Path(recipe["chat_template"]).name
    shutil.copyfile(WORKSPACE / recipe["chat_template"], template)
    shutil.copyfile(RECIPE, run_dir / "recipe.yaml")
    data = run_dir / "dataset"
    checkpoints = run_dir / "checkpoints"
    recipe.update(dataset=[str(data / "sft_train.jsonl")], output_dir=str(checkpoints), chat_template=str(template))
    effective = run_dir / RECIPE.name
    effective.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    data_cmd = [
        sys.executable, "-m", "swarm_telepathy.data", "--out", str(data),
        "--train-scenes", "500", "--eval-scenes", "8",
    ]
    preflight = [
        sys.executable, "-m", "swarm_telepathy.render_check", "--data", str(data / "train.jsonl"),
        "--output", str(run_dir / "rendering.json"),
    ]
    train = ["halo", "launch", "sft", str(effective), "-n", "1"]
    provenance = {
        "mode": "scripted_expert_sft_warmup",
        "source": source,
        "status": "started",
        "max_steps": recipe["max_steps"],
        "sha256": {"recipe.yaml": sha256(run_dir / "recipe.yaml"), template.name: sha256(template)},
        "commands": {"data": data_cmd, "preflight": preflight, "train": train},
    }
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], run_dir / "gpu.log")
        run(data_cmd, run_dir / "data.log")
        provenance["dataset_sha256"] = {
            path.name: sha256(path) for path in sorted(data.glob("*.jsonl"))
        }
        run(preflight, run_dir / "preflight.log")
        rendered = json.loads((run_dir / "rendering.json").read_text(encoding="utf-8"))
        if (
            rendered["model"] != recipe["model_name_or_path"]
            or rendered["revision"] != recipe["model_revision"]
            or rendered["training_template_sha256"] != sha256(template)
        ):
            raise RuntimeError("The SFT model revision or training template failed preflight")
        provenance["sha256"][effective.name] = sha256(effective)
        provenance["status"] = "preflight_passed"
        write_json(manifest, provenance)
        volume.commit()
        run(train, run_dir / "training.log")
        adapter, hashes = saved_adapter(checkpoints, recipe["max_steps"])
        provenance["adapter"] = {"path": str(adapter.relative_to(run_dir)), "sha256": hashes}
        provenance["status"] = "adapter_saved"
        write_json(manifest, provenance)
        volume.commit()
        score = [
            sys.executable, "-m", "swarm_telepathy.evaluate", "--compare", "--adapter", str(adapter),
            "--model", recipe["model_name_or_path"], "--revision", recipe["model_revision"],
            "--split", "fresh", "--scenes", str(data / "fresh.jsonl"),
            "--seeds", *(str(seed) for seed in EVAL_SEEDS),
            "--protocols", "code", "text", "--loss", "0.5", "--budget", "6",
            "--batch-size", "8", "--out", str(run_dir / "paired-fresh"),
        ]
        provenance["commands"]["score"] = score
        run(score, run_dir / "scoring.log")
        if not (run_dir / "paired-fresh/comparison.json").is_file():
            raise RuntimeError("The paired scorer did not write comparison.json")
        provenance["status"] = "adapter_reloaded_and_scored"
        return str(run_dir.relative_to(PERSISTENT))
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
    cpu=2,
    memory=12288,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=1200,
    startup_timeout=1200,
    scaledown_window=2,
    retries=0,
)
def score_larger(source, parent_run, grounding_shield=False):
    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.data import EVAL_SEEDS

    if not parent_run.startswith("sft-") or "/" in parent_run or "\\" in parent_run:
        raise ValueError("score_run must be a single SFT run directory name")
    parent = PERSISTENT / "runs" / parent_run
    adapter, hashes = saved_adapter(parent / "checkpoints", 200)
    run_dir = PERSISTENT / "runs" / f"score-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    data = run_dir / "dataset"
    data_cmd = [
        sys.executable, "-m", "swarm_telepathy.data", "--out", str(data),
        "--train-scenes", "1", "--eval-scenes", "64",
    ]
    score = [
        sys.executable, "-m", "swarm_telepathy.evaluate", "--compare", "--adapter", str(adapter),
        "--model", "Qwen/Qwen3-4B-Instruct-2507", "--revision", "cdbee75f17c01a7cc42f958dc650907174af0554",
        "--split", "fresh", "--scenes", str(data / "fresh.jsonl"),
        "--seeds", *(str(seed) for seed in EVAL_SEEDS),
        "--protocols", "code", "text", "--loss", "0.5", "--budget", "6",
        "--batch-size", "8", "--out", str(run_dir / "paired-fresh"),
    ]
    if grounding_shield:
        score.append("--grounding-shield")
    provenance = {
        "mode": "sft_large_paired_score",
        "source": source,
        "parent_run": parent_run,
        "grounding_shield": grounding_shield,
        "adapter_sha256": hashes,
        "status": "started",
        "commands": {"data": data_cmd, "score": score},
    }
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(data_cmd, run_dir / "data.log")
        provenance["fresh_scenes_sha256"] = sha256(data / "fresh.jsonl")
        write_json(manifest, provenance)
        volume.commit()
        run(score, run_dir / "scoring.log")
        if not (run_dir / "paired-fresh/comparison.json").is_file():
            raise RuntimeError("The paired scorer did not write comparison.json")
        provenance["status"] = "adapter_reloaded_and_scored"
        return str(run_dir.relative_to(PERSISTENT))
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.local_entrypoint()
def main(score_run: str = "", grounding_shield: bool = False):
    if grounding_shield and not score_run:
        raise ValueError("--grounding-shield requires --score-run")
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_sft.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    result = (
        score_larger.remote(source, score_run, grounding_shield)
        if score_run else train_and_compare.remote(source)
    )
    print(f"Results available under /{result} in Modal volume swarm-telepathy-runs.")
