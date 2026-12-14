"""Run Swarm Telepathy on one Modal H100 using the public Halo image."""

# Keep training imports in the image and send command output to Modal logs.
# ruff: noqa: PLC0415, T201

import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from uuid import uuid4

import modal

WORKSPACE = Path("/workspace")
PERSISTENT = Path("/mnt/swarm")
PROJECT = WORKSPACE / "swarm_telepathy"
CONFIG = PROJECT / "offline-grpo.yaml"
VOLUME_NAME = "swarm-telepathy-runs"
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SMOKE_TIMEOUT = 1200

app = modal.App("swarm-telepathy-halo")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HOPPER_IMAGE)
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


def run_experiment(smoke, source):
    import yaml

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.data import EVAL_SEEDS, TRAIN_SEED

    label = "smoke" if smoke else "full"
    run_dir = PERSISTENT / "runs" / f"{label}-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    template = run_dir / Path(config["chat_template"]).name
    shutil.copyfile(WORKSPACE / config["chat_template"], template)
    shutil.copyfile(CONFIG, run_dir / "recipe.yaml")
    data = run_dir / "dataset"
    checkpoints = run_dir / "checkpoints"
    config.update(dataset=[str(data / "train.jsonl")], output_dir=str(checkpoints), chat_template=str(template))
    if smoke:
        config.update(max_steps=1, warmup_steps=0, gradient_accumulation_steps=1, save_steps=1)
    effective = run_dir / CONFIG.name
    effective.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    generation = [
        sys.executable,
        "-m",
        "swarm_telepathy.data",
        "--out",
        str(data),
        "--train-scenes",
        "4" if smoke else "500",
        "--eval-scenes",
        "1" if smoke else "64",
    ]
    rendering = [
        sys.executable,
        "-m",
        "swarm_telepathy.render_check",
        "--data",
        str(data / "train.jsonl"),
        "--output",
        str(run_dir / "rendering.json"),
    ]
    training = ["halo", "launch", "grpo/offline", str(effective), "-n", "1"]
    provenance = {
        "mode": label,
        "source": source,
        "halo_image": HOPPER_IMAGE,
        "python": sys.version,
        "packages": {
            name: version(name) for name in ("accelerate", "datasets", "halo", "peft", "torch", "transformers")
        },
        "training_seed": config["seed"],
        "training_sampler_seed": config["data_seed"],
        "training_scene_seed": TRAIN_SEED,
        "evaluation_scene_seeds": EVAL_SEEDS,
        "sha256": {path.name: sha256(path) for path in (effective, template, run_dir / "recipe.yaml")},
        "commands": {"data": generation, "render": rendering, "train": training},
        "status": "started",
    }
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], run_dir / "gpu.log")
        run(generation, run_dir / "data.log")
        provenance["dataset_sha256"] = {path.name: sha256(path) for path in sorted(data.glob("*.jsonl"))}
        write_json(manifest, provenance)
        run(rendering, run_dir / "rendering.log")
        rendered = json.loads((run_dir / "rendering.json").read_text(encoding="utf-8"))
        revision = rendered["revision"]
        if (
            rendered["model"] != config["model_name_or_path"]
            or len(revision) != 40
            or not revision.startswith(config["model_revision"])
            or rendered["training_template_sha256"] != sha256(template)
        ):
            raise RuntimeError("The rendering preflight used a different model revision or training template")
        config["model_revision"] = revision
        effective.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        provenance["sha256"][effective.name] = sha256(effective)
        provenance["model_revision"] = revision
        write_json(manifest, provenance)
        volume.commit()
        run(training, run_dir / "training.log")
        adapter, hashes = saved_adapter(checkpoints, config["max_steps"])
        provenance["adapter"] = {"path": str(adapter.relative_to(run_dir)), "sha256": hashes}
        scorer = [
            sys.executable,
            "-m",
            "swarm_telepathy.evaluate",
            "--compare",
            "--adapter",
            str(adapter),
            "--model",
            config["model_name_or_path"],
            "--revision",
            config["model_revision"],
            "--split",
            "fresh",
            "--scenes",
            str(data / "fresh.jsonl"),
            "--seeds",
            *(str(seed) for seed in EVAL_SEEDS),
            "--protocols",
            "code",
            "text",
            "--loss",
            "0.5",
            "--budget",
            "6",
            "--batch-size",
            "8",
            "--out",
            str(run_dir / "paired-fresh"),
        ]
        provenance["commands"]["score"] = scorer
        provenance["status"] = "adapter_saved"
        write_json(manifest, provenance)
        volume.commit()
        run(scorer, run_dir / "scoring.log")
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
    timeout=SMOKE_TIMEOUT,
    startup_timeout=SMOKE_TIMEOUT,
    scaledown_window=2,
    retries=0,
)
def smoke_test(source):
    return run_experiment(smoke=True, source=source)


@app.function(
    image=image, gpu="H100", cpu=2, memory=12288, volumes={PERSISTENT.as_posix(): volume}, timeout=5400, retries=0
)
def train_and_evaluate(source):
    return run_experiment(smoke=False, source=source)


@app.local_entrypoint()
def main(full: bool = False):
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_train.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    task = train_and_evaluate if full else smoke_test
    result = task.remote(source)
    print(f"Results available under /{result} in Modal volume {VOLUME_NAME}.")
