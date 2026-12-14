"""Train and pair-score three equal-byte radio protocols on fresh missions."""

# Remote experiment imports and progress output are intentional.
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
RECIPE = PROJECT / "mission-sft.yaml"
VOLUME_NAME = "swarm-telepathy-runs"
PROTOCOLS = ("fixed", "text", "learned")

app = modal.App("swarm-telepathy-mission-code-channel")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": (PERSISTENT / "hf").as_posix(),
          "HF_DATASETS_CACHE": (PERSISTENT / "hf/datasets").as_posix(),
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "TOKENIZERS_PARALLELISM": "false"})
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
        with subprocess.Popen(command, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def verify_rows(rows, tokenizer, template):
    maximum = 0
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["messages"][:-1], chat_template=template, tokenize=False)
        full = tokenizer.apply_chat_template(row["messages"], chat_template=template, tokenize=False)
        expected = prompt + row["messages"][-1]["content"] + "<|im_end|>"
        if not prompt.endswith("<|im_start|>assistant\n") or full != expected:
            raise RuntimeError(f"SFT rendering broke at {row['id']}")
        maximum = max(maximum, len(tokenizer.encode(full, add_special_tokens=False)))
    if not maximum:
        raise RuntimeError("Protocol SFT has no rendered tokens")
    return maximum


@app.function(image=image, cpu=4, memory=16384, volumes={PERSISTENT.as_posix(): volume},
              timeout=1800, retries=0)
def prepare(source, train_scenes, fresh_scenes, calibration_scenes):
    import yaml
    from transformers import AutoTokenizer

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.mission_data import read_jsonl

    run_dir = PERSISTENT / "runs" / f"missioncode-data-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    data = run_dir / "dataset"
    command = [sys.executable, "-m", "swarm_telepathy.mission_code_data", "--out", str(data),
               "--train-scenes-per-site", str(train_scenes), "--fresh-scenes-per-seed", str(fresh_scenes),
               "--calibration-scenes", str(calibration_scenes)]
    provenance = {"mode": "equal_byte_code_data", "status": "started", "source": source, "command": command}
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(command, run_dir / "data.log")
        recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=recipe["model_revision"])
        template = (WORKSPACE / recipe["chat_template"]).read_text(encoding="utf-8")
        lengths = {}
        for protocol in PROTOCOLS:
            rows = read_jsonl(data / f"sft_{protocol}.jsonl")
            lengths[protocol] = {"rows": len(rows), "max_tokens": verify_rows(rows, tokenizer, template)}
            if lengths[protocol]["max_tokens"] > recipe["max_length"]:
                raise RuntimeError(f"{protocol} SFT rows exceed the recipe token cap")
        provenance["preflight"] = lengths
        provenance["dataset_sha256"] = {path.name: sha256(path) for path in sorted(data.iterdir()) if path.is_file()}
        provenance["status"] = "dataset_frozen_and_preflight_passed"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.function(image=image, gpu="H100", cpu=4, memory=16384,
              volumes={PERSISTENT.as_posix(): volume}, timeout=7200,
              startup_timeout=1200, scaledown_window=2, retries=0)
def train_and_score(source, prepared_run, protocol):
    import torch
    import yaml
    from safetensors.torch import load_file

    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol}")
    parent = PERSISTENT / "runs" / prepared_run
    prepared = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
    if prepared["status"] != "dataset_frozen_and_preflight_passed":
        raise RuntimeError("Code-channel dataset must pass preflight")
    data = parent / "dataset"
    if any(sha256(data / name) != digest for name, digest in prepared["dataset_sha256"].items()):
        raise RuntimeError("Frozen protocol dataset changed after preflight")
    run_dir = PERSISTENT / "runs" / f"missioncode-{protocol}-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    checkpoints = run_dir / "checkpoints"
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    template = run_dir / Path(recipe["chat_template"]).name
    shutil.copyfile(WORKSPACE / recipe["chat_template"], template)
    shutil.copyfile(RECIPE, run_dir / "recipe.yaml")
    recipe.update(dataset=[str(data / f"sft_{protocol}.jsonl")], output_dir=str(checkpoints),
                  chat_template=str(template))
    effective = run_dir / "recipe-effective.yaml"
    effective.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    train = ["halo", "launch", "sft", str(effective), "-n", "1"]
    adapter = checkpoints / f"checkpoint-{recipe['max_steps']}"
    score = [sys.executable, "-m", "swarm_telepathy.mission_code_evaluate",
             "--dataset-dir", str(data), "--protocol", protocol, "--adapter", str(adapter),
             "--out", str(run_dir / "paired-fresh"), "--model", recipe["model_name_or_path"],
             "--revision", recipe["model_revision"], "--batch-size", "16"]
    provenance = {"mode": "equal_byte_code_channel_sft", "status": "started", "source": source,
                  "protocol": protocol, "prepared_run": prepared_run,
                  "dataset_sha256": prepared["dataset_sha256"], "commands": {"train": train, "score": score},
                  "recipe_sha256": sha256(run_dir / "recipe.yaml"),
                  "effective_recipe_sha256": sha256(effective), "template_sha256": sha256(template)}
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], run_dir / "gpu.log")
        run(train, run_dir / "training.log")
        state = json.loads((adapter / "trainer_state.json").read_text(encoding="utf-8"))
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        tensors = load_file(adapter / "adapter_model.safetensors")
        if state["global_step"] != recipe["max_steps"] or config["peft_type"] != "LORA":
            raise RuntimeError("Halo did not save the requested code-channel LoRA checkpoint")
        if not tensors or not all(torch.isfinite(tensor).all().item() for tensor in tensors.values()):
            raise RuntimeError("Code-channel adapter has missing or non-finite tensors")
        if not any(tensor.count_nonzero().item() for name, tensor in tensors.items() if ".lora_B." in name):
            raise RuntimeError("Code-channel LoRA B tensors are still zero")
        provenance["adapter_sha256"] = {path.name: sha256(path) for path in
                                       (adapter / "adapter_config.json", adapter / "adapter_model.safetensors")}
        provenance["status"] = "adapter_saved"
        write_json(manifest, provenance)
        volume.commit()
        run(score, run_dir / "scoring.log")
        if not (run_dir / "paired-fresh/comparison.json").is_file():
            raise RuntimeError("Code-channel scorer did not write paired results")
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
def main(train_scenes: int = 100, fresh_scenes: int = 24, calibration_scenes: int = 96):
    if min(train_scenes, fresh_scenes, calibration_scenes) < 1:
        raise ValueError("Scene counts must be positive")
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [root / "modal_mission_code.py", *(path for path in (root / "swarm_telepathy").iterdir()
                                             if path.suffix in {".py", ".yaml", ".jinja"})]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    prepared = prepare.remote(source, train_scenes, fresh_scenes, calibration_scenes)
    print(f"Prepared immutable dataset: /runs/{prepared}", flush=True)
    calls = {protocol: train_and_score.spawn(source, prepared, protocol) for protocol in PROTOCOLS}
    for protocol, call in calls.items():
        result = call.get()
        print(f"{protocol}: /runs/{result} in Modal volume {VOLUME_NAME}", flush=True)
