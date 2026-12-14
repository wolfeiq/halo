"""Train a role-conditioned Halo mission adapter and score fresh paired missions."""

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
RECIPE = PROJECT / "mission-sft.yaml"
VOLUME_NAME = "swarm-telepathy-runs"

app = modal.App("swarm-telepathy-mission-sft")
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


def verify_sft_rows(rows, tokenizer, template):
    maximum = 0
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["messages"][:-1], chat_template=template, tokenize=False)
        full = tokenizer.apply_chat_template(row["messages"], chat_template=template, tokenize=False)
        expected = prompt + row["messages"][-1]["content"] + "<|im_end|>"
        if not prompt.endswith("<|im_start|>assistant\n") or full != expected:
            raise RuntimeError(f"Mission SFT rendering broke at {row['id']}")
        maximum = max(maximum, len(tokenizer.encode(full, add_special_tokens=False)))
    if not maximum:
        raise RuntimeError("Mission SFT has no rendered tokens")
    return maximum


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=1800,
    retries=0,
)
def preflight(train_scenes=100, site="central"):
    import yaml
    from transformers import AutoTokenizer

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.mission_data import read_jsonl

    directory = Path("/tmp") / f"mission-preflight-{uuid4().hex[:8]}"
    directory.mkdir()
    run(
        [sys.executable, "-m", "unittest", "swarm_telepathy.test_halo_mission", "-q"],
        directory / "halo-test.log",
    )
    data = directory / "dataset"
    run(
        [
            sys.executable,
            "-m",
            "swarm_telepathy.mission_data",
            "--out",
            str(data),
            "--site",
            site,
            "--train-scenes",
            str(train_scenes),
            "--eval-scenes",
            "1",
        ],
        directory / "data.log",
    )
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=recipe["model_revision"])
    template = (WORKSPACE / recipe["chat_template"]).read_text(encoding="utf-8")
    rows = read_jsonl(data / "sft_train.jsonl")
    max_tokens = verify_sft_rows(rows, tokenizer, template)
    if max_tokens > recipe["max_length"]:
        raise RuntimeError(f"Mission SFT max row {max_tokens} exceeds cap {recipe['max_length']}")
    volume.commit()
    print(f"Mission preflight passed: {len(rows)} rows; maximum {max_tokens} tokens", flush=True)
    return {"rows": len(rows), "max_tokens": max_tokens}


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
def train_and_compare(source, train_scenes=100, eval_scenes=24, site="central"):
    import torch
    import yaml
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.mission_data import read_jsonl

    run_dir = PERSISTENT / "runs" / f"mission-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    data = run_dir / "dataset"
    checkpoints = run_dir / "checkpoints"
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    template = run_dir / Path(recipe["chat_template"]).name
    shutil.copyfile(WORKSPACE / recipe["chat_template"], template)
    shutil.copyfile(RECIPE, run_dir / "recipe.yaml")
    recipe.update(dataset=[str(data / "sft_train.jsonl")], output_dir=str(checkpoints), chat_template=str(template))
    effective = run_dir / RECIPE.name
    effective.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    generate = [
        sys.executable,
        "-m",
        "swarm_telepathy.mission_data",
        "--out",
        str(data),
        "--site",
        site,
        "--train-scenes",
        str(train_scenes),
        "--eval-scenes",
        str(eval_scenes),
    ]
    train = ["halo", "launch", "sft", str(effective), "-n", "1"]
    provenance = {
        "mode": "mission_role_conditioned_sft",
        "status": "started",
        "source": source,
        "train_scenes_per_site": train_scenes,
        "eval_scenes_per_seed": eval_scenes,
        "site": site,
        "commands": {"generate": generate, "train": train},
        "sha256": {
            "recipe.yaml": sha256(run_dir / "recipe.yaml"),
            effective.name: sha256(effective),
            template.name: sha256(template),
        },
    }
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], run_dir / "gpu.log")
        run(generate, run_dir / "data.log")
        provenance["dataset_sha256"] = {path.name: sha256(path) for path in sorted(data.glob("*.jsonl"))}
        tokenizer = AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=recipe["model_revision"])
        rows = read_jsonl(data / "sft_train.jsonl")
        maximum = verify_sft_rows(rows, tokenizer, template.read_text(encoding="utf-8"))
        provenance["preflight"] = {"rows": len(rows), "max_tokens": maximum, "cap": recipe["max_length"]}
        if maximum > recipe["max_length"]:
            raise RuntimeError("Mission SFT row exceeds max_length; increase the cap before training")
        provenance["status"] = "preflight_passed"
        write_json(manifest, provenance)
        volume.commit()
        run(train, run_dir / "training.log")
        adapter = checkpoints / f"checkpoint-{recipe['max_steps']}"
        state = json.loads((adapter / "trainer_state.json").read_text(encoding="utf-8"))
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        weights = adapter / "adapter_model.safetensors"
        tensors = load_file(weights)
        if state["global_step"] != recipe["max_steps"] or config["peft_type"] != "LORA":
            raise RuntimeError("Halo did not save the requested mission LoRA checkpoint")
        if not tensors or not all(torch.isfinite(tensor).all().item() for tensor in tensors.values()):
            raise RuntimeError("Mission adapter has missing or non-finite tensors")
        if not any(tensor.count_nonzero().item() for name, tensor in tensors.items() if ".lora_B." in name):
            raise RuntimeError("Mission LoRA B tensors are still zero")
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
            str(data / "fresh_cases.jsonl"),
            "--model",
            recipe["model_name_or_path"],
            "--revision",
            recipe["model_revision"],
            "--batch-size",
            "16",
            "--out",
            str(run_dir / "paired-fresh"),
        ]
        provenance["commands"]["score"] = score
        run(score, run_dir / "scoring.log")
        if not (run_dir / "paired-fresh/comparison.json").is_file():
            raise RuntimeError("The mission scorer did not write paired results")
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
def main(train_scenes: int = 100, eval_scenes: int = 24, site: str = "central", preflight_only: bool = False):
    if min(train_scenes, eval_scenes) < 1:
        raise ValueError("Scene counts must be positive")
    if site not in ("central", "a", "b", "c"):
        raise ValueError("Site must be central, a, b or c")
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_mission.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    preflight.remote(train_scenes, site)
    if preflight_only:
        return
    result = train_and_compare.remote(source, train_scenes, eval_scenes, site)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
