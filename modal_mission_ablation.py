"""Score message removal and failed-role controls for one mission LoRA adapter."""

# Remote experiment imports and progress output are intentional.
# ruff: noqa: PLC0415, T201

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic
from uuid import uuid4

import modal

WORKSPACE = Path("/workspace")
PERSISTENT = Path("/mnt/swarm")
PROJECT = WORKSPACE / "swarm_telepathy"
VOLUME_NAME = "swarm-telepathy-runs"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

app = modal.App("swarm-telepathy-mission-ablations")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": (PERSISTENT / "hf").as_posix(), "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(Path(__file__).with_name("swarm_telepathy"), PROJECT.as_posix(), ignore=["**/__pycache__/**"])
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
def score_ablations(source, sft_run):
    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.evaluate import TransformerPolicy
    from swarm_telepathy.mission import case_from_dict
    from swarm_telepathy.mission_data import read_jsonl
    from swarm_telepathy.mission_evaluate import paired_results, run_cases, save_run

    if not sft_run.startswith("mission-") or "/" in sft_run or "\\" in sft_run:
        raise ValueError("sft_run must be one mission SFT run directory")
    parent = PERSISTENT / "runs" / sft_run
    parent_manifest = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
    if parent_manifest["status"] != "adapter_reloaded_and_scored":
        raise RuntimeError("Mission SFT must have a reloaded adapter and paired score")
    cases_path = parent / "dataset/fresh_cases.jsonl"
    adapter = parent / "checkpoints/checkpoint-200"
    run_dir = PERSISTENT / "runs" / f"missionablate-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    provenance = {
        "mode": "mission_adapter_ablation",
        "status": "started",
        "source": source,
        "parent_run": sft_run,
        "case_sha256": sha256(cases_path),
        "adapter_sha256": {
            path.name: sha256(path)
            for path in (adapter / "adapter_config.json", adapter / "adapter_model.safetensors")
        },
    }
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        cases = [case_from_dict(row) for row in read_jsonl(cases_path)]
        policy = TransformerPolicy(MODEL, REVISION, str(adapter), 16, "auto", 0.0, 80)
        reference = read_jsonl(parent / "paired-fresh/adapter/rollouts.jsonl")
        if {row["case_id"] for row in reference} != {case.id for case in cases}:
            raise RuntimeError("Original paired score has different fresh cases")
        results = {"case_sha256": provenance["case_sha256"], "adapter_sha256": provenance["adapter_sha256"]}
        conditions = (
            ("no_message", True, ()),
            ("no_scout", False, ("scout",)),
            ("no_explorer", False, ("explorer",)),
            ("no_manipulator", False, ("manipulator",)),
        )
        for label, no_message, absent in conditions:
            rows = run_cases(cases, "model", policy, no_message=no_message, absent=absent)
            results[label] = {
                "score": save_run(run_dir, label, rows),
                "paired_vs_full": paired_results(reference, rows),
            }
            write_json(run_dir / "comparison.json", results)
            provenance["completed"] = [*provenance.get("completed", []), label]
            write_json(manifest, provenance)
            volume.commit()
        provenance["status"] = "ablations_scored"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.local_entrypoint()
def main(sft_run: str):
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_mission_ablation.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    result = score_ablations.remote(source, sft_run)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
