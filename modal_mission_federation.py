"""Compare local, central and factor-FedAvg mission LoRA checkpoints."""

# Remote experiment imports and progress output are intentional.
# ruff: noqa: PLC0415, T201

import hashlib
import json
import shlex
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

app = modal.App("swarm-telepathy-mission-factor-fedavg")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": (PERSISTENT / "hf").as_posix(),
            "HF_DATASETS_CACHE": (PERSISTENT / "hf/datasets").as_posix(),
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
    timeout=1800,
    retries=0,
)
def prepare(source, a_run, b_run, c_run):
    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.federation import SiteAdapter, aggregate_adapters

    names = {"a": a_run, "b": b_run, "c": c_run}
    if any(not value.startswith("mission-") or "/" in value or "\\" in value for value in names.values()):
        raise ValueError("Every site must name one mission SFT run")
    parents = {site: PERSISTENT / "runs" / run_name for site, run_name in names.items()}
    manifests = {
        site: json.loads((path / "provenance.json").read_text(encoding="utf-8")) for site, path in parents.items()
    }
    if any(
        manifest["status"] != "adapter_reloaded_and_scored" or manifest["site"] != site
        for site, manifest in manifests.items()
    ):
        raise RuntimeError("Each site adapter must be saved and paired-scored under its declared site")
    fresh = {site: sha256(path / "dataset/fresh_cases.jsonl") for site, path in parents.items()}
    if len(set(fresh.values())) != 1:
        raise RuntimeError("Site runs do not share identical frozen fresh cases")
    run_dir = PERSISTENT / "runs" / f"missionfed-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    provenance = {
        "mode": "mission_lora_factor_fedavg",
        "status": "started",
        "source": source,
        "sites": names,
        "fresh_cases_sha256": fresh["a"],
        "method": "weighted_lora_factor_fedavg",
        "local_key_prefixes": [],
    }
    manifest_path = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest_path, provenance)
        site_adapters = {
            site: SiteAdapter(site, parent / "checkpoints/checkpoint-200", 1.0) for site, parent in parents.items()
        }
        for label, members in (("ab", ("a", "b")), ("abc", ("a", "b", "c"))):
            result = aggregate_adapters([site_adapters[site] for site in members], run_dir / label)
            provenance[label] = result
            volume.commit()
        provenance["status"] = "aggregated"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest_path, provenance)
        volume.commit()


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=1800,
    retries=0,
)
def prepare_delta(source, a_run, b_run, c_run):
    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.federation import SiteAdapter, aggregate_delta_adapters

    names = {"a": a_run, "b": b_run, "c": c_run}
    if any(not value.startswith("mission-") or "/" in value or "\\" in value for value in names.values()):
        raise ValueError("Every site must name one mission SFT run")
    parents = {site: PERSISTENT / "runs" / run_name for site, run_name in names.items()}
    manifests = {site: json.loads((path / "provenance.json").read_text(encoding="utf-8"))
                 for site, path in parents.items()}
    if any(manifest["status"] != "adapter_reloaded_and_scored" or manifest["site"] != site
           for site, manifest in manifests.items()):
        raise RuntimeError("Each site adapter must be saved and paired-scored under its declared site")
    fresh = {site: sha256(path / "dataset/fresh_cases.jsonl") for site, path in parents.items()}
    if len(set(fresh.values())) != 1:
        raise RuntimeError("Site runs do not share identical frozen fresh cases")
    run_dir = PERSISTENT / "runs" / f"missiondelta-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    provenance = {
        "mode": "mission_full_delta_fedavg", "status": "started", "source": source,
        "sites": names, "fresh_cases_sha256": fresh["a"],
        "method": "weighted_full_lora_delta_fedavg_rank_expanded", "local_key_prefixes": [],
    }
    manifest_path = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest_path, provenance)
        site_adapters = {site: SiteAdapter(site, parent / "checkpoints/checkpoint-200", 1.0)
                         for site, parent in parents.items()}
        for label, members in (("ab", ("a", "b")), ("abc", ("a", "b", "c"))):
            provenance[label] = aggregate_delta_adapters(
                [site_adapters[site] for site in members], run_dir / label
            )
            volume.commit()
        provenance["status"] = "aggregated"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest_path, provenance)
        volume.commit()


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=16384,
    volumes={PERSISTENT.as_posix(): volume},
    timeout=7200,
    startup_timeout=1200,
    scaledown_window=2,
    retries=0,
)
def score_aggregates(source, prepared_run):
    parent = PERSISTENT / "runs" / prepared_run
    prep = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
    if prep["status"] != "aggregated":
        raise RuntimeError("Factor FedAvg artifacts must be complete before scoring")
    delta = prep["method"] == "weighted_full_lora_delta_fedavg_rank_expanded"
    run_dir = PERSISTENT / "runs" / f"{'missiondelta' if delta else 'missionfed'}-score-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    cases = PERSISTENT / "runs" / prep["sites"]["a"] / "dataset/fresh_cases.jsonl"
    if sha256(cases) != prep["fresh_cases_sha256"]:
        raise RuntimeError("Frozen fresh cases changed after federation preparation")
    provenance = {
        "mode": "mission_delta_fedavg_paired_score" if delta else "mission_factor_fedavg_paired_score",
        "status": "started",
        "source": source,
        "prepared_run": prepared_run,
        "fresh_cases_sha256": sha256(cases),
        "commands": {},
    }
    manifest_path = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest_path, provenance)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], run_dir / "gpu.log")
        for label in ("ab", "abc"):
            adapter = parent / label if delta else parent / label / "a"
            score = [
                sys.executable,
                "-m",
                "swarm_telepathy.mission_evaluate",
                "--compare",
                "--adapter",
                str(adapter),
                "--cases",
                str(cases),
                "--model",
                MODEL,
                "--revision",
                REVISION,
                "--batch-size",
                "16",
                "--out",
                str(run_dir / label),
            ]
            provenance["commands"][label] = score
            run(score, run_dir / f"{label}.log")
            if not (run_dir / label / "comparison.json").is_file():
                raise RuntimeError(f"Factor FedAvg {label} scorer did not write paired results")
            provenance["completed"] = [*provenance.get("completed", []), label]
            write_json(manifest_path, provenance)
            volume.commit()
        provenance["status"] = "aggregates_reloaded_and_scored"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest_path, provenance)
        volume.commit()


@app.local_entrypoint()
def main(a_run: str, b_run: str, c_run: str, delta: bool = False):
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [
        root / "modal_mission_federation.py",
        *(path for path in (root / "swarm_telepathy").iterdir() if path.suffix in {".py", ".yaml", ".jinja"}),
    ]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    prepared = (prepare_delta if delta else prepare).remote(source, a_run, b_run, c_run)
    result = score_aggregates.remote(source, prepared)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
