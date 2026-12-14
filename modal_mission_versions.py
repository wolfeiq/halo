"""Score one updated robot amid older federated adapters after radio reconnection."""

# Remote experiment imports and progress output are intentional.
# ruff: noqa: PLC0415, T201

import hashlib
import json
import shlex
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from uuid import uuid4

import modal

WORKSPACE = Path("/workspace")
PERSISTENT = Path("/mnt/swarm")
PROJECT = WORKSPACE / "swarm_telepathy"
VOLUME_NAME = "swarm-telepathy-runs"

app = modal.App("swarm-telepathy-mission-version-skew")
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
    image=image, gpu="H100", cpu=4, memory=16384,
    volumes={PERSISTENT.as_posix(): volume}, timeout=5400,
    startup_timeout=1200, scaledown_window=2, retries=0,
)
def score_versions(source, federation_run, site_run, central_run=None):
    sys.path.insert(0, str(WORKSPACE))
    from swarm_telepathy.mission import case_from_dict
    from swarm_telepathy.mission_data import read_jsonl, write_jsonl

    inputs = ((federation_run, "missionfed-"), (site_run, "mission-"))
    if central_run is not None:
        inputs = (*inputs, (central_run, "mission-"))
    if any(not name.startswith(prefix) or "/" in name or "\\" in name for name, prefix in inputs):
        raise ValueError("Version score needs one federation run and one local site run")
    parent = PERSISTENT / "runs" / federation_run
    prepared = json.loads((parent / "provenance.json").read_text(encoding="utf-8"))
    if prepared["status"] != "aggregated" or not all(label in prepared for label in ("ab", "abc")):
        raise RuntimeError("Both aggregated adapter generations must be complete")
    cases = PERSISTENT / "runs" / site_run / "dataset/fresh_cases.jsonl"
    if sha256(cases) != prepared["fresh_cases_sha256"]:
        raise RuntimeError("Version-skew cases differ from the frozen federation cases")
    if central_run is not None:
        central_parent = PERSISTENT / "runs" / central_run
        central_provenance = json.loads((central_parent / "provenance.json").read_text(encoding="utf-8"))
        if (central_provenance["status"] != "adapter_reloaded_and_scored"
                or sha256(central_parent / "dataset/fresh_cases.jsonl") != sha256(cases)):
            raise RuntimeError("Central adapter or its frozen fresh cases do not match the federation run")
    old = (PERSISTENT / "runs" / central_run / "checkpoints/checkpoint-200") if central_run else parent / "ab/a"
    new = parent / "abc/a"
    run_dir = PERSISTENT / "runs" / f"missionversions-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    original_cases = [case_from_dict(row) for row in read_jsonl(cases)]
    if not original_cases or any(case.outage_ticks for case in original_cases):
        raise RuntimeError("Version-skew source cases must be nonempty and have no preexisting outages")
    outage_cases = run_dir / "fresh_outage_cases.jsonl"
    write_jsonl(outage_cases, (asdict(replace(case, outage_ticks=(3, 4))) for case in original_cases))
    command = [sys.executable, "-m", "swarm_telepathy.mission_mixed", "--cases", str(outage_cases),
               "--out", str(run_dir / "paired-fresh"), "--reference-adapter", str(old),
               "--scout-adapter", str(old), "--explorer-adapter", str(new),
               "--manipulator-adapter", str(old), "--batch-size", "16"]
    provenance = {
        "mode": "central_vs_one_abc_explorer" if central_run else "ab_vs_one_abc_explorer",
        "status": "started", "source": source,
        "federation_run": federation_run, "site_run": site_run, "central_run": central_run,
        "source_cases_sha256": sha256(cases), "outage_cases_sha256": sha256(outage_cases),
        "radio_condition": "50% loss, 12-byte budget, delay up to 1 tick, outage at ticks 3-4",
        "command": command,
    }
    manifest = run_dir / "provenance.json"
    started = monotonic()
    try:
        write_json(manifest, provenance)
        with (run_dir / "scoring.log").open("w", encoding="utf-8", buffering=1) as log:
            print(shlex.join(command), flush=True)
            with subprocess.Popen(command, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
        if not (run_dir / "paired-fresh/comparison.json").is_file():
            raise RuntimeError("Version-skew scorer did not write paired results")
        provenance["status"] = "versions_reloaded_and_scored"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.local_entrypoint()
def main(federation_run: str, site_run: str, central_run: str = ""):
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [root / "modal_mission_versions.py", *(path for path in (root / "swarm_telepathy").iterdir()
                                                 if path.suffix in {".py", ".yaml", ".jinja"})]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    result = score_versions.remote(source, federation_run, site_run, central_run or None)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
