"""Score a mixed local-adapter fleet against the central fleet on frozen missions."""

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

app = modal.App("swarm-telepathy-mission-mixed-fleet")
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
def score_fleet(source, central_run, a_run, b_run, c_run):
    names = {"central": central_run, "a": a_run, "b": b_run, "c": c_run}
    if any(not value.startswith("mission-") or "/" in value or "\\" in value for value in names.values()):
        raise ValueError("Every fleet member must name a mission SFT run")
    parents = {site: PERSISTENT / "runs" / name for site, name in names.items()}
    manifests = {site: json.loads((path / "provenance.json").read_text(encoding="utf-8")) for site, path in parents.items()}
    if any(item["status"] != "adapter_reloaded_and_scored" for item in manifests.values()) or any(
        manifests[site]["site"] != site for site in ("a", "b", "c")
    ):
        raise RuntimeError("Each fleet member must have a reloaded, paired-scored SFT adapter")
    cases = parents["central"] / "dataset/fresh_cases.jsonl"
    hashes = {site: sha256(path / "dataset/fresh_cases.jsonl") for site, path in parents.items()}
    if len(set(hashes.values())) != 1:
        raise RuntimeError("Fleet members do not share identical frozen fresh cases")
    adapters = {site: path / "checkpoints/checkpoint-200" for site, path in parents.items()}
    run_dir = PERSISTENT / "runs" / f"missionmixed-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    print(f"Modal volume {VOLUME_NAME}: /{run_dir.relative_to(PERSISTENT)}", flush=True)
    command = [
        sys.executable, "-m", "swarm_telepathy.mission_mixed", "--cases", str(cases),
        "--out", str(run_dir / "paired-fresh"), "--reference-adapter", str(adapters["central"]),
        "--scout-adapter", str(adapters["a"]), "--explorer-adapter", str(adapters["b"]),
        "--manipulator-adapter", str(adapters["c"]), "--batch-size", "16",
    ]
    provenance = {
        "mode": "mixed_role_adapters_vs_central", "status": "started", "source": source,
        "sites": names, "fresh_cases_sha256": hashes["central"], "command": command,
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
            raise RuntimeError("Mixed-fleet scorer did not write paired results")
        provenance["status"] = "adapters_reloaded_and_scored"
        return run_dir.name
    except Exception as error:
        provenance["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        provenance["elapsed_seconds"] = round(monotonic() - started, 3)
        write_json(manifest, provenance)
        volume.commit()


@app.local_entrypoint()
def main(central_run: str, a_run: str, b_run: str, c_run: str):
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inputs = [root / "modal_mission_mixed.py", *(path for path in (root / "swarm_telepathy").iterdir()
                                              if path.suffix in {".py", ".yaml", ".jinja"})]
    source = {"git_commit": revision, "sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(inputs)}}
    result = score_fleet.remote(source, central_run, a_run, b_run, c_run)
    print(f"Results available under /runs/{result} in Modal volume {VOLUME_NAME}.")
