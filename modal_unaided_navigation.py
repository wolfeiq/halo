"""Run the registered unaided grid experiment using the existing private Modal volume."""
# Remote-only imports resolve in the H200 image. The CLI streams receipts to its caller.
# ruff: noqa: PLC0415, T201

import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).parent
REMOTE = "/workspace/swarm_telepathy"
VOLUME = modal.Volume.from_name("swarm-telepathy-runs")
app = modal.App("swarm-telepathy-unaided-navigation-v1")
study = "unaided-navigation-v1"
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/vol/hf", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(
        REPO / "swarm_telepathy",
        REMOTE,
        ignore=["__pycache__/**", "archive/**", "audit/**", "cards/**", "results/**", "test_*.py"],
    )
    .add_local_dir(
        REPO / "swarm_telepathy/results" / study,
        REMOTE + "/results/" + study,
        ignore=["smoke/**", "*.xz", "*.gz", "*.zip", "*.part-*", "**/*.part-*", "archives/**"],
    )
)
volumes = {"/vol": VOLUME}


@app.function(image=image, volumes=volumes, timeout=900)
def check_inputs():
    from swarm_telepathy.delivery_dagger_data import ORIGINAL_TRAIN_SHA256, WARM_START_SHA256
    from swarm_telepathy.delivery_map_training import _receipt
    from swarm_telepathy.delivery_policy_eval import resolve_pinned_snapshot
    from swarm_telepathy.evaluate import BASE_MODEL, BASE_REVISION
    from swarm_telepathy.unaided_stage import OPEN, PROTOCOL, RADIO, RADIO_SHA, REG, STUDY, checked, hash_file, read

    book = json.loads(checked(REG / "protocol-unaided-v1.json", PROTOCOL))
    checked(STUDY / "adapters/checkpoint-612/adapter_model.safetensors", WARM_START_SHA256)
    checked(STUDY / "sft_train.jsonl", ORIGINAL_TRAIN_SHA256)
    checked(RADIO / "adapter_model.safetensors", RADIO_SHA)
    selected = {}
    for seed, record in book["selected_parents"].items():
        checked(Path(record["adapter_path"]) / "adapter_model.safetensors", record["adapter_sha256"])
        receipts = [_receipt(Path(p))["roster_sha256"] for p in record["aggregate"]]
        selected[seed] = {"adapter_sha256": record["adapter_sha256"], "inherited_rosters": receipts}
    expected = read(REG / "roster-registration.json")["rosters"]
    files = list(OPEN.glob("*.jsonl"))
    if {p.stem for p in files} != set(expected) - {"BG", "BN-gazebo", "BN-isaac"}:
        raise ValueError("Remote open roster membership differs")
    for p in files:
        checked(p, expected[p.stem]["sha256"])
    snapshot = resolve_pinned_snapshot(BASE_MODEL, BASE_REVISION)
    return {
        "base_revision": snapshot.name,
        "warm_sha256": WARM_START_SHA256,
        "radio_sha256": RADIO_SHA,
        "parents": selected,
        "open_rosters": len(files),
        "protocol_sha256": PROTOCOL,
        "roster_registration_sha256": hash_file(REG / "roster-registration.json"),
    }


@app.function(image=image, gpu="H200", volumes=volumes, timeout=24 * 3600, retries=0)
def run_seed(arm, seed, pilot=False):
    import torch

    from swarm_telepathy.unaided_stage import ROOT, train_seed, write_json

    start = time.monotonic()
    path = ROOT / f"{arm}-s{seed}" / "attempts" / os.environ.get("MODAL_TASK_ID", str(time.time_ns()))
    path.mkdir(parents=True, exist_ok=False)
    receipt = {"arm": arm, "seed": seed, "gpu": torch.cuda.get_device_name(), "started_unix": time.time()}
    try:
        if "H200" not in receipt["gpu"]:
            raise ValueError("Expected an H200")
        result = train_seed(arm, seed, VOLUME.commit, pilot=pilot)
        receipt["result"] = result
        return result
    except BaseException as exc:
        receipt["error"] = repr(exc)
        raise
    finally:
        receipt["wall_seconds"] = time.monotonic() - start
        write_json(path / "receipt.json", receipt)
        VOLUME.commit()


@app.function(image=image, volumes=volumes, timeout=3600)
def cpu_stage(task):
    from swarm_telepathy.unaided_confirmation import select_carrier
    from swarm_telepathy.unaided_exports import export
    from swarm_telepathy.unaided_stage import ROOT

    if task == "adopt":
        return select_carrier()
    if task == "fit-list":
        return [
            (arm, seed, int(p.name.split("-")[-1]))
            for arm in ("X+", "N")
            for seed in range(1, 4)
            for p in sorted((ROOT / f"{arm}-s{seed}").glob("round-*"))
            if (p / "checkpoint-receipt.json").is_file()
        ]
    if task in ("export-training", "export-blind"):
        result = export(ROOT, task.split("-")[1])
        VOLUME.commit()
        return result
    raise ValueError(task)


@app.function(image=image, gpu="H200", volumes=volumes, timeout=24 * 3600, retries=0, max_containers=6)
def additional_stage(task, arm, seed, number):
    started = time.monotonic()
    import torch

    from swarm_telepathy.unaided_confirmation import anchors, blind_grid
    from swarm_telepathy.unaided_fit import diagnostic
    from swarm_telepathy.unaided_stage import ROOT, write_json

    path = (
        ROOT / "aux-receipts" / f"{task}-{arm}-{seed}-{number}" / os.environ.get("MODAL_TASK_ID", str(time.time_ns()))
    )
    path.mkdir(parents=True, exist_ok=False)
    receipt = {
        "task": task,
        "arm": arm,
        "seed": seed,
        "round": number,
        "gpu": torch.cuda.get_device_name(),
        "started_unix": time.time(),
    }
    try:
        if "H200" not in receipt["gpu"]:
            raise ValueError("Expected H200")
        if task == "control":
            anchors(arm, VOLUME.commit)
        elif task == "fit":
            diagnostic(arm, seed, number, VOLUME.commit)
        elif task == "blind-grid":
            receipt["scores"] = blind_grid(VOLUME.commit)
        else:
            raise ValueError(task)
        receipt["completed"] = True
        return receipt
    except BaseException as exc:
        receipt["error"] = repr(exc)
        raise
    finally:
        receipt["wall_seconds"] = time.monotonic() - started
        write_json(path / "receipt.json", receipt)
        VOLUME.commit()


@app.local_entrypoint()
def main(action: str = "check"):
    if action == "check":
        result = check_inputs.remote()
        target = REPO / ".cache" / study / "remote-inputs.json"
        target.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    elif action in {"controls", "fits", "blind-grid"}:
        if action == "controls":
            jobs = [("control", name, 0, 0) for name in ("cf0", "original", "ceiling")]
        elif action == "fits":
            jobs = [("fit", a, s, r) for a, s, r in cpu_stage.remote("fit-list")]
        else:
            if not (REPO / "swarm_telepathy/results" / study / "final-unaided-lock.json").is_file():
                raise ValueError("Blind grid requires the committed final lock")
            jobs = [("blind-grid", "locked", 0, 0)]
        results = list(additional_stage.starmap(jobs, return_exceptions=True))
        print(results)
        if any(isinstance(v, BaseException) for v in results):
            raise RuntimeError("Stage failed")
    elif action in {"adopt", "export-training", "export-blind"}:
        result = cpu_stage.remote(action)
        dest = (
            REPO / "swarm_telepathy/results" / study / "carrier-pick.json"
            if action == "adopt"
            else REPO / ".cache" / study / (action + "-receipt.json")
        )
        raw = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
        if dest.exists() and dest.read_bytes() != raw:
            raise ValueError("Existing CPU decision differs")
        dest.write_bytes(raw)
        print({k: v for k, v in result.items() if k != "per_case_differences"})
    elif action in {"pilot", "train"}:
        local = REPO / "swarm_telepathy/results" / study
        proof = json.loads((local / "smoke-parity.json").read_bytes())
        if proof["verified_missions"] != 6 or proof["mismatches"] != 0:
            raise ValueError("Native parity is incomplete")
        if action == "pilot":
            print(run_seed.remote("X+", 1, True))
        else:
            results = list(run_seed.starmap([(a, s) for a in ("X+", "N") for s in (1, 2, 3)], return_exceptions=True))
            print(results)
            if any(isinstance(v, BaseException) for v in results):
                raise RuntimeError("One or more seed workers failed; see stage receipts.")
    else:
        raise ValueError("Use check or train")
