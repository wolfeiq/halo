"""Run one registered carrier seed through DAgger, selection, and confirmation on an H200."""

import gc
import gzip
import json
import shutil
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from .delivery_dagger_data import PAIR_SEEDS, WARM_START_SHA256, write_json
from .delivery_map_training import _fit
from .delivery_map_training_data import carrier_observation
from .evaluate import hash_file
from .mission_data import write_jsonl
from .unaided_grid import RADIO_SHA, Roles, roll
from .unaided_registration import PROTOCOL, checked, read

VOL = Path("/vol")
STUDY_VOLUME = VOL / "private-unaided-navigation-v1"
OPEN = STUDY_VOLUME / "open"
# A separate output root keeps the learned-dispatch engineering pilot out of every official aggregate.
ROOT = STUDY_VOLUME / "v5-expert-dispatch"
STUDY = VOL / "private-delivery-balanced-v1/study"
RADIO = VOL / "private-carrier-nav-v4/C-s3/round-1/checkpoint"
REG = Path(__file__).parent / "results/unaided-navigation-v1"


def release():
    gc.collect()
    torch.cuda.empty_cache()


def load_roster(name):
    if name not in read(REG / "roster-registration.json")["rosters"] or name.startswith(("BN-", "BG")):
        raise ValueError(f"Unregistered or sealed roster {name}")
    h = read(REG / "roster-registration.json")["rosters"][name]["sha256"]
    return [json.loads(line) for line in checked(OPEN / (name + ".jsonl"), h).splitlines()]


def evidence(path, rows):
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=5) as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def score(directory, adapter, sha, name, mode):
    dest = directory / f"{name}-{mode}"
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "receipt.json"
    if receipt.exists():
        row = read(receipt)
        if row["adapter_sha256"] != sha or row["trace_sha256"] != hash_file(dest / "missions.jsonl.gz"):
            raise ValueError("Existing score differs from its receipt")
        return row
    roles = Roles(RADIO, adapter, sha)
    episodes, _, metrics = roll(load_roster(name), roles, mode)
    evidence(dest / "missions.jsonl.gz", episodes)
    row = {
        "adapter_sha256": sha,
        "controller": mode,
        "roster": name,
        "protocol_sha256": PROTOCOL,
        "roles": roles.identity,
        "trace_sha256": hash_file(dest / "missions.jsonl.gz"),
        **metrics,
    }
    write_json(receipt, row)
    return row


def collection(directory, group, number, arm, seed, parent, sha):
    path = OPEN / (group + ".jsonl")
    cases = load_roster(group)
    roles = Roles(RADIO, parent, sha)
    episodes, visits, _ = roll(cases, roles, "raw", arm=arm, seed=seed, number=number)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, directory / "cases.jsonl")
    write_jsonl(directory / "visits.jsonl", visits)
    write_jsonl(directory / "episodes.jsonl", episodes)
    meta = {
        "arm": f"C-s{seed}",
        "study_arm": arm,
        "round": number,
        "map_format": "F0",
        "fair_route": False,
        "parent_adapter_sha256": sha,
        "takeover_seed": PAIR_SEEDS[seed - 1],
        "beta": 0.05,
        "injection_probability": 0.15 if arm == "N" else 0,
        "injected": sum(v["injection"] for v in visits),
        "visited": len(visits),
        "roles": roles.identity,
        "radio_dispatch": "v5-expert",
        "roster_sha256": hash_file(path),
        "files": {n: hash_file(directory / n) for n in ("cases.jsonl", "visits.jsonl", "episodes.jsonl")},
    }
    write_json(directory / "collection.json", meta)


def train_seed(arm, seed, commit, pilot=False, *, through_round=None):
    start = time.monotonic()
    protocol = json.loads(checked(REG / "protocol-unaided-v1.json", PROTOCOL))
    par = protocol["selected_parents"][str(seed)]
    warm = STUDY / "adapters/checkpoint-612"
    checked(warm / "adapter_model.safetensors", WARM_START_SHA256)
    checked(RADIO / "adapter_model.safetensors", RADIO_SHA)
    parent = Path(par["adapter_path"])
    sha = par["adapter_sha256"]
    checked(parent / "adapter_model.safetensors", sha)
    lineage = list(map(Path, par["aggregate"]))
    root = ROOT / f"{arm}-s{seed}"
    anchor = score(root / "parent", parent, sha, "S6", "raw")
    high = anchor["delivered"]
    stale = 0
    selected = None
    for r in range(1, 7):
        directory = root / f"round-{r}"
        number = par["round"] + r
        if not (directory / "collection.json").exists():
            release()
            collection(directory, f"{arm}-s{seed}-r{r}", number, arm, seed, parent, sha)
            commit()
        meta = read(directory / "collection.json")
        if meta["radio_dispatch"] != "v5-expert":
            raise ValueError("DAgger collection requires verified expert dispatch")
        if (meta["study_arm"], meta["parent_adapter_sha256"], meta["round"]) != (arm, sha, number):
            raise ValueError("Prior collection identity mismatch")
        if not (directory / "checkpoint-receipt.json").exists():
            release()
            args = SimpleNamespace(
                study=STUDY,
                aggregate=lineage,
                directory=directory,
                command="train",
                plan=False,
                round=number,
                epochs=1,
                map_format="F0",
                arm=f"C-s{seed}",
                seed_index=seed,
                adapter=warm,
                adapter_sha256=WARM_START_SHA256,
                batch_size=32,
                gradient_accumulation_steps=1,
                learning_rate=3e-5,
            )
            _fit(args, partial(carrier_observation, map_format="F0", plan=False))
            commit()
        ck = read(directory / "checkpoint-receipt.json")
        parent = directory / "checkpoint"
        sha = ck["adapter_sha256"]
        checked(parent / "adapter_model.safetensors", sha)
        lineage.append(directory)
        release()
        metrics = score(directory, parent, sha, "S6", "raw")
        stale = 0 if metrics["delivered"] > high else stale + 1
        high = max(high, metrics["delivered"])
        if selected is None or metrics["delivered"] > selected["delivered"]:
            selected = {
                **metrics,
                "round": r,
                "path": str(parent),
                "absolute_round": number,
                "aggregate": [str(p) for p in lineage],
            }
        print(f"{arm} seed {seed} round {r}: {metrics['delivered']}/256; patience {stale}", flush=True)  # noqa: T201
        commit()
        if pilot or r == through_round:
            return {
                "pilot": pilot,
                "arm": arm,
                "seed": seed,
                "round": r,
                "s6_deliveries": metrics["delivered"],
                "worker_seconds": time.monotonic() - start,
            }
        if stale == 2:
            break
    write_json(root / "selected.json", selected)
    commit()
    for name in ("K6-dev", "K6-tight"):
        for mode in ("raw", "mask", "guard"):
            release()
            score(root / "confirmation", Path(selected["path"]), selected["adapter_sha256"], name, mode)
            commit()
    return {
        "arm": arm,
        "seed": seed,
        "adapter_sha256": selected["adapter_sha256"],
        "round": selected["round"],
        "s6_deliveries": selected["delivered"],
        "worker_seconds": time.monotonic() - start,
    }
