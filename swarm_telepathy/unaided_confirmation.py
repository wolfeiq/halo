"""Verify the paired selection decision, score anchor policies, and enforce the blind evaluation lock."""

import json
from pathlib import Path

from .evaluate import BASE_REVISION, hash_file
from .unaided_analysis import adoption, episodes
from .unaided_grid import Roles, roll
from .unaided_registration import checked, read
from .unaided_stage import PROTOCOL, RADIO, RADIO_SHA, REG, ROOT, evidence, load_roster, release, score, write_json

ORDER = ("new-raw", "new-guard", "cf0-raw", "qwen-raw", "ceiling")


def select_carrier():
    for s in (1, 2, 3):
        for arm in ("X+", "N"):
            root = ROOT / f"{arm}-s{s}"
            selected = read(root / "selected.json")
            checked(Path(selected["path"]) / "adapter_model.safetensors", selected["adapter_sha256"])
            for name in ("K6-dev", "K6-tight"):
                ids = {c["case_id"] for c in load_roster(name)}
                for mode in ("raw", "mask", "guard"):
                    p = root / "confirmation" / f"{name}-{mode}"
                    receipt = read(p / "receipt.json")
                    if (
                        receipt["protocol_sha256"] != PROTOCOL
                        or receipt["adapter_sha256"] != selected["adapter_sha256"]
                    ):
                        raise ValueError(f"Confirmation identity differs in {p}")
                    checked(p / "missions.jsonl.gz", receipt["trace_sha256"])
                    if set(episodes(p / "missions.jsonl.gz")) != ids:
                        raise ValueError(f"Confirmation IDs differ in {p}")
    return adoption(ROOT)


def anchors(control, commit):
    original = control == "original"
    sha = "original-" + BASE_REVISION if original else RADIO_SHA
    path = None if original else RADIO
    modes = ("ceiling",) if control == "ceiling" else ("raw", "mask", "guard")
    for name in ("K6-dev", "K6-tight"):
        for mode in modes:
            release()
            score(ROOT / "controls" / control, path, sha, name, mode)
            commit()


def blind_grid(commit):
    lock = read(REG / "final-unaided-lock.json")
    pick = read(REG / "carrier-pick.json")
    if lock["carrier_sha256"] != pick["adapter_sha256"] or lock["protocol_sha256"] != PROTOCOL:
        raise ValueError("Final lock differs from selected carrier or protocol")
    checked(Path(pick["path"]) / "adapter_config.json", lock["carrier_config_sha256"])
    reference = lock["frozen_radio_and_base_identity"]
    for name, digest in reference["adapters"]["shared"].items():
        checked(RADIO / name, digest)
    for path, sha in lock["grid_sources"].items():
        checked(Path("/workspace") / path, sha)
    h = read(REG / "roster-registration.json")["rosters"]["BG"]["sha256"]
    cases = [json.loads(line) for line in checked(ROOT / "unsealed/BG.jsonl", h).splitlines()]
    result = {}
    for condition in ORDER:
        folder = ROOT / "blind-grid" / condition
        folder.mkdir(parents=True, exist_ok=True)
        proof = folder / "receipt.json"
        if proof.exists():
            row = read(proof)
            checked(folder / "missions.jsonl.gz", row["trace_sha256"])
            if row["lock_sha256"] != hash_file(REG / "final-unaided-lock.json") or row["roster_sha256"] != h:
                raise ValueError("Blind continuation differs from original lock or roster")
        else:
            if condition.startswith("new-"):
                path, sha = Path(pick["path"]), pick["adapter_sha256"]
            elif condition == "qwen-raw":
                path, sha = None, "original-" + BASE_REVISION
            else:
                path, sha = RADIO, RADIO_SHA
            release()
            policy = Roles(RADIO, path, sha)
            if policy.identity["base"] != reference:
                raise ValueError("Loaded base or frozen radio differs from the native lock")
            eps, _, summary = roll(cases, policy, condition.split("-")[-1])
            evidence(folder / "missions.jsonl.gz", eps)
            row = {
                **summary,
                "condition": condition,
                "policy": policy.identity,
                "roster_sha256": h,
                "trace_sha256": hash_file(folder / "missions.jsonl.gz"),
                "lock_sha256": hash_file(REG / "final-unaided-lock.json"),
            }
            write_json(proof, row)
            del policy
            commit()
        result[condition] = row["delivered"]
    return result
