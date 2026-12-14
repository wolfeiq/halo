"""Lock the selected carrier, scorers and runner identities after the matched development checks."""

import hashlib
import json

from .unaided_native import CACHE, MODEL, PREVIOUS, REPO, STUDY
from .unaided_native_metrics import analyze
from .unaided_native_panel import DEV_ORDER
from .unaided_registration import PROTOCOL, checked, encoded, read, write_once


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    p = read(STUDY / "carrier-pick.json")
    checked(CACHE / "adopted-checkpoint/adapter_model.safetensors", p["adapter_sha256"])
    previous_lock = read(
        REPO / "swarm_telepathy/results/native-development-f01273d7/blind-cf0s3/final-system-lock.json"
    )
    previous_identity = json.loads(
        checked(MODEL / "grid-policy-identity.json", previous_lock["sources"]["policy/grid-policy-identity.json"])
    )["policy_identity"]
    grid_names = (
        "unaided_grid.py",
        "unaided_controller.py",
        "delivery_env.py",
        "delivery_map.py",
        "delivery_data.py",
        "delivery_policy.py",
        "delivery_policy_eval.py",
        "delivery_evaluation.py",
        "native_carrier.py",
        "unaided_confirmation.py",
        "unaided_stage.py",
        "unaided_registration.py",
        "evaluate.py",
    )
    grid = {f"swarm_telepathy/{n}": sha(REPO / "swarm_telepathy" / n) for n in grid_names}
    sources = grid.copy()
    for name in (
        "unaided_serve.py",
        "unaided_native.py",
        "unaided_native_panel.py",
        "unaided_native_metrics.py",
        "unaided_analysis.py",
        "gazebo_release.py",
    ):
        sources["swarm_telepathy/" + name] = sha(REPO / "swarm_telepathy" / name)
    for name in ("carrier-pick.json", "protocol-unaided-v1.json", "roster-registration.json", "smoke-parity.json"):
        path = STUDY / name
        sources[path.relative_to(REPO).as_posix()] = sha(path)
    reference = read(PREVIOUS / "preregistration.json")
    for rel, h in reference["repository_dependencies"].items():
        checked(REPO / rel, h)
        sources[rel] = h
    native = read(STUDY / "roster-registration.json")["rosters"]["ND"]
    raw = checked(CACHE / "open/ND.jsonl", native["sha256"])
    ids = [json.loads(line)["case_id"] for line in raw.splitlines()]
    receipts = {}
    templates = {}
    for cond in DEV_ORDER:
        for engine in ("gazebo", "isaac"):
            base = CACHE / "development" / cond / engine
            path = base / "receipt.json"
            rec = read(path)
            if rec["roster_sha256"] != native["sha256"] or [v["case_id"] for v in rec["cases"]] != ids:
                raise ValueError(f"Development coverage differs for {cond}/{engine}")
            for item in rec["cases"]:
                analyze(engine, base / item["job"], item["case_id"], item["score"])
            receipts[cond + "/" + engine] = sha(path)
            mode = cond.split("-")[-1]
            for group in (base / "verified").iterdir():
                for rel in reference["source_sha256"]:
                    q = group / rel
                    if rel in ("native_carrier.py", "policy/grid-policy-identity.json"):
                        continue
                    key = mode + "/" + rel
                    h = sha(q)
                    if templates.setdefault(key, h) != h:
                        raise ValueError("Materialized runner differs across matched development groups")
    lock = {
        "state": "locked",
        "protocol_sha256": PROTOCOL,
        "carrier_sha256": p["adapter_sha256"],
        "carrier_config_sha256": sha(CACHE / "adopted-checkpoint/adapter_config.json"),
        "frozen_radio_and_base_identity": previous_identity,
        "role_to_adapter": {"scout": "C-F0-s3", "explorer": "C-F0-s3", "carrier": "condition-specific"},
        "radio_sha256": "b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b",
        "sources": sources,
        "grid_sources": grid,
        "development_receipts": receipts,
        "generated_development_sources": templates,
        "reference_native_sources": reference["source_sha256"],
        "simulator_versions": reference["versions"],
        "source_generator": "swarm_telepathy/unaided_native.py materializes raw, mask and guard. Ceiling uses the separately frozen source. Test split selection changes only the two registered split guards.",
        "native_endpoint": "Physically picked up and released at authorized dock by deadline and settled as required by the frozen native scorer.",
        "registration_hash": sha(STUDY / "roster-registration.json"),
        "joint_rl_updates": 0,
    }
    write_once(STUDY / "final-unaided-lock.json", encoded(lock))
    return sha(STUDY / "final-unaided-lock.json")


if __name__ == "__main__":
    print(freeze())  # noqa: T201
