"""Measure and verify checkpoint-specific prerequisites for specialist and joint delivery training."""

import argparse
import json
from collections import Counter

from .delivery_env import COMPASS
from .delivery_evaluation import ACTION_CLASSES, MIN_BALANCED_ACCURACY, score_decisions
from .delivery_missions import rollout_missions
from .delivery_policy_eval import CheckpointPolicy
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl

MIN_DOCK_RATE = 0.80
_RADIO = ("scout", "explorer")


def _complete_radio_panel(cases, decisions):
    ids = {case["geometry_id"] for case in cases}
    if not cases or len(ids) != len(cases) or any(row["split"] != "development" for row in [*cases, *decisions]):
        raise ValueError("Phase gates require unique development geometries and development decisions")
    rows = [r for r in decisions if r["role"] in _RADIO]
    expected = Counter((g, "scout", None) for g in ids)
    expected.update((g, "explorer", bearing) for g in ids for bearing in COMPASS)
    actual = Counter((r["geometry_id"], r["role"], (r["predecessor"] or {}).get("scout")) for r in rows)
    if actual != expected:
        raise ValueError("The radio panel requires one scout and four different predecessor bearings per geometry")
    return rows


def _adapter_weights(directory):
    return {f: hash_file(directory / f) for f in ("adapter_model.safetensors", "adapter_config.json")}


def _full_role_pass(metrics):
    return bool(
        metrics.get("passed")
        and metrics.get("balanced_accuracy", 0) >= MIN_BALANCED_ACCURACY
        and metrics.get("prediction_coverage") == 1
        and metrics.get("classes_with_support") == 4
    )


def phase_pass(receipt):
    roles = receipt["role_scores"]
    if receipt["phase"] == "carrier":
        return all(_full_role_pass(roles[r]) for r in _RADIO)
    dock = receipt["dock"]
    return (
        all(_full_role_pass(roles[r]) for r in ACTION_CLASSES)
        and dock["missions"] > 0
        and dock["deliveries"] / dock["missions"] >= MIN_DOCK_RATE
    )


def validate_phase_gate(receipt, *, phase, weights, development_sha256, panel_sha256):
    """Raise if the phase receipt differs from the roster, selected adapters or published thresholds."""
    if (
        phase not in ("carrier", "joint")
        or receipt.get("phase") != phase
        or receipt.get("protocol") != "delivery-phase-gate-v1"
        or receipt.get("base") != [BASE_MODEL, BASE_REVISION]
        or receipt.get("development_sha256") != development_sha256
        or receipt.get("panel_sha256") != panel_sha256
        or receipt.get("weights") != weights
        or receipt.get("passed") is not True
        or not phase_pass(receipt)
    ):
        raise ValueError("Phase readiness did not pass or differs from the selected roster, phase or adapter weights")


def run_gate(args):
    panel = args.cases.with_name("dev_decisions.jsonl")
    cases = read_jsonl(args.cases)
    roster = read_jsonl(panel)
    radio_rows = _complete_radio_panel(cases, roster)
    is_radio = args.phase == "carrier"
    if is_radio and (args.team or args.readiness) or not is_radio and not (args.team and args.readiness):
        raise ValueError("Only the joint gate takes both --team and --readiness")
    weight_ids = {"reference": _adapter_weights(args.sft_adapter)}
    receipt = {
        "protocol": "delivery-phase-gate-v1",
        "phase": args.phase,
        "base": [BASE_MODEL, BASE_REVISION],
        "development_sha256": hash_file(args.cases),
        "panel_sha256": hash_file(panel),
        "weights": weight_ids,
    }
    if not is_radio:
        role_gate = json.loads(args.readiness.read_bytes())
        weight_ids.update({r: _adapter_weights(args.team / "adapters" / r) for r in ACTION_CLASSES})
        bound = {
            r: {"sha256": v["adapter_model.safetensors"], "config_sha256": v["adapter_config.json"]}
            for r, v in weight_ids.items()
            if r in ACTION_CLASSES
        }
        if (
            role_gate.get("passed") is not True
            or role_gate.get("adapters") != bound
            or role_gate.get("validation_sha256") != receipt["panel_sha256"]
            or not all(_full_role_pass(role_gate["roles"][r]) for r in ACTION_CLASSES)
        ):
            raise ValueError("Joint phase requires passing all-role readiness for this panel and exact team")
        receipt["all_role_receipt_sha256"] = hash_file(args.readiness)
        receipt["role_scores"] = role_gate["roles"]
    policy = CheckpointPolicy(
        argparse.Namespace(
            model=BASE_MODEL,
            revision=BASE_REVISION,
            profile="sft" if is_radio else "trained",
            adapter=args.sft_adapter if is_radio else None,
            checkpoint=args.team,
            device=args.device,
            dtype=args.dtype,
        )
    )
    expected = {"shared": weight_ids["reference"]} if is_radio else {r: weight_ids[r] for r in ACTION_CLASSES}
    if policy.identity["adapters"] != expected:
        raise ValueError("Measured adapter fingerprints differ from gate inputs")
    receipt["policy_identity"] = policy.identity
    if is_radio:
        requests = [{k: r[k] for k in ("decision_id", "role", "messages", "allowed_actions")} for r in radio_rows]
        predicted = policy.predict(requests, args.batch_size)
        scored = score_decisions(radio_rows, predicted, ACTION_CLASSES)["roles"]
        receipt["role_scores"] = {r: scored[r] for r in _RADIO}
        receipt["predictions"] = [
            {k: r[k] for k in ("decision_id", "role", "action", "prompt_sha256", "policy_sha256")} for r in predicted
        ]
    else:

        def choose(role, observations):
            requests = [dict(obs, decision_id=f"carrier-{i}") for i, obs in enumerate(observations)]
            return [r["action"] for r in policy.predict(requests, args.batch_size)]

        result = rollout_missions(cases, "development", choose, 40, scripted_radio=True)
        receipt["dock"] = result["summary"]
        receipt["missions"] = result["episodes"]
    receipt["passed"] = phase_pass(receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt["passed"]
