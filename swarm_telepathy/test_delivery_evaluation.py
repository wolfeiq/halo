"""Regression tests for the held-out rescue release gates."""

import json
from hashlib import sha256

import pytest

from .delivery_evaluation import (
    ACTION_CLASSES,
    NATIVE_CASES_PER_ENGINE,
    PROFILES,
    ROLES,
    _verify_native_receipt,
    audit_leakage,
    evaluate,
    prompt_sha256,
    score_decisions,
    score_native,
    score_readiness,
    wilson_delivery_interval,
)
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import write_jsonl


def messages(text):
    return [{"role": "user", "content": text}]


def geometry(ident, fingerprint):
    return {"geometry_id": ident, "geometry_sha256": fingerprint * 64}


def test_macro_accuracy_detects_rare_class_failure():
    classes = {role: ["A", "B"] for role in ROLES}
    rows = []
    predictions = []
    for role in ROLES:
        for i in range(101):
            decision = f"{role}-{i}"
            prompt = messages(decision)
            rows.append(
                {
                    "decision_id": decision,
                    "role": role,
                    "messages": prompt,
                    "target_action": "A" if i else "B",
                    "allowed_actions": classes[role],
                }
            )
            predictions.append(
                {
                    "decision_id": decision,
                    "action": "B" if i == 0 and role != "carrier" else "A",
                    "prompt_sha256": prompt_sha256(prompt),
                }
            )
    report = score_decisions(rows, predictions, classes)
    assert not report["passed"]
    assert report["roles"]["carrier"]["balanced_accuracy"] == 0.5
    assert report["roles"]["scout"]["balanced_accuracy"] == 1
    predictions[-1]["prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="prompt does not match"):
        score_decisions(rows, predictions, classes)


def test_geometry_and_observation_overlap_is_flagged_even_with_distinct_ids():
    train = [{**geometry("training", "a"), "prompt": messages("  Actual\tobservation  ")}]
    validation = [{**geometry("validation", "b"), "messages": messages("A distinct view")}]
    heldout = [geometry("other-id", "a")]
    test = [{"messages": messages("actual OBSERVATION")}]
    report = audit_leakage(train, validation, heldout, test)
    assert report["geometry_overlap"]["train_test"] == [("footprint", "a" * 64)]
    assert report["train_test_prompt_overlaps"] == 1
    assert not report["passed"]


def native_fixture():
    policies = {name: str(i) * 64 for i, name in enumerate(PROFILES)}
    cases = [
        {
            "case_id": f"{engine}-{i}",
            "engine": engine,
            "split": "test",
            "deadline_step": 80,
            "geometry_id": f"{engine}-{i}",
            "geometry_sha256": sha256(f"{engine}-{i}".encode()).hexdigest(),
        }
        for engine in ("gazebo", "isaac")
        for i in range(NATIVE_CASES_PER_ENGINE)
    ]
    traces = []
    for case in cases:
        for profile in PROFILES:
            trace = {
                **case,
                "profile": profile,
                "policy_sha256": policies[profile],
                "trace_sha256": "c" * 64,
                "terminal_step": 70,
                "status": "delivered" if profile in {"scripted", "trained"} else "failed",
                "release_step": 35,
                "authorized_receiver": True,
                "detached": True,
                "pickup_lift_m": 0.2,
                "payload_xyz_m": [0.01, 0.01, 0.07],
                "receiver_xy_m": [0.0, 0.0],
                "payload_velocity_m_s": [0.01, 0.01, 0],
                "payload_motion_0_2s_m": 0.01,
            }
            traces.append(trace)
    return cases, traces, policies


def test_native_gate_keeps_scheduled_denominator_and_rechecks_physical_success():
    cases, traces, policies = native_fixture()
    assert score_native(cases, traces, policies)["passed"]
    report = score_native(cases, traces[:-1], policies)
    assert report["engines"]["isaac"]["conditions"] == NATIVE_CASES_PER_ENGINE
    rates = report["engines"]["isaac"]["delivery_rates"]["trained"]
    assert rates["observed_policy_outcomes"] == NATIVE_CASES_PER_ENGINE - 1
    assert rates["interval_covers_certified_fraction_only"]
    assert report["engines"]["isaac"]["missing"]["trained"] == 1
    assert not report["passed"]
    traces[-1]["payload_xyz_m"][0] = 0.14
    with pytest.raises(ValueError, match="receiver tolerance"):
        score_native(cases, traces, policies)


def test_native_gate_distinguishes_infrastructure_and_policy_failure():
    cases, traces, policies = native_fixture()
    traces[-1]["status"] = "infrastructure_failure"
    report = score_native(cases, traces, policies)
    assert not report["passed"]
    assert report["engines"]["isaac"]["infrastructure_failures"]["trained"] == 1
    assert report["engines"]["isaac"]["deliveries"]["trained"] == NATIVE_CASES_PER_ENGINE - 1
    assert report["trained_pairs"]["frozen"]["paired"] == 2 * NATIVE_CASES_PER_ENGINE - 1


def test_original_native_line_must_support_the_terminal_label(tmp_path):
    raw = {"layout_id": "gazebo", "success": False, "terminal_step": 80, "deadline_step": 80}
    artifact = tmp_path / "native.log"
    artifact.write_text("V4_OUTCOME " + json.dumps(raw) + "\n", encoding="utf-8")
    receipt = {
        "case_id": "gazebo",
        "engine": "gazebo",
        "trace_path": artifact.name,
        "trace_sha256": hash_file(artifact),
        "trace_line": 1,
        "deadline_step": 80,
        "terminal_step": 80,
        "status": "failed",
    }
    cache = {}
    _verify_native_receipt(tmp_path, receipt, cache)
    with pytest.raises(ValueError, match="native receipt differs"):
        _verify_native_receipt(tmp_path, {**receipt, "status": "delivered"}, cache)


def test_readiness_binds_exact_role_adapters_and_pinned_persisted_predictions(tmp_path):
    identities = {role: str(i + 1) * 64 for i, role in enumerate(ROLES)}
    proof = {
        "model": BASE_MODEL,
        "revision": BASE_REVISION,
        "profile": "trained",
        "adapters": {
            role: {"adapter_model.safetensors": digest, "adapter_config.json": "a" * 64}
            for role, digest in identities.items()
        },
    }
    policy = tmp_path / "policy.json"
    canonical = json.dumps(proof, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    policy.write_text(canonical, encoding="utf-8")
    policy_hash = sha256(canonical.encode()).hexdigest()
    roster = tmp_path / "dev.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    requests = []
    replies = []
    for role, classes in ACTION_CLASSES.items():
        for label in classes:
            decision_id = f"{role}-{label}"
            common = {"decision_id": decision_id, "role": role, "allowed_actions": list(classes)}
            prompt = messages(decision_id)
            requests.append(
                {
                    **common,
                    "split": "development",
                    "messages": prompt,
                    "target_action": label,
                    "target_actions": [label],
                }
            )
            replies.append(
                {**common, "action": label, "prompt_sha256": prompt_sha256(prompt), "policy_sha256": policy_hash}
            )
    write_jsonl(roster, requests)
    write_jsonl(predictions, replies)
    result = score_readiness(roster, predictions, policy, identities)
    assert result["passed"] and result["adapters"]["carrier"]["sha256"] == identities["carrier"]
    with pytest.raises(ValueError, match="carrier prediction checkpoint"):
        score_readiness(roster, predictions, policy, {**identities, "carrier": "f" * 64})
    write_jsonl(predictions, replies[:-1])
    assert not score_readiness(roster, predictions, policy, identities)["passed"]


def test_release_bundle_links_initial_observation_and_native_receipts(tmp_path):
    cases, traces, policies = native_fixture()
    raw = []
    observed = []
    roster = []
    predictions = []
    classes = {role: ["A", "B"] for role in ROLES}
    for role, actions in classes.items():
        for label in actions:
            decision_id = f"{role}-{label}"
            prompt = messages(decision_id)
            roster.append(
                {
                    **geometry("development", "d"),
                    "decision_id": decision_id,
                    "role": role,
                    "messages": prompt,
                    "target_action": label,
                    "allowed_actions": actions,
                }
            )
            predictions.append({"decision_id": decision_id, "action": label, "prompt_sha256": prompt_sha256(prompt)})
    for index, row in enumerate(traces, 1):
        raw.append(
            {
                "layout_id": row["case_id"],
                "success": row["status"] == "delivered",
                "terminal_step": row["terminal_step"],
                "deadline_step": row["deadline_step"],
                "release_step": 35,
                "receiver_frame": "native-receiver",
                "goal_xy_world_m": [0.0, 0.0],
                "pickup_lift_m": 0.2,
                "latch_events": [{"state": "detached"}],
                "requested_station": "COBALT",
                "receiving_station": "COBALT",
                "physical_evidence": {"payload_m": [0.01, 0.01, 0.07], "payload_motion_0_2s_m": 0.01},
                "initial_payload_z_m": 0.0,
                "lifted_payload_z_m": 0.2,
                "terminal_payload_position_world_m": [0.01, 0.01, 0.07],
                "terminal_payload_velocity_world_m_s": [0.01, 0.01, 0],
            }
        )
        row.update(trace_line=index, trace_path="original.jsonl")
        observed.append(
            {
                "geometry_id": row["geometry_id"],
                "geometry_sha256": row["geometry_sha256"],
                "decision_id": "initial-shot",
                "role": "scout",
                "profile": row["profile"],
                "policy_sha256": row["policy_sha256"],
                "case_id": row["case_id"],
                "messages": messages(row["case_id"]),
            }
        )
    source = tmp_path / "original.jsonl"
    write_jsonl(source, raw)
    for row in traces:
        row["trace_sha256"] = hash_file(source)
    tables = {
        "cases": cases,
        "native": traces,
        "test_decisions": observed,
        "validation": roster,
        "training": [{**geometry("training", "e"), "messages": messages("training-only")}],
        **dict.fromkeys(PROFILES, predictions),
    }
    files = {}
    manifest = tmp_path / "manifest.json"
    for label, rows in tables.items():
        path = tmp_path / f"{label}.jsonl"
        write_jsonl(path, rows)
        files[label] = {"path": path.name, "sha256": hash_file(path)}
    manifest.write_text(
        json.dumps({"files": files, "action_classes": classes, "policy_sha256": policies}), encoding="utf-8"
    )
    assert evaluate(manifest)["passed"]
    write_jsonl(tmp_path / "test_decisions.jsonl", observed[:-1])
    with pytest.raises(ValueError, match="frozen artifact mismatch"):
        evaluate(manifest)


def test_wilson_95_reference_examples_and_native_schedule():
    assert wilson_delivery_interval(0, 24) == pytest.approx((0.0, 0.1379762))
    assert wilson_delivery_interval(24, 24) == pytest.approx((0.8620238, 1.0))
    assert wilson_delivery_interval(12, 24) == pytest.approx((0.3142743, 0.6857257))
    with pytest.raises(ValueError, match="positive trial count"):
        wilson_delivery_interval(0, 0)
    cases, traces, policies = native_fixture()
    removed = cases.pop()["case_id"]
    report = score_native(cases, [row for row in traces if row["case_id"] != removed], policies)
    assert report["complete"]
    assert not report["schedule_met"] and not report["passed"]


def test_readiness_exposes_missing_classes_and_predictions():
    classes = {role: ["A", "B"] for role in ROLES}
    validation = [
        {
            "decision_id": role,
            "role": role,
            "messages": messages(role),
            "target_action": "A",
            "allowed_actions": classes[role],
        }
        for role in ("scout", "explorer")
    ]
    report = score_decisions(validation, [], classes)
    assert report["prediction_coverage"] == 0
    assert report["roles"]["scout"]["missing_classes"] == ["B"]
    assert report["roles"]["scout"]["balanced_accuracy"] is None
    assert report["roles"]["scout"]["missing_predictions"] == 1
    assert report["roles"]["carrier"]["classes_with_support"] == 0
    assert not report["passed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
