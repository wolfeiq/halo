"""Verify held-out role decisions and paired native rescue deliveries."""

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile

from .delivery_env import COMPASS, MOVES, STATIONS
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl

ROLES = ("scout", "explorer", "carrier")
PROFILES = ("scripted", "frozen", "sft", "trained")
ENGINES = ("gazebo", "isaac")
MIN_BALANCED_ACCURACY = 0.95
NATIVE_CONFIDENCE_LEVEL = 0.95
NATIVE_CASES_PER_ENGINE = 24
DIGEST = re.compile(r"[0-9a-f]{64}")
ACTION_CLASSES = {"scout": COMPASS, "explorer": STATIONS, "carrier": MOVES}


def prompt_sha256(messages):
    """Hash ordered role messages using canonical JSON."""
    if (
        not messages
        or any(
            set(message) != {"role", "content"}
            or message["role"] not in {"system", "user"}
            or not isinstance(message["content"], str)
            or not message["content"].strip()
            for message in messages
        )
        or not any(message["role"] == "user" for message in messages)
    ):
        raise ValueError("use only policy-visible system and user messages")
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def _role(row):
    return "carrier" if row["role"] == "manipulator" else row["role"]


def _index(rows, fields):
    keys = [tuple(row[field] for field in fields) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate rows for keys {fields}")
    return dict(zip(keys, rows, strict=True))


def _digest(value):
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise ValueError(f"expected a lowercase SHA-256 digest, got {value!r}")
    return value


def _messages(row):
    return row["messages"] if "messages" in row else row["prompt"]


def _visible_text(row):
    messages = [message for message in _messages(row) if message["role"] in {"system", "user"}]
    prompt_sha256(messages)
    return tuple(
        " ".join(unicodedata.normalize("NFKC", message["content"]).casefold().split())
        for message in messages
        if message["role"] == "user"
    )


def _geometry_keys(rows):
    return {
        key for row in rows for key in (("id", row["geometry_id"]), ("footprint", _digest(row["geometry_sha256"])))
    }


def audit_leakage(training, validation, heldout, test_decisions):
    """Require split inventories and reject shared geometry or role observations."""
    if not training or not validation or not heldout:
        raise ValueError("training, validation and heldout geometry inventories must all be populated")
    training_geometry = _geometry_keys(training)
    validation_geometry = _geometry_keys(validation)
    heldout_geometry = _geometry_keys(heldout)
    training_prompts = {_visible_text(row) for row in training}
    validation_prompt_overlap = sum(_visible_text(row) in training_prompts for row in validation)
    heldout_prompt_overlap = sum(_visible_text(row) in training_prompts for row in test_decisions)
    validation_prompts = {_visible_text(row) for row in validation}
    heldout_validation_prompt_overlap = sum(_visible_text(row) in validation_prompts for row in test_decisions)
    geometry_overlap = {
        "train_validation": sorted(training_geometry & validation_geometry),
        "train_test": sorted(training_geometry & heldout_geometry),
        "validation_test": sorted(validation_geometry & heldout_geometry),
    }
    return {
        "passed": not any(geometry_overlap.values())
        and not (validation_prompt_overlap or heldout_prompt_overlap or heldout_validation_prompt_overlap),
        "geometry_overlap": geometry_overlap,
        "train_validation_prompt_overlaps": validation_prompt_overlap,
        "train_test_prompt_overlaps": heldout_prompt_overlap,
        "validation_test_prompt_overlaps": heldout_validation_prompt_overlap,
    }


def score_decisions(validation, predictions, classes):
    """Compute each role's unweighted mean of class recalls, counting omissions as errors."""
    if any(_role(row) not in ROLES for row in validation) or set(classes) != set(ROLES):
        raise ValueError("require a fixed class roster for all three roles")
    by_id = _index(validation, ("decision_id",))
    predicted = _index(predictions, ("decision_id",))
    if predicted.keys() - by_id.keys():
        raise ValueError("prediction references an unknown validation decision")
    support = Counter()
    correct = Counter()
    response_counts = Counter()
    for identity, row in by_id.items():
        role = _role(row)
        gold = row["target_action"]
        legal = set(row["allowed_actions"])
        accepted = set(row.get("accepted_actions", row.get("target_actions", [gold])))
        if legal != set(classes[role]) or len(legal) < 2 or not (gold in accepted <= legal):
            raise ValueError(f"invalid frozen action classes for {identity[0]}")
        support[role, gold] += 1
        item = predicted.get(identity)
        if item is None:
            continue
        if item["prompt_sha256"] != prompt_sha256(_messages(row)):
            raise ValueError(f"prediction prompt does not match frozen decision {identity[0]}")
        response_counts[role, gold] += 1
        correct[role, gold] += item["action"] in accepted
    metrics = {}
    for role in ROLES:
        counts = {action: support[role, action] for action in classes[role]}
        missing_classes = [action for action, count in counts.items() if not count]
        recalls = {action: correct[role, action] / count if count else None for action, count in counts.items()}
        balanced = None if missing_classes else sum(recalls.values()) / len(recalls)
        n_expected = sum(counts.values())
        n_predicted = sum(response_counts[role, action] for action in counts)
        metrics[role] = {
            "balanced_accuracy": balanced,
            "class_recalls": recalls,
            "class_support": counts,
            "class_prediction_counts": {action: response_counts[role, action] for action in counts},
            "expected_classes": len(counts),
            "classes_with_support": len(counts) - len(missing_classes),
            "missing_classes": missing_classes,
            "expected_decisions": n_expected,
            "predicted_decisions": n_predicted,
            "missing_predictions": n_expected - n_predicted,
            "prediction_coverage": n_predicted / n_expected if n_expected else 0.0,
            "passed": balanced is not None and balanced >= MIN_BALANCED_ACCURACY and n_expected == n_predicted,
        }
    return {
        "roles": metrics,
        "passed": all(metric["passed"] for metric in metrics.values()),
        "expected_decisions": len(by_id),
        "predicted_decisions": len(predicted),
        "missing_predictions": len(by_id) - len(predicted),
        "prediction_coverage": len(predicted) / len(by_id) if by_id else 0.0,
        "threshold": MIN_BALANCED_ACCURACY,
    }


def _finite_position(row, field, size):
    values = row[field]
    if len(values) != size or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError(f"{field} must have {size} finite coordinates")
    return values


def _physical_delivery(trace, deadline):
    if trace["status"] == "infrastructure_failure":
        return False
    if type(trace["terminal_step"]) is not int or trace["terminal_step"] < 0:
        raise ValueError("native terminal step must be a nonnegative integer")
    if trace["status"] != "delivered":
        return False
    released = trace["release_step"]
    pickup = trace["pickup_lift_m"]
    if (
        type(released) is not int
        or not 0 <= released < trace["terminal_step"] <= deadline
        or trace["authorized_receiver"] is not True
        or trace["detached"] is not True
        or not math.isfinite(pickup)
        or pickup <= 0.15
    ):
        raise ValueError("delivery claim lacks timely authorized release and lift")
    payload = _finite_position(trace, "payload_xyz_m", 3)
    target = _finite_position(trace, "receiver_xy_m", 2)
    if math.dist(payload[:2], target) >= 0.13 or not 0 < payload[2] <= 0.12:
        raise ValueError("delivery claim lacks settled payload within receiver tolerance")
    if trace["engine"] == "isaac":
        velocity = _finite_position(trace, "payload_velocity_m_s", 3)
        if trace["terminal_step"] - released < 30 or math.hypot(*velocity) >= 0.09:
            raise ValueError("Isaac delivery claim lacks native settlement")
    elif payload[2] < 0.045 or not 0 <= trace["payload_motion_0_2s_m"] <= 0.018:
        raise ValueError("Gazebo delivery claim lacks native settlement")
    return True


def wilson_delivery_interval(deliveries, scheduled):
    """Return a two-sided 95% Wilson score interval for the scheduled-case fraction."""
    if type(deliveries) is not int or type(scheduled) is not int or not 0 <= deliveries <= scheduled or not scheduled:
        raise ValueError("Wilson bounds require integer successes and a positive trial count")
    z = NormalDist().inv_cdf((1 + NATIVE_CONFIDENCE_LEVEL) / 2)
    fraction = deliveries / scheduled
    scale = 1 + z**2 / scheduled
    centre = (fraction + z**2 / (2 * scheduled)) / scale
    margin = z * math.sqrt(fraction * (1 - fraction) / scheduled + z**2 / (4 * scheduled**2)) / scale
    return (0.0 if deliveries == 0 else centre - margin, 1.0 if deliveries == scheduled else centre + margin)


def score_native(cases, traces, policy_hashes):
    """Require every frozen case in all four profiles and verify physical success."""
    case_index = _index(cases, ("case_id",))
    trial_index = _index(traces, ("case_id", "profile"))
    if not case_index or {case["engine"] for case in cases} != set(ENGINES):
        raise ValueError("fresh physical comparison requires Gazebo and Isaac cases")
    if len({case["geometry_id"] for case in cases}) != len(cases) or len(
        {_digest(case["geometry_sha256"]) for case in cases}
    ) != len(cases):
        raise ValueError("native scheduled cases must have distinct geometry IDs and footprints")
    if any(case["split"] != "test" for case in cases):
        raise ValueError("physical comparison must use test cases only")
    for profile in PROFILES:
        _digest(policy_hashes[profile])
    if len({policy_hashes[profile] for profile in PROFILES}) != len(PROFILES):
        raise ValueError("each profile must have a distinct frozen policy identity")
    expected = {(case["case_id"], profile) for case in cases for profile in PROFILES}
    if trial_index.keys() - expected:
        raise ValueError("native evidence includes unregistered cases or profiles")
    counted = {}
    reports = {}
    for engine in ENGINES:
        scheduled = [case for case in cases if case["engine"] == engine]
        report = {
            "conditions": len(scheduled),
            "deliveries": {},
            "infrastructure_failures": {},
            "missing": {},
            "delivery_rates": {},
        }
        for profile in PROFILES:
            statuses = Counter()
            for case in scheduled:
                identity = (case["case_id"], profile)
                trace = trial_index.get(identity)
                if trace is None:
                    statuses["missing"] += 1
                    continue
                if any(trace[k] != case[k] for k in ("engine", "geometry_sha256", "deadline_step")):
                    raise ValueError(f"native case geometry or deadline changed for {identity}")
                if trace["policy_sha256"] != policy_hashes[profile]:
                    raise ValueError(f"native policy identity changed for {identity}")
                _digest(trace["trace_sha256"])
                status = trace["status"]
                if status not in {"delivered", "failed", "infrastructure_failure"}:
                    raise ValueError(f"unknown terminal status {status!r}")
                delivered = _physical_delivery(trace, case["deadline_step"])
                if status != "infrastructure_failure":
                    counted[identity] = delivered
                statuses[status] += 1
            report["deliveries"][profile] = statuses["delivered"]
            report["infrastructure_failures"][profile] = statuses["infrastructure_failure"]
            report["missing"][profile] = statuses["missing"]
            known = statuses["delivered"] + statuses["failed"]
            report["delivery_rates"][profile] = {
                "certified_deliveries": statuses["delivered"],
                "scheduled_cases": len(scheduled),
                "observed_policy_outcomes": known,
                "outcome_coverage": known / len(scheduled),
                "certified_delivery_fraction": statuses["delivered"] / len(scheduled),
                "wilson_95_interval": wilson_delivery_interval(statuses["delivered"], len(scheduled)),
                "interval_covers_certified_fraction_only": known != len(scheduled),
            }
        reports[engine] = report
    deltas = {}
    for comparator in PROFILES[:-1]:
        pairs = [
            (counted[(case["case_id"], "trained")], counted[(case["case_id"], comparator)])
            for case in cases
            if (case["case_id"], "trained") in counted and (case["case_id"], comparator) in counted
        ]
        by_change = Counter(int(a) - int(b) for a, b in pairs)
        wins, losses = by_change[1], by_change[-1]
        discordant = wins + losses
        tail = math.fsum(math.comb(discordant, i) / 2**discordant for i in range(min(wins, losses) + 1))
        deltas[comparator] = {
            "wins": wins,
            "losses": losses,
            "ties": by_change[0],
            "paired": len(pairs),
            "two_sided_exact_sign_p": min(1.0, 2 * tail),
        }
    complete = all(not any(r[k].values()) for r in reports.values() for k in ("missing", "infrastructure_failures"))
    feasible = all(r["deliveries"]["scripted"] == r["conditions"] for r in reports.values())
    improves = all(deltas[comparator]["wins"] > deltas[comparator]["losses"] for comparator in ("frozen", "sft"))
    schedule_met = all(r["conditions"] == NATIVE_CASES_PER_ENGINE for r in reports.values())
    return {
        "passed": schedule_met and complete and feasible and improves,
        "expected_conditions_per_engine": NATIVE_CASES_PER_ENGINE,
        "schedule_met": schedule_met,
        "complete": complete,
        "reference_feasible": feasible,
        "trained_improves_on_frozen_and_sft": improves,
        "engines": reports,
        "trained_pairs": deltas,
    }


def _verify_artifacts(root, files):
    paths = {}
    for label, spec in files.items():
        path = (root / spec["path"]).resolve()
        if not path.is_relative_to(root) or hash_file(path) != _digest(spec["sha256"]):
            raise ValueError(f"frozen artifact mismatch for {label}")
        paths[label] = path
    return paths


def _verify_native_receipt(root, trace, verified):
    artifact = (root / trace["trace_path"]).resolve()
    if not artifact.is_relative_to(root):
        raise ValueError("native trace path escapes the evidence bundle")
    if artifact not in verified:
        verified[artifact] = (hash_file(artifact), artifact.read_text(encoding="utf-8").splitlines())
    digest, lines = verified[artifact]
    line_no = trace["trace_line"]
    if digest != _digest(trace["trace_sha256"]) or type(line_no) is not int or not 1 <= line_no <= len(lines):
        raise ValueError(f"missing or changed native evidence for {trace['case_id']!r}")
    line = re.sub(r"^(?:V[34]_OUTCOME|DATA_OUTCOME) ", "", lines[line_no - 1])
    raw = json.loads(line)
    identity = raw.get("layout_id", raw.get("case_id"))
    status = (
        "infrastructure_failure" if raw.get("infrastructure_failure") else "delivered" if raw["success"] else "failed"
    )
    if (
        identity != trace["case_id"]
        or raw["deadline_step"] != trace["deadline_step"]
        or raw.get("terminal_step") != trace.get("terminal_step")
        or status != trace["status"]
    ):
        raise ValueError("native receipt differs from case, terminal step or outcome")
    if status != "delivered":
        return
    if trace["engine"] == "gazebo":
        evidence = raw["physical_evidence"]
        fields = {
            "pickup_lift_m": raw["pickup_lift_m"],
            "release_step": raw["release_step"],
            "payload_xyz_m": evidence["payload_m"],
            "payload_motion_0_2s_m": evidence["payload_motion_0_2s_m"],
            "receiver_xy_m": raw["goal_xy_world_m"],
            "detached": raw["latch_events"][-1]["state"] == "detached",
            "authorized_receiver": bool(raw["receiver_frame"])
            and raw["requested_station"] == raw["receiving_station"],
        }
    else:
        fields = {
            "pickup_lift_m": raw["lifted_payload_z_m"] - raw["initial_payload_z_m"],
            "release_step": raw["release_step"],
            "payload_xyz_m": raw["terminal_payload_position_world_m"],
            "payload_velocity_m_s": raw["terminal_payload_velocity_world_m_s"],
            "receiver_xy_m": raw["goal_xy_world_m"],
            "detached": raw["release_step"] is not None,
            "authorized_receiver": bool(raw["receiver_frame"]),
        }
    if any(trace[k] != value for k, value in fields.items()):
        raise ValueError("normalized delivery certificate differs from original native outcome")


def evaluate(manifest_path):
    """Load immutable evidence, then evaluate the independent release gates."""
    path = Path(manifest_path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    paths = _verify_artifacts(path.parent, spec["files"])
    rows = {name: read_jsonl(p) for name, p in paths.items()}
    verified = {}
    receipts = set()
    for trace in rows["native"]:
        identity = (trace["trace_sha256"], trace["trace_line"])
        if identity in receipts:
            raise ValueError("the same native outcome line cannot score two trials")
        receipts.add(identity)
        _verify_native_receipt(path.parent, trace, verified)
    cases = _index(rows["cases"], ("case_id",))
    _index(rows["test_decisions"], ("case_id", "profile", "decision_id"))
    first_prompts = {}
    for decision in rows["test_decisions"]:
        case = cases[(decision["case_id"],)]
        if any(decision[field] != case[field] for field in ("geometry_id", "geometry_sha256")):
            raise ValueError("held-out decision geometry differs from registered case")
        profile = decision["profile"]
        if profile not in PROFILES or decision["policy_sha256"] != spec["policy_sha256"][profile]:
            raise ValueError("held-out role observation does not bind the evaluated policy identity")
        if _role(decision) == "scout":
            pair = (case["case_id"], profile)
            if pair in first_prompts:
                raise ValueError("a paired trial must have exactly one initial Scout observation")
            first_prompts[pair] = prompt_sha256(_messages(decision))
    for (case_id,) in cases:
        observed = {first_prompts[case_id, profile] for profile in PROFILES if (case_id, profile) in first_prompts}
        if len(observed) > 1:
            raise ValueError(f"paired initial Scout observations differ for {case_id}")
    observation_complete = len(first_prompts) == len(cases) * len(PROFILES)
    leakage = audit_leakage(rows["training"], rows["validation"], rows["cases"], rows["test_decisions"])
    roles = {
        profile: score_decisions(rows["validation"], rows[profile], spec["action_classes"]) for profile in PROFILES
    }
    physical = score_native(rows["cases"], rows["native"], spec["policy_sha256"])
    return {
        "passed": leakage["passed"] and roles["trained"]["passed"] and physical["passed"] and observation_complete,
        "leakage": leakage,
        "role_validation": roles,
        "physical": physical,
        "paired_initial_observations_complete": observation_complete,
    }


def score_readiness(validation, predictions, policy_identity, role_hashes):
    """Certify development predictions only for the three exact role adapters."""
    if set(role_hashes) != set(ROLES):
        raise ValueError("supply one expected adapter SHA-256 per specialist role")
    policy_bytes = policy_identity.read_bytes()
    identity = json.loads(policy_bytes)
    if (identity["model"], identity["revision"], identity["profile"]) != (BASE_MODEL, BASE_REVISION, "trained"):
        raise ValueError("readiness requires the pinned base and a trained specialist policy")
    if set(identity["adapters"]) != set(ROLES):
        raise ValueError("policy identity must contain all three specialist adapters")
    adapters = {
        role: {
            "sha256": _digest(expected),
            "config_sha256": _digest(identity["adapters"][role]["adapter_config.json"]),
        }
        for role, expected in role_hashes.items()
    }
    for role, record in adapters.items():
        if identity["adapters"][role]["adapter_model.safetensors"] != record["sha256"]:
            raise ValueError(f"{role} prediction checkpoint differs from the requested specialist artifact")
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    policy_sha = sha256(encoded.encode()).hexdigest()
    validation_bytes = validation.read_bytes()
    prediction_bytes = predictions.read_bytes()
    roster = [json.loads(line) for line in validation_bytes.splitlines() if line.strip()]
    observed = [json.loads(line) for line in prediction_bytes.splitlines() if line.strip()]
    by_id = _index(roster, ("decision_id",))
    for row in roster:
        if row.get("split") not in {"dev", "development", "validation"}:
            raise ValueError("role readiness requires development decisions only")
    for item in observed:
        requested = by_id.get((item["decision_id"],))
        if (
            item["policy_sha256"] != policy_sha
            or requested is None
            or _role(item) != _role(requested)
            or item["allowed_actions"] != requested["allowed_actions"]
        ):
            raise ValueError("predictions do not bind the requested observation and specialist policy identity")
    report = score_decisions(roster, observed, ACTION_CLASSES)
    return {
        **report,
        "adapters": adapters,
        "validation_sha256": sha256(validation_bytes).hexdigest(),
        "predictions_sha256": sha256(prediction_bytes).hexdigest(),
        "policy_identity_sha256": sha256(policy_bytes).hexdigest(),
        "policy_sha256": policy_sha,
    }


def _role_hashes(assignments):
    hashes = {}
    for value in assignments:
        role, sep, expected = value.partition("=")
        if not sep or role in hashes or role not in ROLES:
            raise ValueError("use one --role-sha256 ROLE=DIGEST for each specialist role")
        hashes[role] = _digest(expected)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--readiness", action="store_true")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--policy-identity", type=Path)
    parser.add_argument("--role-sha256", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.readiness:
        if args.manifest or not all((args.validation, args.predictions, args.policy_identity, args.output)):
            parser.error("--readiness needs --validation, --predictions, --policy-identity and --output")
        try:
            report = score_readiness(
                args.validation, args.predictions, args.policy_identity, _role_hashes(args.role_sha256)
            )
        except (ValueError, KeyError, OSError, TypeError) as error:
            report = {"passed": False, "threshold": MIN_BALANCED_ACCURACY, "error": str(error)}
    else:
        if args.manifest is None or any((args.validation, args.predictions, args.policy_identity, args.role_sha256)):
            parser.error("supply a release manifest or use --readiness")
        report = evaluate(args.manifest)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as output:
            json.dump(report, output, indent=2)
            output.write("\n")
        Path(output.name).replace(args.output)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
