"""Build equal-wire-byte mission SFT rows with a separate train-only codebook."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from .mission import ROLES, Action, Mission, make_case, scripted_action
from .mission_channel_eval import CLAIMS, ClaimCodec, build_codecs
from .mission_data import training_cases, write_jsonl
from .mission_policy import action_text

WIRE_BUDGET = 3
CALIBRATION_SEED = 4401
FROZEN_FRESH_SEEDS = (1013, 1037, 1071)
OPAQUE_BYTES = (0x17, 0x2D, 0x43, 0x59, 0x6F, 0x85)
ROLE_INSTRUCTIONS = {
    "scout": "Use your private signal to choose scans. Send a location only after your own scan confirms it.",
    "explorer": "Use received scout packets to check and clear the relevant route, then report that route.",
    "manipulator": "Use received packets and your own sensors to retrieve the item and return home.",
}
ACTION_INSTRUCTIONS = (
    "You control the {role} in a simulated tunnel mission. {guidance} "
    "Move only to an adjacent node; choose kind from valid_kinds. "
    "Output exactly one JSON object with string keys kind, target, message. "
    "Set unused target and message to empty strings. Use only your own observation and radio inbox. "
)


def case_hash(cases):
    return sha256(
        json.dumps([asdict(case) for case in cases], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def calibration_cases(count):
    """Use a disjoint train-family namespace, never held-out or fresh cases."""
    if count < 1:
        raise ValueError("calibration count must be positive")
    return [
        make_case("train", CALIBRATION_SEED, index, loss=0.0, budget=WIRE_BUDGET, max_delay=0)
        for index in range(count)
    ]


def frozen_fresh_cases(per_seed):
    """Use mission IDs reserved for code-channel scoring, outside development tests."""
    if per_seed < 1:
        raise ValueError("fresh scenes per seed must be positive")
    return [
        make_case("fresh", seed, index, loss=0.5, budget=WIRE_BUDGET, max_delay=1, outage_ticks=(3, 4))
        for seed in FROZEN_FRESH_SEEDS
        for index in range(per_seed)
    ]


def calibrate_codebook(cases):
    """Assign opaque bytes by train-only claim frequency; return mapping and counts."""
    cases = tuple(cases)
    if not cases or any(case.split != "train" for case in cases):
        raise ValueError("codebook calibration accepts train-family cases only")
    counts = Counter()
    fixed = build_codecs()[0]
    for case in cases:
        mission = Mission(case, message_codec=fixed)
        while not mission.done:
            actions = {role: scripted_action(role, mission.observe(role)) for role in ROLES}
            counts.update(action.message for action in actions.values() if action.message in CLAIMS)
            mission.step(actions)
        if mission.unsupported_claims:
            raise ValueError(f"calibration teacher made unsupported claims in {case.id}")
    if any(counts[claim] == 0 for claim in CLAIMS):
        raise ValueError("calibration did not observe every target and route claim")
    ranked = sorted(CLAIMS, key=lambda claim: (-counts[claim], claim))
    mapping = {claim: bytes([symbol]) for claim, symbol in zip(ranked, OPAQUE_BYTES, strict=True)}
    return mapping, {claim: counts[claim] for claim in CLAIMS}


def _protocol_instructions(codec):
    if codec.name == "fixed":
        legend = ", ".join(f"{codec.present(symbol)}={claim}" for claim, symbol in codec.symbols.items())
        return f"Radio uses one-byte structured packets; the symbol legend is {legend}."
    if codec.name == "text":
        return (
            "Radio uses one ASCII letter: uppercase A/B/C locates the item; lowercase a/b/c says that route is open."
        )
    tokens = ", ".join(sorted(codec.present(symbol) for symbol in codec.symbols.values()))
    return (
        f"Radio uses opaque one-byte tokens {tokens}. No meaning legend is supplied; learn associations from examples."
    )


def action_messages(role, observation, codec):
    """Render only the role's wire-view observation and the protocol's public rules."""
    if observation["role"] != role:
        raise ValueError("observation role does not match policy role")
    visible = {key: value for key, value in observation.items() if key != "case_id"}
    return [
        {
            "role": "system",
            "content": ACTION_INSTRUCTIONS.format(role=role, guidance=ROLE_INSTRUCTIONS[role])
            + _protocol_instructions(codec),
        },
        {"role": "user", "content": json.dumps(visible, sort_keys=True, separators=(",", ":"), ensure_ascii=True)},
    ]


def protocol_rows(cases, codec):
    """Teach actions from a decoded-oracle observation; show only wire packets to the model."""
    for case in cases:
        mission = Mission(case, message_codec=codec, packet_view="wire")
        while not mission.done:
            actions = {}
            for role in ROLES:
                wire_observation = mission.observe(role)
                oracle_observation = mission.observe(role, packet_view="decoded")
                oracle = scripted_action(role, oracle_observation)
                transmitted = codec.present(codec.encode(oracle.message)) if oracle.message else ""
                action = Action(oracle.kind, oracle.target, transmitted)
                actions[role] = action
                yield {
                    "id": f"{case.id}:{mission.tick}:{role}:{codec.name}",
                    "messages": action_messages(role, wire_observation, codec)
                    + [{"role": "assistant", "content": action_text(action)}],
                }
            mission.step(actions)


def generate(out, train_cases, fresh_cases, calibration):
    """Write three SFT views over the same train cases and one frozen fresh manifest."""
    train_cases = tuple(train_cases)
    fresh_cases = tuple(fresh_cases)
    calibration = tuple(calibration)
    if not train_cases or not fresh_cases or not calibration:
        raise ValueError("train, fresh and calibration cases must be nonempty")
    if any(case.split != "train" for case in (*train_cases, *calibration)) or any(
        case.split != "fresh" for case in fresh_cases
    ):
        raise ValueError("training and calibration must use train-family cases; fresh cases are evaluation only")
    if any(case.budget != WIRE_BUDGET for case in (*train_cases, *fresh_cases, *calibration)):
        raise ValueError("all code-channel cases must use a three-byte wire budget")
    ids = [case.id for case in (*train_cases, *fresh_cases, *calibration)]
    if len(set(ids)) != len(ids):
        raise ValueError("train, fresh and calibration case IDs must not overlap")
    mapping, counts = calibrate_codebook(calibration)
    opaque = ClaimCodec("learned", mapping, "train-only calibrated fixed codebook")
    codecs = (*build_codecs()[:2], opaque)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train_cases.jsonl", (asdict(case) for case in train_cases))
    write_jsonl(out / "fresh_cases.jsonl", (asdict(case) for case in fresh_cases))
    rows = {}
    for codec in codecs:
        counter = 0

        def counted_rows(selected_codec=codec):
            nonlocal counter
            for row in protocol_rows(train_cases, selected_codec):
                counter += 1
                yield row

        write_jsonl(out / f"sft_{codec.name}.jsonl", counted_rows())
        rows[codec.name] = counter
    if len(set(rows.values())) != 1:
        raise ValueError("equal-protocol SFT views produced different numbers of turns")
    codebook = {
        "type": "fixed train-calibrated symbol assignment, not a learned VQ encoder",
        "claim_to_hex": {claim: value.hex() for claim, value in mapping.items()},
        "calibration_counts": counts,
        "calibration_case_sha256": case_hash(calibration),
        "calibration_case_count": len(calibration),
    }
    (out / "codebook.json").write_text(json.dumps(codebook, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "wire_budget_bytes": WIRE_BUDGET,
        "packet_header_bytes": 2,
        "train_case_sha256": case_hash(train_cases),
        "fresh_case_sha256": case_hash(fresh_cases),
        "calibration_case_sha256": case_hash(calibration),
        "train_cases": len(train_cases),
        "fresh_cases": len(fresh_cases),
        "fresh_seeds": sorted({int(case.id.split("-")[1]) for case in fresh_cases}),
        "sft_rows": rows,
        "policy_training_status": "not trained; SFT rows only",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-scenes-per-site", type=int, default=100)
    parser.add_argument("--fresh-scenes-per-seed", type=int, default=24)
    parser.add_argument("--calibration-scenes", type=int, default=96)
    args = parser.parse_args()
    if min(args.train_scenes_per_site, args.fresh_scenes_per_seed, args.calibration_scenes) < 1:
        parser.error("scene counts must be positive")
    train = [replace(case, budget=WIRE_BUDGET) for case in training_cases("central", args.train_scenes_per_site)]
    fresh = frozen_fresh_cases(args.fresh_scenes_per_seed)
    result = generate(args.out, train, fresh, calibration_cases(args.calibration_scenes))
    print(json.dumps(result, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
