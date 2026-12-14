"""Audit checkpoint navigation on a development-only roster and a fixed panel of epoch-two mistakes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .delivery_data import accepted_carrier_moves, known_blocked_reason
from .delivery_env import DELIVERY_PROMPT_VERSIONS, DeliveryEnv
from .delivery_evaluation import ACTION_CLASSES, prompt_sha256, score_decisions, wilson_delivery_interval
from .delivery_mission_eval import evaluate_missions
from .delivery_navigation_metrics import summarize_navigation
from .delivery_policy_eval import CheckpointPolicy
from .delivery_route_policy import RouteCache
from .delivery_score_resume import publish_score, score_digest, score_resumable
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl, write_jsonl


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")


def replay_navigation(
    cases, archived, *, source_version="v1", panel_version="v1", deadline_buffer_ticks=0, build_panel=True
):
    """Verify each archived decision against a fresh replay and reconstruct its pre-action visible state."""
    by_id = {c["case_id"]: c for c in cases}
    episodes = archived["episodes"]
    splits = {case["split"] for case in cases}
    if len(cases) != len(by_id) or len(splits) != 1 or not splits <= {"development", "selection", "confirmation"}:
        raise ValueError("Expected distinct evaluation cases")
    if len(episodes) != len(by_id) or {e["case_id"] for e in episodes} != by_id.keys():
        raise ValueError("Development trajectory coverage differs from roster")

    panel, reasons = {}, Counter()
    attempts = 0
    for ep in episodes:
        case = by_id[ep["case_id"]]
        if ep["split"] != case["split"] or case["geometry_sha256"] != ep["geometry_sha256"]:
            raise ValueError(f"Geometry or split differs for {ep['case_id']}")
        env = DeliveryEnv(
            case["map_row"],
            case["settings"],
            prompt_version=source_version,
            deadline_buffer_ticks=deadline_buffer_ticks,
        )
        replay = (
            env
            if panel_version == source_version
            else DeliveryEnv(
                case["map_row"],
                case["settings"],
                prompt_version=panel_version,
                deadline_buffer_ticks=deadline_buffer_ticks,
            )
        )
        blocks = 0
        ep["expert_moves"] = env.expert_moves
        for idx, row in enumerate(ep["decisions"]):
            obs = env.observe()
            digest = prompt_sha256(obs["messages"])
            if digest != row["prompt_sha256"] or obs["role"] != row["role"] or env.tick != row["tick_before"]:
                raise ValueError(f"Archived prompt or clock mismatch in {ep['case_id']} at {idx}")
            action = row["action"]
            reason = None
            if obs["role"] == "carrier":
                row["accepted_shortest"] = action in accepted_carrier_moves(obs)
                row["cell_before"] = list(env.cell)
            if obs["role"] == "carrier" and action in obs["allowed_actions"]:
                reason = known_blocked_reason(obs, action)
                attempts += 1
                if reason:
                    reasons[reason] += 1
                    blocks += 1
                    if build_panel:
                        rendered = replay.observe()
                        key = f"{ep['case_id']}-{digest}"
                        accepted = accepted_carrier_moves(rendered)
                        if env.reference_action() not in accepted:
                            raise ValueError("Distance-field labels disagree with scripted reference")
                        panel.setdefault(
                            key,
                            {
                                **rendered,
                                "case_id": ep["case_id"],
                                "decision_id": key,
                                "geometry_sha256": ep["geometry_sha256"],
                                "split": "development",
                                "source_turn": idx,
                                "source_prompt_sha256": digest,
                                "prompt_sha256": prompt_sha256(rendered["messages"]),
                                "source_action": action,
                                "source_known_blocked_reason": reason,
                                "target_action": env.reference_action(),
                                "accepted_actions": list(accepted),
                            },
                        )
            if "known_blocked_reason" in row and row["known_blocked_reason"] != reason:
                raise ValueError("Archived known-blocked metric differs from replay")
            row["known_blocked_reason"] = reason
            event = env.step(action)
            if obs["role"] == "carrier" and "from_cell" in event:
                row.update(
                    cell_before=list(event["from_cell"]), reported_progress_cells=event["reported_progress_cells"]
                )
            if replay is not env:
                replay.step(action)
            if (
                event.get("blocked") != row["blocked"]
                or env.tick != row["tick_after"]
                or list(env.cell) != row["cell_after"]
                or event["reason"] != row["outcome"]
            ):
                raise ValueError(f"Archived transition mismatch in {ep['case_id']} at {idx}")
        if ep["delivered"] != env.success or ep["carrier_attempts"] != env.moves:
            raise ValueError(f"Archived terminal outcome mismatch in {ep['case_id']}")
        ep["known_blocked_attempts"] = blocks
    total = sum(reasons.values())
    archived["summary"].update(
        known_blocked_attempts=total,
        known_blocked_by_reason=dict(reasons),
        carrier_attempts=attempts,
        known_blocked_rate=total / attempts if attempts else None,
        wilson95=wilson_delivery_interval(sum(e["delivered"] for e in episodes), len(cases)),
    )
    summarize_navigation(archived)
    return list(panel.values())


def _score_panels(policy, cases, decisions, epoch2_trace, output, batch_size, precomputed, version, legal_mask):
    case_ids = {row["case_id"] for row in cases}
    radios = [r for r in decisions if r["role"] in ("scout", "explorer")]
    if (
        len(case_ids) != 32
        or Counter(r["role"] for r in radios) != {"scout": 32, "explorer": 128}
        or any(r["split"] != "development" or r["geometry_id"] not in case_ids for r in radios)
    ):
        raise ValueError("Expected the locked 32-mission development roster and 160 radio decisions")
    panel = replay_navigation(cases, epoch2_trace, panel_version=version)
    if not panel:
        raise ValueError("Epoch-two trace has no stuck states")
    radio_predictions = (
        policy.predict(radios, batch_size) if precomputed is None else read_jsonl(Path(precomputed) / "radio.jsonl")
    )
    if precomputed is not None:
        identity = json.loads((Path(precomputed) / "policy.json").read_bytes())
        if identity != policy.identity or any(r["policy_sha256"] != policy.policy_sha256 for r in radio_predictions):
            raise ValueError("Precomputed mission and radio outputs belong to a different checkpoint")
    panel_predictions = (
        policy.predict(panel, batch_size, legal_mask=True) if legal_mask else policy.predict(panel, batch_size)
    )
    scores = score_decisions(radios + panel, radio_predictions + panel_predictions, ACTION_CLASSES)
    if scores["missing_predictions"]:
        raise ValueError("Checkpoint predictions incomplete")
    write_jsonl(output / "stuck-panel.jsonl", panel)
    write_jsonl(output / "stuck-predictions.jsonl", panel_predictions)
    write_jsonl(output / "radio-predictions.jsonl", radio_predictions)
    targets = {r["decision_id"]: r for r in panel + radios}
    correct = Counter(
        r["role"]
        for r in radio_predictions + panel_predictions
        if r["action"] in targets[r["decision_id"]]["accepted_actions"]
    )
    return {
        "protocol": version,
        "role_scores": scores["roles"],
        "role_correct": {role: correct[role] for role in ACTION_CLASSES},
        "stuck_states": len(panel),
        "stuck_accuracy": correct["carrier"] / len(panel),
        "fixed_panel_definition": "One per distinct (case_id, epoch-2 full-team pre-action prompt SHA-256).",
        "policy_identity": policy.identity,
        "policy_sha256": policy.policy_sha256,
    }


def evaluate_checkpoint(
    policy,
    cases,
    decisions,
    epoch2_trace,
    output,
    *,
    batch_size=8,
    mission_batch_size=16,
    memory=False,
    precomputed=None,
    prompt_version=None,
    legal_mask=False,
    revisit_guard=False,
    route_plan=False,
    map_format="F0",
    fair_route=False,
    route_cache=None,
    resume_identity=None,
    durability_dir=None,
    deadline_buffer_ticks=0,
    modes=("full", "correct"),
):
    """Score one policy on fixed development inputs, checking archived prompts and mission transitions."""
    version = prompt_version or ("v2" if memory else "v1")
    if revisit_guard and not legal_mask:
        raise ValueError("The revisit guard requires a legal-move mask")
    if fair_route and not route_plan:
        raise ValueError("A fair route prompt requires route generation")
    if map_format != "F0" and (version != "v3" or decisions is not None or precomputed is not None):
        raise ValueError("Map formats require live v3 missions without historical panels")
    if route_plan and version != "v3":
        raise ValueError("The carrier route instruction requires prompt v3")
    if (revisit_guard or route_plan) and decisions is not None:
        raise ValueError("Historical exact-menu mistake panels cannot represent free replies or mission-wide revisits")
    if precomputed is not None and (
        route_plan or revisit_guard or deadline_buffer_ticks or legal_mask or version not in ("v1", "v2")
    ):
        raise ValueError("Legacy precomputed files cannot represent a changed controller or deadline")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if durability_dir is not None and resume_identity is None:
        raise ValueError("A durability directory requires a registered resumable score")
    if resume_identity is not None and (precomputed or decisions is not None or mission_batch_size != 1):
        raise ValueError("Resumable scores require live width-one mission inference without historical panels")
    if (output / "summary.json").exists():
        raise FileExistsError(f"Evaluation already complete at {output}")
    split_set = {case["split"] for case in cases}
    if len(split_set) != 1 or not split_set <= {"development", "selection", "confirmation"}:
        raise ValueError("Navigation evaluations require one development, selection or confirmation roster")
    split = split_set.pop()
    if not modes or set(modes) - {"correct", "full"} or len(modes) != len(set(modes)):
        raise ValueError("Use distinct correct and/or full controller modes")
    summary = {
        "protocol": version,
        "split": split,
        "legal_mask": legal_mask,
        "route_plan": route_plan,
        **({"map_format": map_format, "fair_route": fair_route} if map_format != "F0" or fair_route else {}),
        "revisit_guard": revisit_guard,
        "deadline_buffer_ticks": deadline_buffer_ticks,
        "mission_batch_size": mission_batch_size,
        "panel_batch_size": batch_size,
        "policy_sha256": policy.policy_sha256,
        "policy_identity": policy.identity,
    }
    if (decisions is None) != (epoch2_trace is None):
        raise ValueError("Supply both radio decisions and archived epoch-two trajectories to score panels")
    if decisions is not None:
        if split != "development":
            raise ValueError("Development panels may only be scored with the fixed development roster")
        summary.update(
            _score_panels(policy, cases, decisions, epoch2_trace, output, batch_size, precomputed, version, legal_mask)
        )

    def activate(role):
        if role in policy.role_adapters:
            policy.model.set_adapter(policy.role_adapters[role])

    identity = score_digest(
        {"settings": summary, "modes": list(modes), "roster": cases, "registration": resume_identity}
    )
    for name in modes:

        def score(subset, mode=name):
            return evaluate_missions(
                policy.model,
                policy.tokenizer,
                subset,
                activate_role=activate,
                max_turns=40,
                forward_batch_size=mission_batch_size,
                scripted_radio=mode == "correct",
                prompt_version=version,
                split=split,
                legal_mask=legal_mask,
                revisit_guard=revisit_guard,
                route_plan=route_plan,
                map_format=map_format,
                fair_route=fair_route,
                route_cache=route_cache,
                deadline_buffer_ticks=deadline_buffer_ticks,
            )

        if resume_identity is not None:
            result = score_resumable(
                cases, name, output, identity, score, route_plan=route_plan, durability_dir=durability_dir
            )
        elif precomputed is None:
            result = score(cases)
        else:
            result = json.loads((Path(precomputed) / f"{name}.json").read_bytes())
        for ep in result["episodes"]:
            for turn in ep["decisions"]:
                expected = "scripted" if name == "correct" and turn["role"] != "carrier" else "policy"
                if turn["controller"] != expected:
                    raise ValueError(f"Unexpected {name} controller in {ep['case_id']}")
        replay_navigation(
            cases,
            result,
            source_version=version,
            panel_version=version,
            deadline_buffer_ticks=deadline_buffer_ticks,
            build_panel=False,
        )
        mode_path = output / f"{name}.json"
        if resume_identity is not None:
            mode_sha = score_digest(result)
            result["score_receipt"] = {"identity_sha256": identity, "mode": name, "trace_sha256": mode_sha}
            if mode_path.exists():
                if score_digest(json.loads(mode_path.read_bytes())) != score_digest(result):
                    raise ValueError(f"Published {name} mode differs from its verified mission receipts")
            else:
                publish_score(mode_path, result)
        else:
            _write(mode_path, result)
        summary[name] = result["summary"]
    publish_score(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--epoch2-trace", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mission-batch-size", type=int, default=16)
    parser.add_argument("--prompt-version", choices=DELIVERY_PROMPT_VERSIONS)
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--revisit-guard", action="store_true")
    parser.add_argument("--route-plan", action="store_true")
    parser.add_argument("--map-format", choices=("F0", "F1", "F2", "F3"), default="F0")
    parser.add_argument("--fair-route", action="store_true")
    parser.add_argument("--resume-identity", type=Path)
    parser.add_argument("--durability-dir", type=Path)
    parser.add_argument("--route-cache", type=Path)
    parser.add_argument("--deadline-buffer-ticks", type=int, default=0)
    parser.add_argument("--modes", choices=("correct", "full"), nargs="+", default=("full", "correct"))
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--precomputed", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    args.model, args.revision = BASE_MODEL, BASE_REVISION
    args.profile = "trained" if args.checkpoint else "sft" if args.adapter else "frozen"
    if args.adapter and hash_file(args.adapter / "adapter_model.safetensors") != args.adapter_sha256:
        raise ValueError("Adapter digest missing or different before loading")
    policy = CheckpointPolicy(args)
    if args.route_cache and not args.route_plan:
        raise ValueError("--route-cache requires --route-plan")
    cache = (
        RouteCache(args.route_cache, f"{policy.policy_sha256}-{args.dtype}-{args.device}")
        if args.route_cache
        else None
    )
    evaluate_checkpoint(
        policy,
        read_jsonl(args.cases),
        read_jsonl(args.decisions) if args.decisions else None,
        json.loads(args.epoch2_trace.read_bytes()) if args.epoch2_trace else None,
        args.output,
        memory=args.memory,
        prompt_version=args.prompt_version,
        legal_mask=args.mask,
        revisit_guard=args.revisit_guard,
        route_plan=args.route_plan,
        map_format=args.map_format,
        fair_route=args.fair_route,
        route_cache=cache,
        durability_dir=args.durability_dir,
        resume_identity=hash_file(args.resume_identity) if args.resume_identity is not None else None,
        deadline_buffer_ticks=args.deadline_buffer_ticks,
        modes=args.modes,
        batch_size=args.batch_size,
        mission_batch_size=args.mission_batch_size,
        precomputed=args.precomputed,
    )
    if cache is not None:
        cache.close()


if __name__ == "__main__":
    main()
