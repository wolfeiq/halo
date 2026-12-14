"""Run paired multi-turn mission evaluations with role-local policy prompts."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .evaluate import BASE_MODEL, BASE_REVISION, TransformerPolicy, hash_file
from .mission import Action, Mission, case_from_dict, scripted_action
from .mission_data import ROLES, read_jsonl, write_jsonl
from .mission_policy import action_messages, parse_action


def run_cases(
    cases, mode, policy=None, *, no_message=False, absent=(), codec=None, packet_view="decoded", prompt_builder=None
):
    if mode == "model" and policy is None:
        raise ValueError("Model evaluation requires a policy")
    missions = [Mission(case, failed_roles=absent, message_codec=codec, packet_view=packet_view) for case in cases]
    while any(not mission.done for mission in missions):
        pending = [mission for mission in missions if not mission.done]
        requests = [
            (mission, role, mission.observe(role)) for mission in pending for role in ROLES if role not in absent
        ]
        outputs = []
        if mode == "model":
            prompts = [
                (prompt_builder or action_messages)(role, observation) for _, role, observation in requests
            ]
            outputs, _ = policy(prompts, 4171 + pending[0].tick)
            if len(outputs) != len(requests):
                raise ValueError("Policy returned a different number of actions than observations")
        actions_by_mission = {id(mission): {} for mission in pending}
        for index, (mission, role, observation) in enumerate(requests):
            action = parse_action(outputs[index]) if mode == "model" else scripted_action(role, observation, mode=mode)
            if no_message:
                action = replace(action, message="")
            actions_by_mission[id(mission)][role] = action
        for mission in pending:
            for role in absent:
                actions_by_mission[id(mission)][role] = Action("hold")
            mission.step(actions_by_mission[id(mission)])
    return [
        {
            **mission.result(),
            "case_id": mission.case.id,
            "split": mission.case.split,
            "mode": mode,
            "no_message": no_message,
            "absent": list(absent),
        }
        for mission in missions
    ]


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        seed = row["case_id"].split("-")[1]
        grouped[seed].append(row)
    results = []
    for seed, group in sorted(grouped.items()):
        results.append(
            {
                "seed": seed,
                "cases": len(group),
                "successes": sum(row["success"] for row in group),
                "success_rate": mean(row["success"] for row in group),
                "mean_ticks": mean(row["ticks"] for row in group),
                "mean_bytes_sent": mean(row["bytes_sent"] for row in group),
                "unsupported_actions": sum(row["unsupported_actions"] for row in group),
                "unsupported_claims": sum(row["unsupported_claims"] for row in group),
            }
        )
    return {
        "per_seed": results,
        "aggregate": {
            "cases": len(rows),
            "successes": sum(row["success"] for row in rows),
            "success_rate": mean(row["success"] for row in rows),
            "mean_ticks": mean(row["ticks"] for row in rows),
            "mean_bytes_sent": mean(row["bytes_sent"] for row in rows),
            "unsupported_actions": sum(row["unsupported_actions"] for row in rows),
            "unsupported_claims": sum(row["unsupported_claims"] for row in rows),
        },
    }


def paired_results(before, after):
    left = {row["case_id"]: row for row in before}
    right = {row["case_id"]: row for row in after}
    if len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
        raise ValueError("Paired mission results require the same unique case IDs")
    return {
        "pairs": len(left),
        "repaired": sum(not left[key]["success"] and right[key]["success"] for key in left),
        "broken": sum(left[key]["success"] and not right[key]["success"] for key in left),
        "unsupported_delta": sum(right[key]["unsupported_actions"] - left[key]["unsupported_actions"] for key in left),
        "unsupported_claim_delta": sum(
            right[key]["unsupported_claims"] - left[key]["unsupported_claims"] for key in left
        ),
        "bytes_delta": sum(right[key]["bytes_sent"] - left[key]["bytes_sent"] for key in left),
    }


def save_run(output, name, rows):
    directory = output / name
    write_jsonl(directory / "rollouts.jsonl", rows)
    summary = summarize(rows)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("model", "team", "independent"), default="model")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--adapter")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--no-message", action="store_true")
    parser.add_argument("--absent", nargs="*", choices=ROLES, default=[])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    args.revision = args.revision or (BASE_REVISION if args.model == BASE_MODEL else None)
    if args.compare and (args.mode != "model" or not args.adapter or args.no_message or args.absent):
        parser.error("--compare requires model mode and an adapter without intervention flags")
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.temperature < 0:
        parser.error("Batch size and token cap must be positive; temperature must be nonnegative")
    cases = [case_from_dict(row) for row in read_jsonl(args.cases)]
    if not cases or len({case.id for case in cases}) != len(cases):
        parser.error("Case file must contain unique cases")
    adapter_hashes = None
    if args.compare:
        adapter = Path(args.adapter)
        config_path = adapter / "adapter_config.json"
        weights_path = adapter / "adapter_model.safetensors"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            config.get("base_model_name_or_path") != args.model
            or config.get("peft_type") != "LORA"
            or config.get("bias") != "none"
            or config.get("revision") not in (None, args.revision)
        ):
            parser.error("Paired mission scoring requires a bias-free LoRA adapter for the requested model/revision")
        adapter_hashes = {path.name: hash_file(path) for path in (config_path, weights_path)}
    policy = (
        TransformerPolicy(
            args.model, args.revision, args.adapter, args.batch_size, "auto", args.temperature, args.max_new_tokens
        )
        if args.mode == "model"
        else None
    )
    if args.compare:
        with policy.model.disable_adapter():
            base = run_cases(cases, "model", policy)
        adapted = run_cases(cases, "model", policy)
        baseline = run_cases(cases, "team")
        silent = run_cases(cases, "team", no_message=True)
        independent = run_cases(cases, "independent")
        results = {
            "configuration": vars(args) | {"cases": str(args.cases)},
            "case_sha256": hash_file(args.cases),
            "adapter_sha256": adapter_hashes,
            "policy_provenance": policy.provenance(),
            "paired": paired_results(base, adapted),
            "base": save_run(args.out, "base", base),
            "adapter": save_run(args.out, "adapter", adapted),
            "scripted": save_run(args.out, "scripted", baseline),
            "no_message": save_run(args.out, "no_message", silent),
            "independent": save_run(args.out, "independent", independent),
        }
        (args.out / "comparison.json").write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"Paired mission results saved to {args.out / 'comparison.json'}")  # noqa: T201
        return
    rows = run_cases(cases, args.mode, policy, no_message=args.no_message, absent=args.absent)
    summary = save_run(args.out, "score", rows)
    print(json.dumps(summary["aggregate"], sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
