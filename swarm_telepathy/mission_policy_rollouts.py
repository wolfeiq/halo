"""Collect paired, policy-generated mission continuations for Halo Offline GRPO."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .evaluate import BASE_MODEL, BASE_REVISION, TransformerPolicy, hash_file
from .mission import ROLES, Mission, case_from_dict
from .mission_data import read_jsonl, write_jsonl
from .mission_policy import action_messages, parse_action


def draw_seed(*parts):
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:4], "big")


def model_responses(policy, prompts, seed):
    responses, _ = policy(prompts, seed)
    if len(responses) != len(prompts) or not all(isinstance(response, str) for response in responses):
        raise ValueError("Policy must return one text response per role prompt")
    return responses


def team_score(result, budget):
    """Score grounded progress and completion, with explicit time, action and wire-byte costs."""
    progress = sum(bool(result[key]) for key in ("scout_found", "explorer_cleared", "manipulator_picked"))
    completion = 0.6 * result["success"]
    speed = 0.1 * (1 - result["ticks"] / result["deadline"]) if result["success"] else 0.0
    unsupported = 0.02 * min(result["unsupported_actions"], 10)
    wire = 0.05 * result["bytes_sent"] / (3 * budget * result["deadline"])
    return round(max(0.0, completion + 0.1 * progress + speed - unsupported - wire), 6)


def role_turn(mission, outputs):
    observations = {role: mission.observe(role) for role in ROLES}
    turns = [
        {"tick": mission.tick, "role": role, "observation": observations[role], "raw": outputs[index]}
        for index, role in enumerate(ROLES)
    ]
    mission.step({role: parse_action(outputs[index]) for index, role in enumerate(ROLES)})
    return turns


def continue_episode(mission, policy, seed, first_outputs):
    turns = role_turn(mission, first_outputs)
    while not mission.done:
        prompts = [action_messages(role, mission.observe(role)) for role in ROLES]
        outputs = model_responses(policy, prompts, draw_seed(seed, "continuation", mission.tick))
        turns.extend(role_turn(mission, outputs))
    result = mission.result()
    return result, turns


def collect_groups(cases, policy, *, group_size=4, max_groups_per_case=6, max_anchors_per_case=18, seed=1559):
    """Branch at identical role observations, then let the policy control all later turns."""
    if group_size < 2 or max_groups_per_case < 1 or max_anchors_per_case < 1:
        raise ValueError("group_size must be at least 2 and group and anchor caps positive")
    for case in cases:
        if case.split != "train":
            raise ValueError(f"Only train-split cases may produce GRPO groups: {case.id}")
        mission = Mission(case)
        emitted = 0
        attempted = 0
        while not mission.done and emitted < max_groups_per_case and attempted < max_anchors_per_case:
            prompts = {role: action_messages(role, mission.observe(role)) for role in ROLES}
            spine = model_responses(
                policy, [prompts[role] for role in ROLES], draw_seed(seed, case.id, "spine", mission.tick)
            )
            for role in ROLES:
                if emitted >= max_groups_per_case or attempted >= max_anchors_per_case:
                    break
                attempted += 1
                candidates = model_responses(
                    policy,
                    [prompts[role]] * group_size,
                    draw_seed(seed, case.id, "candidates", mission.tick, role),
                )
                candidates = list(dict.fromkeys(candidates))
                if len(candidates) < 2:
                    continue
                branches = []
                for candidate in candidates:
                    clone = deepcopy(mission)
                    first_outputs = list(spine)
                    first_outputs[ROLES.index(role)] = candidate
                    result, turns = continue_episode(
                        clone, policy, draw_seed(seed, case.id, "branch", mission.tick, role), first_outputs
                    )
                    branches.append({"raw": candidate, "reward": team_score(result, case.budget), "result": result, "turns": turns})
                rewards = [branch["reward"] for branch in branches]
                if len(set(rewards)) < 2:
                    continue
                emitted += 1
                group_id = f"{case.id}:{mission.tick}:{role}:policy"
                yield (
                    {
                        "id": group_id,
                        "prompt": prompts[role],
                        "completions": [[{"role": "assistant", "content": candidate}] for candidate in candidates],
                        "rewards": rewards,
                    },
                    {
                        "id": group_id,
                        "case": asdict(case),
                        "case_sha256": branches[0]["result"]["case_sha256"],
                        "trace_identity": branches[0]["result"]["trace_identity"],
                        "anchor_tick": mission.tick,
                        "role": role,
                        "shared_first_turn": {teammate: spine[index] for index, teammate in enumerate(ROLES) if teammate != role},
                        "branches": branches,
                    },
                )
            if emitted < max_groups_per_case and attempted < max_anchors_per_case:
                role_turn(mission, spine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True, help="Saved SFT LoRA adapter")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--seed", type=int, default=1559)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-groups-per-case", type=int, default=6)
    parser.add_argument("--max-anchors-per-case", type=int, default=18)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    if args.temperature <= 0 or args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Policy sampling requires positive temperature, batch size and token cap")
    cases = [case_from_dict(row) for row in read_jsonl(args.cases)]
    if not cases or len({case.id for case in cases}) != len(cases):
        parser.error("Case file must contain unique cases")
    policy = TransformerPolicy(
        args.model, args.revision, str(args.adapter), args.batch_size, "auto", args.temperature, args.max_new_tokens
    )
    policy.tokenizer.chat_template = Path(__file__).with_name("qwen3-4b-dispatch.jinja").read_text(encoding="utf-8")
    pairs = list(
        collect_groups(
            cases,
            policy,
            group_size=args.group_size,
            max_groups_per_case=args.max_groups_per_case,
            max_anchors_per_case=args.max_anchors_per_case,
            seed=args.seed,
        )
    )
    if not pairs:
        raise RuntimeError("Policy produced no nondegenerate groups; inspect its sampled missions before training")
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "train.jsonl", (group for group, _ in pairs))
    write_jsonl(args.out / "traces.jsonl", (trace for _, trace in pairs))
    weights = args.adapter / "adapter_model.safetensors"
    manifest = {
        "format": "Halo Offline GRPO per-role groups from complete policy-generated team continuations",
        "source_cases": str(args.cases),
        "source_cases_sha256": hash_file(args.cases),
        "model": args.model,
        "revision": args.revision,
        "adapter_sha256": hash_file(weights),
        "policy": policy.provenance(),
        "seed": args.seed,
        "temperature": args.temperature,
        "group_size_requested": args.group_size,
        "max_anchors_per_case": args.max_anchors_per_case,
        "groups": len(pairs),
        "completions": sum(len(group["completions"]) for group, _ in pairs),
        "reward": "0.6 success + 0.1 each confirmed target/cleared route/pickup + 0.1 success speed - 0.02 invalid action (capped at 10) - 0.05 normalized wire bytes; clipped at zero",
        "sha256": {name: hash_file(args.out / name) for name in ("train.jsonl", "traces.jsonl")},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"groups": manifest["groups"], "completions": manifest["completions"]}))  # noqa: T201


if __name__ == "__main__":
    main()
