"""Measure cooperative deliveries and simulated timing on a fixed grid mission roster."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch

from .delivery_data import build_prompt_index
from .delivery_evaluation import prompt_sha256
from .delivery_map_training_data import carrier_observation
from .delivery_missions import rollout_missions as _rollout
from .delivery_policy import action_menus, controller_logps
from .delivery_policy_eval import CheckpointPolicy
from .delivery_route_policy import route_choices, summarize_routes
from .delivery_route_training import route_observation
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl

PROFILES = ("scripted", "frozen", "sft", "trained")


def _evaluate_model(
    model,
    tokenizer,
    cases,
    split,
    activate_role,
    max_turns,
    forward_batch_size,
    prompt_index,
    *,
    scripted_radio=False,
    prompt_version="v1",
    legal_mask=False,
    revisit_guard=False,
    route_plan=False,
    map_format="F0",
    fair_route=False,
    route_cache=None,
    deadline_buffer_ticks=0,
):
    if forward_batch_size < 1:
        raise ValueError("forward_batch_size must be positive")
    was_training = model.training
    adapter = getattr(model, "active_adapter", None)
    grad_flags = [(p, p.requires_grad) for p in model.parameters()]

    def choose(role, observations):
        activate_role(role)
        if fair_route or map_format != "F0":
            observations = [carrier_observation(obs, map_format, plan=fair_route) for obs in observations]
        if route_plan and role == "carrier":
            return route_choices(
                model,
                tokenizer,
                observations if fair_route else [route_observation(obs) for obs in observations],
                forward_batch_size=forward_batch_size,
                legal_mask=legal_mask,
                revisit_guard=revisit_guard,
                cache=route_cache,
            )
        laws = action_menus(model, tokenizer, observations, forward_batch_size=forward_batch_size)
        actions = [
            law.actions[
                int(controller_logps(law, obs, legal_mask=legal_mask, revisit_guard=revisit_guard)[0].argmax().item())
            ]
            for law, obs in zip(laws, observations, strict=True)
        ]
        if map_format != "F0" and role == "carrier":
            return [
                {"action": action, "model_prompt_sha256": prompt_sha256(obs["messages"])}
                for obs, action in zip(observations, actions, strict=True)
            ]
        return actions

    try:
        model.eval()
        with torch.inference_mode():
            result = _rollout(
                cases,
                split,
                choose,
                max_turns,
                prompt_index,
                scripted_radio=scripted_radio,
                prompt_version=prompt_version,
                legal_mask=legal_mask,
                revisit_guard=revisit_guard,
                deadline_buffer_ticks=deadline_buffer_ticks,
            )
            if route_plan:
                result["summary"]["route_metrics"] = summarize_routes(result["episodes"])
            return result
    finally:
        if adapter is not None and hasattr(model, "set_adapter"):
            model.set_adapter(adapter)
        for p, flag in grad_flags:
            if p.requires_grad != flag:
                p.requires_grad_(flag)
        model.train(was_training)


def _checkpoint_rollout(policy, cases, split, max_turns, batch_size, index):
    def activate(role):
        if role in policy.role_adapters:
            policy.model.set_adapter(policy.role_adapters[role])

    return _evaluate_model(policy.model, policy.tokenizer, cases, split, activate, max_turns, batch_size, index)


def evaluate_missions(
    model,
    tokenizer,
    cases,
    *,
    activate_role,
    max_turns,
    forward_batch_size=16,
    prompt_index=None,
    scripted_radio=False,
    prompt_version="v1",
    legal_mask=False,
    revisit_guard=False,
    route_plan=False,
    map_format="F0",
    fair_route=False,
    route_cache=None,
    deadline_buffer_ticks=0,
    split="development",
):
    """Run greedy closed-loop development episodes, restoring the model's adapter, gradient flags and train mode."""
    return _evaluate_model(
        model,
        tokenizer,
        cases,
        split,
        activate_role,
        max_turns,
        forward_batch_size,
        prompt_index,
        scripted_radio=scripted_radio,
        prompt_version=prompt_version,
        deadline_buffer_ticks=deadline_buffer_ticks,
        legal_mask=legal_mask,
        revisit_guard=revisit_guard,
        route_plan=route_plan,
        map_format=map_format,
        fair_route=fair_route,
        route_cache=route_cache,
    )


def _identity(args):
    full_cases = read_jsonl(args.cases)
    if not full_cases or any(c["split"] != args.split for c in full_cases):
        raise ValueError("Case file does not match the declared split")
    if len(set(args.profiles)) != len(args.profiles):
        raise ValueError("Duplicate profiles")
    if args.max_turns < 1 or args.batch_size < 1:
        raise ValueError("Evaluation horizons and batch sizes must be positive")
    identity = {
        "split": args.split,
        "roster_sha256": hash_file(args.cases),
        "missions": len(full_cases),
        "profiles": list(args.profiles),
        "model": args.model,
        "revision": args.revision,
        "max_turns": args.max_turns,
        "batch_size": args.batch_size,
        "device": args.device,
        "dtype": args.dtype,
        "protocol": "grid-exact-menu-greedy-v1",
    }
    if "trained" in args.profiles:
        if args.checkpoint is None:
            raise ValueError("trained requires --checkpoint")
        identity["trained_manifest_sha256"] = hash_file(args.checkpoint / "manifest.json")
    if "sft" in args.profiles:
        if args.adapter is None:
            raise ValueError("sft requires --adapter")
        identity["sft_sha256"] = {
            f: hash_file(args.adapter / f) for f in ("adapter_model.safetensors", "adapter_config.json")
        }
    if Path(args.model).is_dir():
        files = sorted(Path(args.model).glob("*.safetensors"))
        if not files:
            raise ValueError("Local model has no safetensors weights")
        identity["local_base_sha256"] = {p.name: hash_file(p) for p in files}
    return identity


def _save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("lock", "run"))
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("development", "test"))
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    args = parser.parse_args()
    identity = _identity(args)
    if args.command == "lock":
        args.lock.parent.mkdir(parents=True, exist_ok=True)
        with args.lock.open("x") as f:
            json.dump(identity, f, sort_keys=True, indent=2)
            f.write("\n")
        return
    if json.loads(args.lock.read_bytes()) != identity:
        raise ValueError("Checkpoint, roster, or protocol differs from the declared evaluation lock")
    if not args.output or args.output.exists():
        raise ValueError("Use a new --output directory for blind results")
    cases_bytes = args.cases.read_bytes()
    if hashlib.sha256(cases_bytes).hexdigest() != identity["roster_sha256"]:
        raise ValueError("Roster changed after lock verification")
    cases = [json.loads(line) for line in cases_bytes.splitlines() if line.strip()]
    index = build_prompt_index(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        reports = {}
        for profile in args.profiles:
            if profile == "scripted":
                result = _rollout(cases, args.split, None, args.max_turns, index)
            else:
                config = argparse.Namespace(**vars(args))
                config.profile = profile
                config.checkpoint = args.checkpoint if profile == "trained" else None
                config.adapter = args.adapter if profile == "sft" else None
                policy = CheckpointPolicy(config)

                result = _checkpoint_rollout(policy, cases, args.split, args.max_turns, args.batch_size, index)
                _save(stage / f"{profile}-policy.json", policy.identity)
                del policy
            reports[profile] = result["summary"]
            _save(stage / f"{profile}.json", result)
        if _identity(args) != identity:
            raise ValueError("A locked input changed during evaluation")
        _save(stage / "summary.json", {"lock_sha256": hash_file(args.lock), "controls": identity, "profiles": reports})
        os.rename(stage, args.output)


if __name__ == "__main__":
    main()
