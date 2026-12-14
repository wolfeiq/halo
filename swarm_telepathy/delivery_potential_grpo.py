"""Run a registered potential-shaped carrier update from its selected Stage 3 checkpoint."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from .delivery_data import build_prompt_index, case_footprints
from .delivery_env import DeliveryEnv
from .delivery_online import (
    DEFAULTS,
    build_rollout_record,
    check_resume,
    digest,
    load_cases,
    load_policy,
    optimize,
    optimizer_for,
    resolve_training_assets,
    rollout,
    save_checkpoint,
    write_json,
)
from .delivery_potential import KLStepRejected, bounded_carrier_update, resolve_kl_coefficient
from .evaluate import BASE_MODEL, BASE_REVISION


def verify_entry(summary, adapter_sha256, prompt_version):
    """Raise unless the unmasked Stage 3 checkpoint and its measured radio scores qualify."""
    radios = summary["role_scores"]
    if (
        summary["correct"]["missions"] != 32
        or not 22 <= summary["correct"]["deliveries"] <= 25
        or any(radios[r]["balanced_accuracy"] < 0.95 for r in ("scout", "explorer"))
        or summary["policy_identity"]["adapters"]["shared"]["adapter_model.safetensors"] != adapter_sha256
        or summary["protocol"] != prompt_version
        or summary["legal_mask"]
    ):
        raise ValueError("The supplied unmasked winner does not qualify for Stage 4")


def verify_rosters(directory):
    """Return registered training batches, checking both gate-state footprints against prior exclusions."""
    inventory = json.loads((directory / "rl-exclusions.json").read_bytes())
    footprints = set(inventory["footprints"])
    batches = []
    for step in range(1, 5):
        cases = load_cases(directory / f"rl-{step}.jsonl", split="train")
        shapes = [shape for case in cases for shape in case_footprints(case)]
        if len(cases) != 32 or sum(case["settings"]["changed"] for case in cases) != 16:
            raise ValueError("Every Stage 4 update needs 32 fresh training layouts, half with a closed gate")
        if len(set(shapes)) != 64 or not footprints.isdisjoint(shapes):
            raise ValueError("Stage 4 layouts overlap historical, selection or prior-update layouts")
        footprints.update(shapes)
        batches.append(cases)
    return batches


def run_update(args):
    if (
        digest(args.protocol) != args.protocol_sha256
        or digest(args.anchor / "adapter_model.safetensors") != args.anchor_sha256
    ):
        raise ValueError("Registered protocol or starting adapter has changed")
    verify_entry(json.loads(args.gate.read_bytes()), args.anchor_sha256, args.prompt_version)
    batches = verify_rosters(args.cases_dir)
    config = {
        **DEFAULTS,
        "role": "carrier",
        "train_roles": ["carrier"],
        "carrier_reward": "potential_delivery",
        "reference_adapter": str(args.anchor),
        "model_name_or_path": BASE_MODEL,
        "model_revision": BASE_REVISION,
        "behavior_logp_tolerance": 0.0,
        "optimization_batch_size": 4,
        "groups_per_update": 32,
        "samples_per_group": 8,
        "seed": 61092026,
        "environment_kwargs": {"deadline_buffer_ticks": 18, "prompt_version": args.prompt_version},
    }
    signature = {
        **config,
        "initial_assets": resolve_training_assets(config),
        "protocol_sha256": args.protocol_sha256,
        "gate_sha256": digest(args.gate),
        "excluded_footprints_sha256": digest(args.cases_dir / "rl-exclusions.json"),
        "roster_sha256": [digest(args.cases_dir / f"rl-{step}.jsonl") for step in range(1, 5)],
    }
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    rejections = sorted(out.glob("rejected-*.json"))
    if rejections:
        if len(rejections) == 1 and rejections[0].name == f"rejected-{args.step:06d}.json":
            record = json.loads(rejections[0].read_bytes())
            if record["signature"] == signature and record["update"]["step"] == args.step:
                return None
        raise RuntimeError("Stage 4 stopped at a rejected update")
    completed = sorted(out.glob("checkpoint-*"))
    target = out / f"checkpoint-{args.step:06d}"
    if target in completed:
        if check_resume(target, signature) != args.step:
            raise ValueError("Existing checkpoint step mismatch")
        return target
    previous = [out / f"checkpoint-{step:06d}" for step in range(1, args.step)]
    if completed != previous:
        raise ValueError("Stage 4 requires an unbroken registered checkpoint sequence")
    prior = previous[-1] if previous else None
    if prior and check_resume(prior, signature) != args.step - 1:
        raise ValueError("Parent checkpoint step mismatch")
    torch.manual_seed(config["seed"])
    model, tokenizer = load_policy(config, prior)
    optimizer = optimizer_for(model, config)
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    if prior:
        state = torch.load(prior / "trainer-state.pt", map_location="cpu", weights_only=True)
        generator.set_state(state["generator"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        optimizer.load_state_dict(state["optimizer"])
        config["beta"] = state["progress"]["next_beta"]
        del state
    cases = batches[args.step - 1]
    episodes = rollout(model, tokenizer, cases, DeliveryEnv, config, generator, prompt_index=build_prompt_index(cases))
    if len(episodes) != 256 or any(not ep.done for ep in episodes):
        raise ValueError("Every branch must reach an environment terminal within the rollout budget")
    try:
        metrics, diagnostics = bounded_carrier_update(
            optimizer,
            lambda: optimize(model, tokenizer, optimizer, episodes, config),
            config["learning_rate"],
        )
    except KLStepRejected as exc:
        record = build_rollout_record(
            episodes, config, args.step, {"optimizer_step_applied": False, "kl_trials": exc.trials}, {}, None
        )
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            rejection = Path(tmp) / "rejected.json"
            write_json(rejection, {"signature": signature, "update": record})
            rejection.replace(out / f"rejected-{args.step:06d}.json")
        return None
    metrics["kl_beta"] = config["beta"]
    metrics["next_kl_beta"] = resolve_kl_coefficient(config["beta"], metrics["roles"]["carrier"]["post_full_menu_kl"])
    update = build_rollout_record(episodes, config, args.step, metrics, diagnostics, curriculum=None)
    ck = save_checkpoint(
        out,
        model,
        config,
        signature,
        optimizer,
        generator,
        args.step,
        progress={"next_beta": metrics["next_kl_beta"]},
        update=update,
        cases_data=(json.dumps(cases, allow_nan=False) + "\n").encode(),
        evaluate=True,
    )
    if check_resume(ck, signature) != args.step:
        raise ValueError("Saved carrier checkpoint failed integrity verification")
    return ck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--anchor-sha256", required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-version", choices=("v2", "v3"), required=True)
    parser.add_argument("--step", type=int, choices=range(1, 5), required=True)
    run_update(parser.parse_args())


if __name__ == "__main__":
    main()
