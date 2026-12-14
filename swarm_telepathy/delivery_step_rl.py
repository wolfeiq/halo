"""Run budgeted carrier step-level RL with fresh groups, anchored checkpoints and guarded S5 selection."""

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean

import torch

from .delivery_online import DEFAULTS, digest, load_cases, load_policy, optimizer_for
from .delivery_policy_eval import resolve_pinned_snapshot
from .delivery_potential import resolve_kl_coefficient
from .delivery_step_policy import StepPolicy, optimize_states
from .delivery_step_rollout import collect_focal_states
from .evaluate import BASE_MODEL, BASE_REVISION

logger = logging.getLogger(__name__)


class BudgetExpired(Exception):
    """The registered H200 wall-time allowance has elapsed."""


def _read(path):
    return json.loads(path.read_bytes())


def _publish(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def _require_time(deadline):
    if time.monotonic() >= deadline:
        raise BudgetExpired


def _durable(directory, token, deadline):
    if directory is None:
        return
    directory.mkdir(exist_ok=True, parents=True)
    marker = directory / token
    marker.with_suffix(".waiting").touch()
    timeout = time.monotonic() + 300
    while not marker.with_suffix(".ack").is_file():
        _require_time(deadline)
        if time.monotonic() > timeout:
            raise TimeoutError(f"Missing durable volume acknowledgement for {token}")
        time.sleep(0.25)


def _selection_point(args, update, checkpoint, summary_path):
    summary = _read(summary_path)
    adapter_sha = digest(checkpoint / "adapter_model.safetensors")
    if (
        summary["correct"]["missions"] != 256
        or summary["split"] != "selection"
        or summary["deadline_buffer_ticks"] != 18
        or summary["mission_batch_size"] != 1
        or not summary["revisit_guard"]
        or not summary["legal_mask"]
        or summary.get("map_format", "F0") != args.map_format
        or summary["route_plan"] != args.route_plan
        or summary["policy_identity"]["adapters"]["shared"]["adapter_model.safetensors"] != adapter_sha
    ):
        raise ValueError(f"S5 selection inputs or adapter differ at update {update}")
    episodes = _read(summary_path.with_name("correct.json"))["episodes"]
    expected = load_cases(args.selection, split="selection")
    actual_ids = [(ep["case_id"], ep["geometry_sha256"]) for ep in episodes]
    if actual_ids != [(case["case_id"], case["geometry_sha256"]) for case in expected]:
        raise ValueError("S5 selection trace differs from the input roster")
    if sum(bool(ep["delivered"]) for ep in episodes) != summary["correct"]["deliveries"]:
        raise ValueError("S5 selection count differs from the trajectory")
    return {
        "update": update,
        "adapter_path": str(checkpoint),
        "adapter_sha256": adapter_sha,
        "deliveries": summary["correct"]["deliveries"],
        "progress_rate": summary["correct"]["progress_rate"],
        "score_sha256": digest(summary_path),
        "trace_sha256": digest(summary_path.with_name("correct.json")),
    }


def _evaluate(args, update, path, deadline):
    target = args.output / f"selection-{update:04d}"
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".evaluate-") as tmp:
            out = Path(tmp) / "score"
            cmd = [
                sys.executable,
                "-m",
                "swarm_telepathy.delivery_navigation_eval",
                "--cases",
                str(args.selection),
                "--output",
                str(out),
                "--adapter",
                str(path),
                "--adapter-sha256",
                digest(path / "adapter_model.safetensors"),
                "--batch-size",
                "1",
                "--mission-batch-size",
                "1",
                "--modes",
                "correct",
                "--deadline-buffer-ticks",
                "18",
                "--prompt-version",
                "v3",
                "--map-format",
                args.map_format,
                "--mask",
                "--revisit-guard",
            ]
            if args.route_plan:
                cmd += ["--route-plan", "--fair-route"]
            _require_time(deadline)
            try:
                subprocess.run(cmd, check=True, timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                raise BudgetExpired from exc
            _require_time(deadline)
            out.replace(target)
    return _selection_point(args, update, path, target / "summary.json")


def _rollout_rows(states):
    for state in states:
        group_mean = mean(trace["return_value"] for trace in state.branches)
        choices = []
        for sample, trace in zip(state.samples, state.branches, strict=True):
            obs = {
                "action": sample.action,
                "behavior_menu_logps": sample.logps,
                "suffix": trace,
                "advantage": trace["return_value"] - group_mean,
            }
            if sample.menu is not None:
                menu = sample.menu
                obs["move_token_ids"] = [p[0] for p in menu.tokens]
                obs["prefix_sha256"] = hashlib.sha256(
                    json.dumps(menu.prompt, separators=(",", ":")).encode()
                ).hexdigest()
            if sample.reply is not None:
                obs["sampled_route_reply"] = sample.reply
            choices.append(obs)
        yield {
            "case_id": state.case_id,
            "geometry_sha256": state.geometry,
            "decision_index": state.index,
            "distance_before": state.distance,
            "executed_action": state.samples[0].action,
            "group_mean": group_mean,
            "candidates": choices,
        }


def _save_update(out, update, cases_path, states, model, optimizer, metrics, identity, deadline):
    folder = out / f"update-{update:04d}"
    with tempfile.TemporaryDirectory(dir=out, prefix=".update-") as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        shutil.copyfile(cases_path, stage / "cases.jsonl")
        with (stage / "visits.jsonl").open("w") as stream:
            for row in _rollout_rows(states):
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        model.save_pretrained(stage / "peft", selected_adapters=["carrier"])
        (stage / "peft" / "carrier").replace(stage / "checkpoint")
        shutil.rmtree(stage / "peft")
        torch.save(optimizer.state_dict(), stage / "optimizer.pt")
        hashes = {str(f.relative_to(stage)): digest(f) for f in stage.rglob("*") if f.is_file()}
        _publish(stage / "metrics.json", {**metrics, "identity": identity, "files": hashes, "update": update})
        _require_time(deadline)
        stage.replace(folder)
    return folder


def _verify_resume(directory, identity):
    metrics = _read(directory / "metrics.json")
    if metrics["identity"] != identity:
        raise ValueError("RL checkpoint belongs to a different study or seed")
    for name, sha in metrics["files"].items():
        if digest(directory / name) != sha:
            raise ValueError(f"Corrupt RL checkpoint member {name}")
    return metrics


def run(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if (
        digest(args.protocol) != args.protocol_sha256
        or digest(args.anchor / "adapter_model.safetensors") != args.anchor_sha256
    ):
        raise ValueError("Input protocol or starting adapter SHA-256 differs")
    if not 0 < args.budget_seconds <= 5400:
        raise ValueError("Each seed has at most 5,400 H200 seconds")
    identity = {
        "anchor_sha256": args.anchor_sha256,
        "protocol_sha256": args.protocol_sha256,
        "seed_number": args.seed_number,
        "map_format": args.map_format,
        "route_plan": args.route_plan,
        "selection_sha256": digest(args.selection),
        "anchor_score_sha256": digest(args.anchor_score),
    }
    clock = out / "budget-clock.json"
    if clock.is_file():
        prior_clock = _read(clock)
        if prior_clock["identity"] != identity or prior_clock["budget_seconds"] != args.budget_seconds:
            raise ValueError("Existing budget clock contradicts run identity")
        # The provider subtracts already allocated H200 seconds from the new attempt's start, excluding idle time.
        started = args.started_epoch if args.started_epoch is not None else prior_clock["started_epoch"]
    else:
        # Count Python startup and model-library imports even when no outer driver supplies an earlier clock.
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        process_start = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]) / os.sysconf(
            "SC_CLK_TCK"
        )
        started = args.started_epoch or time.time() - max(0, uptime - process_start)
        _publish(clock, {"identity": identity, "started_epoch": started, "budget_seconds": args.budget_seconds})
    if started > time.time():
        raise ValueError("Allocated budget cannot start in the future")
    deadline = time.monotonic() + max(0, started + args.budget_seconds - time.time())
    initial = _selection_point(args, 0, args.anchor, args.anchor_score)
    summary = out / "selected.json"
    if summary.is_file():
        selected = _read(summary)
        if (
            selected["identity"] != identity
            or digest(Path(selected["adapter_path"]) / "adapter_model.safetensors") != selected["adapter_sha256"]
        ):
            raise ValueError("Published R selection failed verification")
        return selected
    points = [initial]
    prior_updates = sorted(out.glob("update-[0-9][0-9][0-9][0-9]"))
    if prior_updates != [out / f"update-{u:04d}" for u in range(1, len(prior_updates) + 1)]:
        raise ValueError("Missing intermediate R checkpoint")
    completed = len(prior_updates)
    prior = _verify_resume(prior_updates[-1], identity) if prior_updates else None
    if prior and time.time() - started + 1 < prior["elapsed_seconds"]:
        raise ValueError("Provider budget omits time already consumed by a completed R update")
    for update in range(5, completed + 1, 5):
        folder = out / f"selection-{update:04d}"
        if folder.is_dir():
            points.append(
                _selection_point(args, update, out / f"update-{update:04d}/checkpoint", folder / "summary.json")
            )
        elif update < completed:
            raise ValueError("Missing required intermediate S5 evaluation")
    path = prior_updates[-1] / "checkpoint" if completed else args.anchor
    seed = 91072026 + (args.seed_number - 1) * 10000
    lr = 5e-6 if not prior else prior["lr"]
    beta = 0.02 if not prior else prior["next_beta"]
    phase = "model_initialization"
    try:
        _require_time(deadline)
        snapshot = resolve_pinned_snapshot(BASE_MODEL, BASE_REVISION)
        config = {
            **DEFAULTS,
            "role": "carrier",
            "train_roles": ["carrier"],
            "reference_adapter": str(args.anchor),
            "initial_adapters": {"carrier": str(path)},
            "model_name_or_path": str(snapshot),
            "model_revision": BASE_REVISION,
            "learning_rate": lr,
        }
        model, tokenizer = load_policy(config, None)
        optimizer = optimizer_for(model, config)
        if completed:
            optimizer.load_state_dict(
                torch.load(prior_updates[-1] / "optimizer.pt", map_location="cpu", weights_only=True)
            )
        while True:
            if completed and completed % 5 == 0 and points[-1]["update"] != completed:
                phase = "S5-evaluation"
                points.append(_evaluate(args, completed, path, deadline))
                _durable(args.durability_dir, f"rl-s{args.seed_number}-selection-{completed}", deadline)
            _require_time(deadline)
            step = completed + 1
            cases_path = args.cases_dir / f"R-s{args.seed_number}-u{step}.jsonl"
            layout = _read(args.cases_dir / f"wave-{step}" / "layout-audit.json")["rosters"][cases_path.stem]
            cases = load_cases(cases_path, split="train")
            if (
                len(cases) != 64
                or len({c["geometry_sha256"] for c in cases}) != 64
                or layout["file_sha256"] != digest(cases_path)
                or layout["overlap_footprint_count"]
                or layout["overlap_seed_count"]
                or layout["expert_deliveries"] != 64
            ):
                raise ValueError("The RL collection requires 64 fresh verified layouts")
            phase = "rollout"
            seed_update = seed + step
            torch.manual_seed(seed_update)
            generator = torch.Generator(device="cpu").manual_seed(seed_update)
            model.set_adapter("carrier")
            policy = StepPolicy(
                model, tokenizer, args.map_format, args.route_plan, generator, lambda: _require_time(deadline)
            )
            states = collect_focal_states(cases, policy.draw)
            phase = "optimization"
            metrics = optimize_states(policy, optimizer, states, lr, beta)
            lr = metrics["lr"]
            if metrics["post_full_menu_kl"] is not None:
                beta = resolve_kl_coefficient(beta, metrics["post_full_menu_kl"])
            elif metrics["kl_trials"]:
                beta = min(2.0, 2 * beta)
            metrics.update(
                next_beta=beta,
                groups=len(states),
                candidates=8 * len(states),
                seed=seed_update,
                parent_adapter_sha256=digest(path / "adapter_model.safetensors"),
                elapsed_seconds=time.time() - started,
                layout_sha256=digest(cases_path),
                invalid_focal_samples=8 * len(states) - metrics["valid_move_tokens"],
            )
            phase = "checkpoint"
            folder = _save_update(out, step, cases_path, states, model, optimizer, metrics, identity, deadline)
            path = folder / "checkpoint"
            completed = step
            _durable(args.durability_dir, f"rl-s{args.seed_number}-update-{step}", deadline)
            logger.info(
                "NAV_R_UPDATE %d %d %s %.1f", step, len(states), metrics["post_full_menu_kl"], time.time() - started
            )
    except BudgetExpired:
        pass
    chosen = max(points, key=lambda point: (point["deliveries"], -point["update"]))
    result = {
        **chosen,
        "identity": identity,
        "selection_points": points,
        "completed_updates": completed,
        "final_phase": phase,
        "budget_seconds": args.budget_seconds,
        "elapsed_seconds": time.time() - started,
    }
    _publish(summary, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("anchor", "cases-dir", "selection", "anchor-score", "output", "protocol"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--anchor-sha256", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--map-format", required=True, choices=("F0", "F1", "F2", "F3"))
    parser.add_argument("--seed-number", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--budget-seconds", type=float, default=5400)
    parser.add_argument("--started-epoch", type=float)
    parser.add_argument("--route-plan", action="store_true")
    parser.add_argument("--durability-dir", type=Path)
    logging.basicConfig(level=logging.INFO)
    logger.info("NAV_R_SELECTED %s", json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
