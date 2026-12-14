"""Run online, role-separated masked GRPO against independent delivery episodes."""

import argparse
import hashlib
import json
import logging
import math
import os
import tempfile
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config

from .delivery_data import build_prompt_index, case_footprints, known_blocked_reason, prompt_key, verify_prompt_split
from .delivery_gates import validate_phase_gate
from .delivery_mission_eval import evaluate_missions
from .delivery_policy import FixedMenuScoring, PreparedMenu, clipped_token_loss, menu_kl, prepare_menus, score_menus
from .delivery_potential import score_potential_attempt
from .delivery_procedural import ProceduralCases
from .evaluate import BASE_MODEL, BASE_REVISION

logger = logging.getLogger(__name__)

ROLES = ("scout", "explorer", "carrier")
DEFAULTS = {
    "role": "joint",
    "groups_per_update": 128,
    "samples_per_group": 8,
    "updates": 1,
    "seed": 1559,
    "max_turns": 40,
    "learning_rate": 2e-5,
    "beta": 0.02,
    "clip_epsilon": 0.2,
    "temperature": 1.0,
    "forward_batch_size": 16,
    "behavior_logp_tolerance": 1e-4,
    "optimization_batch_size": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "device": "cuda",
    "dtype": "bfloat16",
    "joint_reward": "terminal",
    "joint_aux_weight": 0.1,
    "initial_adapters": {},
    "checkpoint_every": 1,
    "procedural_cases": False,
    "initial_difficulty": 1,
    "carrier_curriculum": "cycle",
    "carrier_reward": "progress",
    "contrast_target": 0.2,
    "evaluate_every": 1,
    "allow_base_reference_for_smoke": False,
}


@dataclass
class Turn:
    role: str
    observation: dict
    index: int
    behavior: torch.Tensor
    behavior_menu: list[float]
    reference: torch.Tensor | None
    action: str
    event: dict
    token_ids: tuple[int, ...]
    prepared: PreparedMenu
    scoring: FixedMenuScoring
    behavior_paths: tuple[torch.Tensor, ...]


@dataclass
class Episode:
    case_id: str
    group: int
    sample: int
    env: object
    turns: list[Turn] = field(default_factory=list)
    rewards: dict = field(default_factory=lambda: defaultdict(float))
    terminal_reward: float = 0.0
    done: bool = False
    scripted_prefix: list[dict] = field(default_factory=list)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_cases(path, *, split):
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = {case["case_id"] for case in cases}
    if any(case.get("split") != split for case in cases):
        raise ValueError(f"Expected explicit {split!r} cases")
    if not cases or len(ids) != len(cases):
        raise ValueError("Cases must have unique case IDs")
    return cases


def resolve_config(path):
    supplied = json.loads(path.read_text())
    required = {"model_name_or_path", "model_revision", "cases", "output_dir"}
    optional = {
        "reference_adapter",
        "environment_factory",
        "environment_kwargs",
        "train_roles",
        "readiness_receipt",
        "prompt_index",
        "development_cases",
        "procedural_exclusions",
    }
    if not required <= supplied.keys() or supplied.keys() - (required | optional | DEFAULTS.keys()):
        raise ValueError("Missing or unknown delivery online config fields")
    config = {**DEFAULTS, **supplied}
    if config["carrier_reward"] not in ("progress", "delivery_and_blocks"):
        raise ValueError("Unsupported carrier_reward")
    if config["carrier_reward"] == "delivery_and_blocks":
        if config["role"] != "carrier":
            raise ValueError("delivery_and_blocks requires the carrier specialist")
        if config["evaluate_every"] != 1:
            raise ValueError("delivery_and_blocks requires development evaluation after every update")
        if supplied.get("behavior_logp_tolerance", 0.0) != 0.0:
            raise ValueError("delivery_and_blocks requires exact unchanged-weight log-probability parity")
        config["behavior_logp_tolerance"] = 0.0
    if config["role"] not in (*ROLES, "joint"):
        raise ValueError("Invalid training role")
    roles = tuple(config.get("train_roles", ROLES if config["role"] == "joint" else (config["role"],)))
    if (
        not roles
        or len(set(roles)) != len(roles)
        or not set(roles) <= set(ROLES)
        or (config["role"] != "joint" and roles != (config["role"],))
    ):
        raise ValueError("train_roles must identify unique active roles in the selected regime")
    reference = config.get("reference_adapter")
    if not reference and config["role"] != "joint" and not config["allow_base_reference_for_smoke"]:
        raise ValueError("Provide the frozen initial SFT reference_adapter")
    if not set(config["initial_adapters"]) <= set(ROLES):
        raise ValueError("Unknown initialized role adapter")
    if (
        config["role"] == "joint"
        and not config["allow_base_reference_for_smoke"]
        and (set(config["initial_adapters"]) != set(ROLES) or not config.get("readiness_receipt"))
    ):
        raise ValueError("Joint training requires three role warm-start adapters and a readiness_receipt")
    if (
        config["role"] in ("carrier", "joint")
        and not config["allow_base_reference_for_smoke"]
        and not (config.get("readiness_receipt") and config.get("development_cases"))
    ):
        raise ValueError("This phase requires a readiness_receipt and its development_cases")
    if config["joint_reward"] != "terminal" or config["samples_per_group"] < 2:
        raise ValueError("Joint credit uses terminal delivery with at least two samples per group")
    for name in (
        "groups_per_update",
        "updates",
        "max_turns",
        "forward_batch_size",
        "optimization_batch_size",
        "checkpoint_every",
    ):
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in (
        "temperature",
        "learning_rate",
        "beta",
        "clip_epsilon",
        "joint_aux_weight",
        "behavior_logp_tolerance",
    ):
        if not math.isfinite(config[name]):
            raise ValueError(f"{name} must be finite")
    if (
        config["temperature"] <= 0
        or config["learning_rate"] <= 0
        or config["beta"] < 0
        or not 0 < config["clip_epsilon"] < 1
        or not 0 <= config["joint_aux_weight"] <= 0.25
        or not 0 <= config["behavior_logp_tolerance"] <= 1e-3
    ):
        raise ValueError("Invalid GRPO objective parameters")
    if config["carrier_curriculum"] not in ("cycle", "dock_rate"):
        raise ValueError("Unsupported carrier_curriculum")
    if type(config["initial_difficulty"]) is not int or config["initial_difficulty"] not in range(4):
        raise ValueError("initial_difficulty must be an integer from zero through three")
    if not 0 < config["contrast_target"] <= 1:
        raise ValueError("contrast_target must be in (0, 1]")
    if not isinstance(config["evaluate_every"], int) or config["evaluate_every"] < 1:
        raise ValueError("evaluate_every must be a positive integer")
    if (config["procedural_cases"] or config.get("development_cases")) and config.get("environment_factory"):
        raise ValueError("Procedural cases and development evaluation require the canonical DeliveryEnv")
    config["train_roles"] = roles
    return config


def resolve_factory(config):
    spec = config.get("environment_factory", "swarm_telepathy.delivery_env:DeliveryEnv")
    module, name = spec.split(":", 1)
    return getattr(import_module(module), name)


def resolve_training_assets(config):
    reference = config.get("reference_adapter")
    paths = {**({"reference": reference} if reference else {}), **config["initial_adapters"]}
    return {
        role: {name: digest(Path(path) / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
        for role, path in paths.items()
    }


def load_policy(config, resume):
    model_id, revision = config["model_name_or_path"], config["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError("The checkpoint must provide its canonical chat template")
    model_config = resolve_build_config(model_id, revision=revision, trust_remote_code=False)
    attention_backend = apply_family_patches(model_config, "sdpa")
    base = auto_load_model(
        model_id,
        config=model_config,
        revision=revision,
        dtype=getattr(torch, config["dtype"]),
        trust_remote_code=False,
        attn_implementation=attention_backend,
    ).to(config["device"])
    reference = config.get("reference_adapter")
    if reference:
        model = PeftModel.from_pretrained(base, reference, adapter_name="reference", is_trainable=False)
    else:
        model = None
    for role in ROLES:
        source = str(resume / "adapters" / role) if resume else config["initial_adapters"].get(role, reference)
        if source:
            if model is None:
                model = PeftModel.from_pretrained(base, source, adapter_name=role, is_trainable=True)
            else:
                model.load_adapter(source, adapter_name=role, is_trainable=True)
            continue
        lora = LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        if model is None:
            model = get_peft_model(base, lora, adapter_name=role)
        else:
            model.add_adapter(role, lora)
    if config["role"] == "joint":
        for role, source in config["initial_adapters"].items():
            model.load_adapter(source, adapter_name=f"anchor_{role}", is_trainable=False)
    if getattr(base.config, "_commit_hash", None) not in (None, revision):
        raise ValueError("Halo loaded an unexpected base model revision")
    model.eval()
    return model, tokenizer


def role_menus(model, prepared, settings, role, config, *, reference=False):
    anchor = None
    if reference:
        if config["role"] == "joint" and role in config["initial_adapters"]:
            anchor = f"anchor_{role}"
        elif config.get("reference_adapter"):
            anchor = "reference"
    model.set_adapter(anchor or role)
    if reference:
        if anchor:
            for name, parameter in model.named_parameters():
                if f".{anchor}." in name:
                    parameter.requires_grad_(False)
        context = model.disable_adapter() if anchor is None else nullcontext()
        with torch.no_grad(), context:
            return score_menus(model, prepared, settings)
    return score_menus(model, prepared, settings)


def score_carrier_attempt(observation, action, outcome):
    """Return Arm C credit for the observed move and the existing specialist delivery outcome."""
    reason = known_blocked_reason(observation, action)
    blocked = outcome["blocked"]
    components = {
        "collision": -0.2 if blocked else 0.0,
        "known_blocked": -0.5 if blocked and reason is not None else 0.0,
        "terminal": outcome["reward_components"].get("terminal", 0.0),
    }
    return {
        **outcome,
        "known_blocked_reason": reason,
        "environment_reward_components": outcome["reward_components"],
        "reward_components": components,
        "reward": sum(components.values()),
    }


def rollout(model, tokenizer, cases, factory, config, generator, *, prompt_index=None):
    settings = FixedMenuScoring(config["temperature"], config["forward_batch_size"])
    episodes = [
        Episode(
            case["case_id"],
            group,
            sample,
            factory(case["map_row"], case["settings"], **config.get("environment_kwargs", {})),
        )
        for group, case in enumerate(cases)
        for sample in (range(config["samples_per_group"]) if config["role"] == "joint" else (-1,))
    ]
    for _ in range(config["max_turns"]):
        active = defaultdict(list)
        expanded = []
        for episode in episodes:
            if not episode.done and episode.sample == -1 and episode.env.observe()["role"] == config["role"]:
                focal = episode.env.observe()
                for sample in range(config["samples_per_group"]):
                    branch = Episode(
                        episode.case_id,
                        episode.group,
                        sample,
                        deepcopy(episode.env),
                        [deepcopy(turn) for turn in episode.turns],
                        episode.rewards.copy(),
                        episode.terminal_reward,
                    )
                    branch.scripted_prefix = deepcopy(episode.scripted_prefix)
                    if branch.env.observe() != focal:
                        raise ValueError("A fork changed the focal policy observation")
                    expanded.append(branch)
            else:
                expanded.append(episode)
        episodes = expanded
        for episode in episodes:
            if not episode.done:
                observation = episode.env.observe()
                if observation["role"] not in ROLES:
                    raise ValueError("Simulator returned an unknown role")
                if prompt_index is not None:
                    verify_prompt_split(observation, "train", prompt_index)
                active[observation["role"]].append((episode, observation))
        if not active:
            break
        for role, batch in active.items():
            if config["role"] == "carrier" and role in ("scout", "explorer"):
                for episode, observation in batch:
                    action = episode.env.reference_action()
                    outcome = episode.env.step(action)
                    episode.scripted_prefix.append(
                        {
                            "role": role,
                            "observation": observation,
                            "action": action,
                            "controller": "same_information_reference",
                            "feedback": outcome,
                        }
                    )
                    episode.terminal_reward = float(outcome["terminal_reward"])
                    episode.done = bool(outcome["done"])
                continue
            train = role in config["train_roles"]
            prepared = prepare_menus(tokenizer, [observation for _, observation in batch])
            with torch.no_grad():
                current = role_menus(model, prepared, settings, role, config)
                reference = (
                    role_menus(model, prepared, settings, role, config, reference=True)
                    if train
                    else [None] * len(batch)
                )
            for (episode, observation), entry, menu, reference_menu in zip(
                batch, prepared, current, reference, strict=True
            ):
                probabilities = menu.logps.exp().detach().cpu()
                if not torch.isfinite(probabilities).all():
                    raise ValueError("Nonfinite legal action probabilities")
                action_index = int(torch.multinomial(probabilities, 1, generator=generator))
                action = menu.actions[action_index]
                potential = config.get("carrier_reward") == "potential_delivery" and role == "carrier"
                if potential:
                    distance_before = episode.env.dispatched_distance
                outcome = episode.env.step(action)
                if potential:
                    outcome = score_potential_attempt(
                        observation, action, outcome, distance_before, episode.env.dispatched_distance
                    )
                if config.get("carrier_reward") == "delivery_and_blocks" and role == "carrier":
                    outcome = score_carrier_attempt(observation, action, outcome)
                episode.rewards[role] += float(outcome.get("reward", 0.0))
                episode.terminal_reward = float(outcome.get("terminal_reward", 0.0))
                episode.done = bool(outcome["done"])
                episode.turns.append(
                    Turn(
                        role,
                        observation,
                        action_index,
                        menu.token_logps[action_index].detach().cpu(),
                        menu.logps.detach().cpu().tolist(),
                        reference_menu.logps.detach().cpu() if reference_menu else None,
                        action,
                        outcome,
                        menu.tokens[action_index],
                        entry,
                        settings,
                        tuple(path.detach().cpu() for path in menu.token_logps),
                    )
                )
    return episodes


def reward_value(episode, config):
    if config["role"] != "joint":
        return episode.rewards[config["role"]]
    return episode.terminal_reward


def advantages(episodes, config):
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode.group].append(episode)
    result = []
    nonuniform = 0
    for group in groups.values():
        values = torch.tensor([reward_value(episode, config) for episode in group], dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise ValueError("Simulator returned nonfinite rewards")
        scale = values.std(unbiased=False)
        nonuniform += bool(scale > 0)
        normalized = (values - values.mean()) / (scale + 1e-4)
        result.extend((episode, float(value)) for episode, value in zip(group, normalized, strict=True))
    return result, nonuniform


def turn_credit(weighted, config):
    """Normalize remaining same-role feedback among siblings at each reached role turn."""
    by_role = defaultdict(list)
    returns = defaultdict(list)
    joint = config["role"] == "joint"
    for episode, _ in weighted:
        totals = defaultdict(float)
        role_turn_count = defaultdict(int)
        for turn in episode.turns:
            role_turn_count[turn.role] += 1
        for turn in reversed(episode.turns):
            role = turn.role
            if role not in config["train_roles"]:
                continue
            role_turn_count[role] -= 1
            local = float(turn.event.get("reward", 0.0))
            if joint:
                local -= float(turn.event.get("reward_components", {}).get("terminal", 0.0))
            totals[role] += local
            returns[episode.group, role, role_turn_count[role]].append((id(turn), totals[role]))
    local_advantages = {}
    local_returns = {}
    for group in returns.values():
        values = torch.tensor([value for _, value in group], dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise ValueError("Simulator returned nonfinite role-local rewards")
        normalized = (values - values.mean()) / (values.std(unbiased=False) + 1e-4)
        for (turn_id, value), advantage in zip(group, normalized, strict=True):
            local_advantages[turn_id] = float(advantage)
            local_returns[turn_id] = value
    credit = {}
    for episode, terminal_group_advantage in weighted:
        for turn in episode.turns:
            turn_id = id(turn)
            if turn_id not in local_advantages:
                continue
            local = local_advantages[turn_id]
            team = terminal_group_advantage if joint else 0.0
            combined = team + config["joint_aux_weight"] * local if joint else local
            by_role[turn.role].append((turn, combined))
            credit[turn_id] = {
                "advantage": combined,
                "team_terminal_advantage": team,
                "role_return_to_go": local_returns[turn_id],
                "role_local_advantage": local,
            }
    return by_role, credit


def terminal_contrast(episodes):
    grouped = defaultdict(set)
    for episode in episodes:
        grouped[episode.group].add(bool(episode.env.success))
    mixed = sum(len(outcomes) == 2 for outcomes in grouped.values())
    return {
        "groups": len(grouped),
        "mixed_groups": mixed,
        "contrast_rate": mixed / len(grouped),
        "all_failed_groups": sum(outcomes == {False} for outcomes in grouped.values()),
        "all_delivered_groups": sum(outcomes == {True} for outcomes in grouped.values()),
        "success_rate": sum(bool(episode.env.success) for episode in episodes) / len(episodes),
    }


def resolve_next_difficulty(level, contrast, target, *, role, carrier_curriculum="cycle"):
    """Adjust a low-contrast batch toward the mixed-delivery regime."""
    if role == "carrier" and carrier_curriculum == "dock_rate":
        # At level zero all gates are open. Continue testing closed gates even at low delivery rates.
        if level == 0 or contrast["success_rate"] >= 0.5:
            return min(3, level + 1)
        if contrast["success_rate"] < 0.25:
            return level - 1
        return level
    if role != "joint":
        return (level + 1) % 4
    if contrast["contrast_rate"] >= target:
        return level
    direction = 1 if contrast["success_rate"] >= 0.5 else -1
    return min(3, max(0, level + direction))


def optimize(model, tokenizer, optimizer, episodes, config, *, parity_only=False):
    weighted, nonuniform = advantages(episodes, config)
    by_role, details = turn_credit(weighted, config)
    tokens = sum(len(turn.token_ids) for items in by_role.values() for turn, _ in items)
    count = sum(len(items) for items in by_role.values())
    if not tokens:
        raise RuntimeError("The simulator never reached an active training role")
    optimizer.zero_grad(set_to_none=True)
    settings = FixedMenuScoring(config["temperature"], config["forward_batch_size"])
    stats = defaultdict(
        lambda: {
            "tokens": 0,
            "pre_kl": 0.0,
            "post_kl": 0.0,
            "shift_sum": 0.0,
            "matched_shift_sum": 0.0,
            "decisions": 0,
            "max_behavior_recompute_error": 0.0,
        }
    )
    for role, items in by_role.items():
        stats[role]["decisions"] = len(items)
        for start in range(0, len(items), config["optimization_batch_size"]):
            batch = items[start : start + config["optimization_batch_size"]]
            current = role_menus(model, [turn.prepared for turn, _ in batch], settings, role, config)
            loss = None
            for menu, (turn, advantage) in zip(current, batch, strict=True):
                if (
                    turn.scoring != settings
                    or menu.tokens != turn.prepared.tokens
                    or menu.actions != turn.prepared.actions
                ):
                    raise ValueError("The rollout's legal token menu or scoring settings changed")
                deltas = [
                    (actual.detach().cpu() - expected).abs().max()
                    for actual, expected in zip(menu.token_logps, turn.behavior_paths, strict=True)
                ]
                error = float(torch.stack(deltas).max())
                stats[role]["max_behavior_recompute_error"] = max(stats[role]["max_behavior_recompute_error"], error)
                if not math.isfinite(error) or error > config["behavior_logp_tolerance"]:
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        f"Unchanged {role} policy legal logp drift {error:.8g} exceeds "
                        f"behavior_logp_tolerance={config['behavior_logp_tolerance']:.8g}; optimizer not stepped"
                    )
                policy_loss = clipped_token_loss(
                    menu.token_logps[turn.index], turn.behavior, advantage, config["clip_epsilon"]
                )
                details[id(turn)]["pre_recomputed_token_logps"] = menu.token_logps[turn.index].detach().cpu().tolist()
                kl = menu_kl(menu.logps, turn.reference)
                contribution = policy_loss.sum() / tokens + config["beta"] * kl / count
                loss = contribution if loss is None else loss + contribution
                stats[role]["pre_kl"] += float(kl.detach())
            loss.backward()
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    step_applied = not parity_only and bool(norm > 0)
    if step_applied:
        optimizer.step()
    with torch.no_grad():
        for role, items in by_role.items():
            for start in range(0, len(items), config["optimization_batch_size"]):
                batch = items[start : start + config["optimization_batch_size"]]
                current = role_menus(model, [turn.prepared for turn, _ in batch], settings, role, config)
                for menu, (turn, _) in zip(current, batch, strict=True):
                    after = menu.token_logps[turn.index].cpu()
                    shifts = after - turn.behavior
                    matched_shifts = after - torch.tensor(details[id(turn)]["pre_recomputed_token_logps"])
                    after_kl = float(menu_kl(menu.logps, turn.reference))
                    stats[role]["tokens"] += len(shifts)
                    stats[role]["shift_sum"] += float(shifts.abs().sum())
                    stats[role]["matched_shift_sum"] += float(matched_shifts.abs().sum())
                    stats[role]["post_kl"] += after_kl
                    details[id(turn)].update(
                        {
                            "post_token_logps": after.tolist(),
                            "token_logp_shifts": shifts.tolist(),
                            "matched_batch_token_logp_shifts": matched_shifts.tolist(),
                            "post_full_menu_kl": after_kl,
                            "pre_full_menu_kl": float(menu_kl(torch.tensor(turn.behavior_menu), turn.reference)),
                            "pre_menu_logps": turn.behavior_menu,
                            "post_menu_logps": menu.logps.cpu().tolist(),
                            "reference_menu_logps": turn.reference.tolist(),
                        }
                    )
    roles = {
        role: {
            "decisions": values["decisions"],
            "tokens": values["tokens"],
            "max_behavior_recompute_error": values["max_behavior_recompute_error"],
            "pre_full_menu_kl": values["pre_kl"] / values["decisions"],
            "post_full_menu_kl": values["post_kl"] / values["decisions"],
            "mean_absolute_token_logp_shift": values["shift_sum"] / values["tokens"],
            "mean_absolute_matched_batch_shift": values["matched_shift_sum"] / values["tokens"],
        }
        for role, values in stats.items()
    }
    coverage = defaultdict(
        lambda: defaultdict(
            lambda: {"decisions": 0, "positive_local_reward": 0, "terminal_success": 0, "physical_retries": 0}
        )
    )
    prompt_coverage = defaultdict(set)
    for episode in episodes:
        for turn in episode.turns:
            prompt_coverage[turn.role].add(prompt_key(turn.observation["messages"]))
            counters = coverage[turn.role][turn.action]
            counters["decisions"] += 1
            counters["positive_local_reward"] += turn.event.get("reward", 0) > 0
            counters["terminal_success"] += bool(episode.env.success)
            counters["physical_retries"] += bool(turn.event.get("reward_components", {}).get("collision", 0))
    policy_signal_groups = {
        episode.group
        for episode in episodes
        if any(details.get(id(turn), {}).get("advantage", 0.0) != 0.0 for turn in episode.turns)
    }
    return {
        "nonuniform_groups": nonuniform,
        "terminal_contrast": terminal_contrast(episodes),
        "signal_free_groups": len({episode.group for episode in episodes}) - len(policy_signal_groups),
        "action_coverage": coverage,
        "unique_observed_prompts": {role: len(hashes) for role, hashes in prompt_coverage.items()},
        "gradient_norm": float(norm),
        "optimizer_step_applied": step_applied,
        "roles": roles,
    }, details


def build_rollout_record(episodes, config, step, metrics, diagnostics, curriculum):
    turn_log = []
    for episode in episodes:
        turn_log.append(
            {
                "case_id": episode.case_id,
                "group": episode.group,
                "sample": episode.sample,
                "environment_done": episode.done,
                "scripted_prefix": episode.scripted_prefix,
                "success": bool(episode.env.success),
                "budget_exhausted": not episode.done,
                "reward": reward_value(episode, config),
                "turns": [
                    {
                        "role": turn.role,
                        "observation": turn.observation,
                        "action": turn.action,
                        "token_ids": turn.token_ids,
                        "behavior_token_logps": turn.behavior.tolist(),
                        "behavior_menu_logps": turn.behavior_menu,
                        "prepared_menu": asdict(turn.prepared),
                        "scoring": asdict(turn.scoring),
                        "behavior_path_logps": [path.tolist() for path in turn.behavior_paths],
                        "feedback": turn.event,
                        **diagnostics.get(id(turn), {}),
                    }
                    for turn in episode.turns
                ],
            }
        )
    return {"step": step, "metrics": metrics, "episodes": turn_log, "curriculum": curriculum}


def optimizer_for(model, config):
    names = {role: f".{role}." for role in config["train_roles"]}
    params = []
    for role, marker in names.items():
        model.set_adapter(role)
        params.extend(
            parameter for name, parameter in model.named_parameters() if marker in name and parameter.requires_grad
        )
    if not params or len({id(parameter) for parameter in params}) != len(params):
        raise ValueError("Missing or duplicated trainable role parameters")
    return torch.optim.AdamW(params, lr=config["learning_rate"])


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_rename(source, target, *, replace):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        # Windows flushes the rename through MoveFileExW. POSIX uses a directory fsync.
        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
        move.restype = wintypes.BOOL
        write_through = 0x8
        replace_existing = 0x1 if replace else 0
        if not move(str(source), str(target), write_through | replace_existing):
            raise ctypes.WinError(ctypes.get_last_error())
        return
    if replace:
        source.replace(target)
    else:
        source.rename(target)
    _sync_directory(target.parent)


def _seal_directory(stage, target):
    for path in stage.rglob("*"):
        if path.is_file():
            with path.open("r+b" if os.name == "nt" else "rb") as stream:
                os.fsync(stream.fileno())
    if os.name != "nt":
        for directory in sorted(
            (path for path in stage.rglob("*") if path.is_dir()), key=lambda path: len(path.parts), reverse=True
        ):
            _sync_directory(directory)
        _sync_directory(stage)
    _publish_rename(stage, target, replace=False)


def _publish_file(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=path.parent) as temp:
        stage = Path(temp) / path.name
        with stage.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_rename(stage, path, replace=True)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def save_checkpoint(
    output,
    model,
    config,
    signature,
    optimizer,
    generator,
    step,
    *,
    progress,
    update,
    cases_data,
    evaluate,
):
    target = output / f"checkpoint-{step:06d}"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=output) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        model.save_pretrained(stage / "adapters", selected_adapters=list(ROLES))
        adapters = {}
        for role in ROLES:
            path = stage / "adapters" / role
            adapters[role] = {
                "path": f"adapters/{role}",
                "sha256": digest(path / "adapter_model.safetensors"),
                "config_sha256": digest(path / "adapter_config.json"),
            }
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "generator": generator.get_state(),
                "progress": progress,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
            },
            stage / "trainer-state.pt",
        )
        update_file = stage / f"update-{step:06d}.json"
        update_file.write_bytes(_json_bytes(update))
        artifacts = {update_file.name: digest(update_file)}
        if cases_data is not None:
            case_file = stage / f"procedural-{step:06d}.json"
            case_file.write_bytes(cases_data)
            artifacts[case_file.name] = digest(case_file)
        write_json(
            stage / "manifest.json",
            {
                "model_name_or_path": config["model_name_or_path"],
                "model_revision": config["model_revision"],
                "reference_adapter": config.get("reference_adapter"),
                "kl_anchor_assets": {
                    role: signature["initial_assets"].get(
                        role if config["role"] == "joint" and role in config["initial_adapters"] else "reference"
                    )
                    for role in config["train_roles"]
                },
                "train_roles": config["train_roles"],
                "config_signature": signature,
                "step": step,
                "adapters": adapters,
                "trainer_state_sha256": digest(stage / "trainer-state.pt"),
                "update_artifacts": artifacts,
                "evaluation_required": evaluate,
            },
        )
        _seal_directory(stage, target)
    return target


def check_resume(path, signature):
    manifest = json.loads((path / "manifest.json").read_text())
    recorded = manifest["config_signature"].copy()
    if "carrier_reward" in signature:
        recorded.setdefault("carrier_reward", "progress")
    if "carrier_curriculum" in signature:
        recorded.setdefault("carrier_curriculum", "cycle")
    if recorded != signature or set(manifest["adapters"]) != set(ROLES):
        raise ValueError("Resume config, case source, or initial checkpoint does not match")
    for role, entry in manifest["adapters"].items():
        adapter = path / "adapters" / role
        if (
            digest(adapter / "adapter_model.safetensors") != entry["sha256"]
            or digest(adapter / "adapter_config.json") != entry["config_sha256"]
        ):
            raise ValueError(f"Checkpoint integrity check failed for {role}")
    if digest(path / "trainer-state.pt") != manifest["trainer_state_sha256"]:
        raise ValueError("Checkpoint optimizer state failed integrity check")
    artifacts = manifest.get("update_artifacts")
    step = manifest["step"]
    if artifacts is None:
        raw = path.parent / f"update-{step:06d}.json"
        update = json.loads(raw.read_text())
        if update["step"] != step or not isinstance(update["episodes"], list) or not update["episodes"]:
            raise ValueError("Historical checkpoint has invalid raw trajectories")
        curriculum = update.get("curriculum")
        if curriculum is not None:
            filename = f"procedural-{step:06d}.json"
            if curriculum["cases_file"] != filename or digest(path.parent / filename) != curriculum["cases_sha256"]:
                raise ValueError("Historical checkpoint procedural sidecar failed integrity check")
        return step
    if f"update-{step:06d}.json" not in artifacts:
        raise ValueError("Checkpoint is missing raw trajectories")
    expected = {f"update-{step:06d}.json", f"procedural-{step:06d}.json"}
    if not artifacts.keys() <= expected or any(digest(path / file) != value for file, value in artifacts.items()):
        raise ValueError("Checkpoint raw update artifact failed integrity check")
    return step


def _publish_update_files(output, checkpoint):
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    for filename in manifest["update_artifacts"]:
        _publish_file(output / filename, (checkpoint / filename).read_bytes())


def _evaluation_receipt(checkpoint):
    published = checkpoint / "evaluation"
    if not published.exists():
        return None
    manifest = json.loads((published / "manifest.json").read_text())
    path = published / "result.json"
    if manifest["checkpoint_sha256"] != digest(checkpoint / "manifest.json") or manifest["result_sha256"] != digest(
        path
    ):
        raise ValueError("Development evidence failed integrity check")
    return json.loads(path.read_text())


def _evaluate_checkpoint(output, checkpoint, progress, evaluate, commit):
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    if not manifest["evaluation_required"]:
        return
    outcome = _evaluation_receipt(checkpoint)
    step = manifest["step"]
    if outcome is None:
        if evaluate is None:
            raise ValueError("Checkpoint requires the original development evaluator")
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
        with torch.random.fork_rng(devices=devices):
            evaluation = evaluate()
        summary = evaluation["summary"]
        tie_break = (
            summary["known_blocked_rate"]
            if manifest["config_signature"].get("carrier_reward") == "delivery_and_blocks"
            else summary["mean_capped_ticks"]
        )
        score = [summary["deliveries"], -tie_break]
        best = progress["best_development"]
        if best is None or score > best["score"]:
            best = {"score": score, "step": step, "summary": summary}
        outcome = {"evaluation": evaluation, "best_development": best}
        with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=checkpoint) as temp:
            stage = Path(temp) / "stage"
            stage.mkdir()
            write_json(stage / "result.json", outcome)
            write_json(
                stage / "manifest.json",
                {
                    "checkpoint_sha256": digest(checkpoint / "manifest.json"),
                    "result_sha256": digest(stage / "result.json"),
                },
            )
            _seal_directory(stage, checkpoint / "evaluation")
    progress["best_development"] = outcome["best_development"]
    _publish_file(output / f"development-{step:06d}.json", _json_bytes(outcome["evaluation"]))
    best = progress["best_development"]
    if best["step"] == step:
        _publish_file(
            output / "best-development.json",
            _json_bytes(
                {
                    **best,
                    "checkpoint": checkpoint.name,
                    "manifest_sha256": digest(checkpoint / "manifest.json"),
                }
            ),
        )
    if commit is not None:
        commit()


def run(config, resume=None, *, commit=None, allow_legacy_rng_reset=False):
    """Persist each complete update before evaluation, optionally committing a mounted volume."""
    if (
        config["role"] in ("carrier", "joint")
        and config["model_name_or_path"] == BASE_MODEL
        and (
            config["model_revision"] != BASE_REVISION
            or not (config.get("readiness_receipt") and config.get("development_cases"))
        )
    ):
        raise ValueError("The pinned delivery checkpoint requires a matching phase gate and development roster")
    cases_path = Path(config["cases"])
    cases = load_cases(cases_path, split="train")
    if not config["procedural_cases"] and config["groups_per_update"] > len(cases):
        raise ValueError("Provide at least groups_per_update distinct training cases")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if resume == "latest" or resume == Path("latest"):
        committed = [
            path
            for path in output.glob("checkpoint-*")
            if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
        ]
        resume = max(committed, key=lambda path: int(path.name.removeprefix("checkpoint-")), default=None)
    if resume is not None:
        resume = Path(resume)
    public = [path for path in output.iterdir() if not path.name.startswith((".checkpoint-", ".publish-"))]
    if not resume and public:
        raise FileExistsError(f"Start a clean run in an empty output directory: {output}")
    signature = {
        **{key: value for key, value in config.items() if key not in {"updates", "output_dir"}},
        "train_roles": list(config["train_roles"]),
        "case_sha256": digest(cases_path),
        "initial_assets": resolve_training_assets(config),
    }
    prompt_index = build_prompt_index(cases) if not config.get("environment_factory") else None
    if config.get("prompt_index"):
        registry_path = Path(config["prompt_index"])
        registry = json.loads(registry_path.read_text())
        if prompt_index is None or any(
            registry[namespace].get(key) != split
            for namespace, entries in prompt_index.items()
            for key, split in entries.items()
        ):
            raise ValueError("Current training cases do not match their registered prompt split")
        prompt_index = registry
        signature["prompt_index_sha256"] = digest(registry_path)
    if config.get("readiness_receipt"):
        receipt = Path(config["readiness_receipt"])
        evidence = json.loads(receipt.read_text())
        panel = Path(config["development_cases"]).with_name("dev_decisions.jsonl")
        validate_phase_gate(
            evidence,
            phase=config["role"],
            weights=signature["initial_assets"],
            development_sha256=digest(Path(config["development_cases"])),
            panel_sha256=digest(panel),
        )
        signature["readiness_receipt_sha256"] = digest(receipt)
    development = None
    if config.get("development_cases"):
        path = Path(config["development_cases"])
        development = load_cases(path, split="development")
        signature["development_sha256"] = digest(path)
        if config.get("carrier_reward") == "delivery_and_blocks" and len(development) != 32:
            raise ValueError("The dense carrier experiment requires the fixed 32 development missions")
        development_index = build_prompt_index([*cases, *development])
    procedural = None
    if config["procedural_cases"]:
        if not config.get("procedural_exclusions"):
            raise ValueError("Provide the complete hash-only procedural_exclusions inventory")
        path = Path(config["procedural_exclusions"])
        inventory = json.loads(path.read_text())
        signature["procedural_exclusions_sha256"] = digest(path)
        fixed_visible = [*cases, *(development or [])]
        known = {
            "seeds": {case["seed"] for case in fixed_visible},
            "footprints": {key for case in fixed_visible for key in case_footprints(case)},
            "radio": set(build_prompt_index(fixed_visible)["radio"]),
        }
        if any(not set(known[key]) <= set(inventory[key]) for key in ("seeds", "footprints", "radio")):
            raise ValueError("Procedural inventory omits a registered train or development exclusion")
        procedural = ProceduralCases(inventory, seed=config["seed"])
    first = check_resume(resume, signature) if resume else 0
    if resume:
        for path in output.iterdir():
            match path.name.split("-"):
                case ["update", step_file] if step_file.endswith(".json") and step_file[:-5].isdigit():
                    if int(step_file[:-5]) > first:
                        raise FileExistsError(f"Existing update extends past the requested resume step: {path}")
                case ["checkpoint", checkpoint_step] if checkpoint_step.isdigit():
                    if int(checkpoint_step) > first:
                        raise FileExistsError(f"Existing checkpoint extends past the requested resume step: {path}")
    if config["updates"] < first:
        raise ValueError("Total updates cannot precede the completed checkpoint step")
    torch.manual_seed(config["seed"])
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    model, tokenizer = load_policy(config, resume)
    optimizer = optimizer_for(model, config)
    progress = {"difficulty": config["initial_difficulty"], "procedural": None, "best_development": None}
    if resume:
        state = torch.load(resume / "trainer-state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        historical = "update_artifacts" not in json.loads((resume / "manifest.json").read_text())
        if "cpu_rng" in state and "cuda_rng" in state:
            torch.set_rng_state(state["cpu_rng"])
            if state["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
        elif historical and allow_legacy_rng_reset:
            logger.warning("Historical resume resets the process RNG and cannot make an exact-restart claim")
        else:
            raise ValueError(
                "Exact resume requires saved process RNG. For a historical checkpoint with its raw sidecars, "
                "pass --allow-legacy-rng-reset for an inexact continuation, or start a clean run with "
                "the saved role adapter paths configured as initial_adapters for an adapter-only warm start"
            )
        progress.update(state["progress"])
        if historical:
            best = progress["best_development"]
            if best is not None and best["step"] == first:
                summary = json.loads((resume.parent / f"development-{first:06d}.json").read_text())["summary"]
                if summary != best["summary"]:
                    raise ValueError("Historical checkpoint best development sidecar disagrees with training state")
        if procedural is not None:
            procedural.load_state_dict(progress["procedural"])
    factory = resolve_factory(config)

    def evaluate_development():
        return evaluate_missions(
            model,
            tokenizer,
            development,
            activate_role=model.set_adapter,
            max_turns=config["max_turns"],
            forward_batch_size=config["forward_batch_size"],
            prompt_index=development_index,
            scripted_radio=config["role"] == "carrier",
            prompt_version=config.get("environment_kwargs", {}).get("prompt_version", "v1"),
        )

    if resume and not historical:
        _publish_update_files(output, resume)
        if commit is not None:
            commit()
        _evaluate_checkpoint(
            output, resume, progress, evaluate_development if development is not None else None, commit
        )
    for step in range(first + 1, config["updates"] + 1):
        best = progress["best_development"]
        if config.get("carrier_reward") == "delivery_and_blocks" and best and best["summary"]["deliveries"] >= 26:
            break
        curriculum = None
        cases_data = None
        if procedural is None:
            ids = torch.randperm(len(cases), generator=generator)[: config["groups_per_update"]].tolist()
            batch = [cases[index] for index in ids]
            batch_index = prompt_index
        else:
            difficulty = progress["difficulty"]
            generated = procedural.generate(update=step, count=config["groups_per_update"], difficulty=difficulty)
            batch = generated["cases"]
            if len(batch) != config["groups_per_update"] or any(case.get("split") != "train" for case in batch):
                raise ValueError("Procedural rollout must supply exactly the requested number of train cases")
            batch_index = build_prompt_index(batch)
            cases_data = _json_bytes(batch)
            curriculum = {
                "difficulty": difficulty,
                "evidence": generated["audit"],
                "cases_file": f"procedural-{step:06d}.json",
                "cases_sha256": hashlib.sha256(cases_data).hexdigest(),
            }
        episodes = rollout(model, tokenizer, batch, factory, config, generator, prompt_index=batch_index)
        metrics, diagnostics = optimize(model, tokenizer, optimizer, episodes, config)
        if curriculum is not None:
            contrast = metrics["terminal_contrast"]
            progress["difficulty"] = resolve_next_difficulty(
                difficulty,
                contrast,
                config["contrast_target"],
                role=config["role"],
                carrier_curriculum=config["carrier_curriculum"],
            )
            curriculum["next_difficulty"] = progress["difficulty"]
            progress["procedural"] = procedural.state_dict()
        update = build_rollout_record(episodes, config, step, metrics, diagnostics, curriculum)
        evaluate = development is not None and (step % config["evaluate_every"] == 0 or step == config["updates"])
        checkpoint = save_checkpoint(
            output,
            model,
            config,
            signature,
            optimizer,
            generator,
            step,
            progress=progress,
            update=update,
            cases_data=cases_data,
            evaluate=evaluate,
        )
        _publish_update_files(output, checkpoint)
        if commit is not None:
            commit()
        _evaluate_checkpoint(output, checkpoint, progress, evaluate_development if evaluate else None, commit)
        logger.info("%s", json.dumps({"step": step, **metrics}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Checkpoint directory or latest in the configured output")
    parser.add_argument("--allow-legacy-rng-reset", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(resolve_config(args.config), args.resume, allow_legacy_rng_reset=args.allow_legacy_rng_reset)


if __name__ == "__main__":
    main()
