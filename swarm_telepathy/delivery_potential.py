"""Carrier specialist reward and bounded KL updates."""

from copy import deepcopy
from math import isfinite

import torch

from .delivery_data import known_blocked_reason


class KLStepRejected(RuntimeError):
    """The last candidate exceeded the anchor KL cap; its weights and optimizer were restored."""

    def __init__(self, limit, trials):
        self.trials = trials
        super().__init__(f"No candidate met the {limit} full-menu KL cap: {trials}")


def score_potential_attempt(observation, action, outcome, distance_before, distance_after):
    """Apply undiscounted graph-distance shaping with zero potential in the absorbing terminal state."""
    before = -distance_before
    after = 0 if outcome["done"] else -distance_after
    reason = known_blocked_reason(observation, action)
    components = {
        "potential_change": after - before,
        "known_blocked": -0.5 if reason is not None else 0.0,
        "terminal": outcome["reward_components"].get("terminal", 0.0),
    }
    return {
        **outcome,
        "potential_before": before,
        "potential_after": after,
        "known_blocked_reason": reason,
        "environment_reward_components": outcome["reward_components"],
        "reward_components": components,
        "reward": sum(components.values()),
    }


def resolve_kl_coefficient(current, observed):
    if observed > 0.008:
        return min(2.0, current * 2)
    if observed < 0.002:
        return max(0.0025, current / 2)
    return current


def bounded_carrier_update(optimizer, objective, initial_lr, *, limit=0.01, retries=12):
    """Retry the same rollout and optimizer state with smaller steps until mean full-menu KL meets the limit."""
    params = [p for group in optimizer.param_groups for p in group["params"]]
    original = [p.detach().clone() for p in params]
    base = deepcopy(optimizer.state_dict())
    trials = []
    accepted = False
    try:
        for attempt in range(retries + 1):
            if attempt:
                _restore(optimizer, params, original, base)
            lr = initial_lr * 0.5**attempt
            for group in optimizer.param_groups:
                group["lr"] = lr
            metrics, diagnostics = objective()
            kl = metrics["roles"]["carrier"]["post_full_menu_kl"]
            if not isfinite(kl):
                raise ValueError("Nonfinite full-menu carrier KL")
            trials.append({"learning_rate": lr, "post_full_menu_kl": kl})
            if kl <= limit:
                metrics["kl_trials"] = trials
                accepted = True
                return metrics, diagnostics
        raise KLStepRejected(limit, trials)
    finally:
        if not accepted:
            _restore(optimizer, params, original, base)


@torch.no_grad()
def _restore(optimizer, params, original, state):
    for param, prior in zip(params, original, strict=True):
        param.copy_(prior)
    optimizer.load_state_dict(deepcopy(state))
    optimizer.zero_grad(set_to_none=True)
