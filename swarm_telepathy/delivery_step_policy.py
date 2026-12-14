"""Sample raw move menus and apply focal-only clipped gradients with a checkpoint-anchored KL limit."""

from collections import defaultdict
from math import isfinite
from statistics import mean

import torch

from .delivery_map_training_data import carrier_observation
from .delivery_policy import FixedMenuScoring, clipped_token_loss, menu_kl, prepare_menus, score_menus
from .delivery_potential import KLStepRejected, bounded_carrier_update
from .delivery_step_rollout import MoveSample
from .delivery_step_routes import sample_route_moves


class StepPolicy:
    def __init__(self, model, tokenizer, fmt, plan, generator, check_time, batch_size=8):
        self.model = model
        self.tokenizer = tokenizer
        self.fmt = fmt
        self.plan = plan
        self.generator = generator
        self.check_time = check_time
        self.settings = FixedMenuScoring(1.0, batch_size)
        self.cache = {}

    def laws(self, menus):
        """Return log probabilities over four unmasked moves at the stored exact token boundaries."""
        self.check_time()
        if not menus:
            return []
        return [v.logps for v in score_menus(self.model, menus, self.settings)]

    @torch.no_grad()
    def draw(self, envs, k):
        self.check_time()
        observations = [carrier_observation(env.observe(), self.fmt, plan=self.plan) for env in envs]
        if self.plan:
            contexts = []
            expanded = [observation for observation in observations for _ in range(k)]
            for offset in range(0, len(expanded), self.settings.forward_batch_size):
                self.check_time()
                batch = expanded[offset : offset + self.settings.forward_batch_size]
                contexts.extend(sample_route_moves(self, batch))
            return [contexts[offset : offset + k] for offset in range(0, len(contexts), k)]
        keys = [tuple(m["content"] for m in o["messages"]) for o in observations]
        missing = {key: obs for key, obs in zip(keys, observations, strict=True) if key not in self.cache}
        menus = prepare_menus(self.tokenizer, list(missing.values()))
        entries = sorted(zip(missing, menus, strict=True), key=lambda pair: len(pair[1].prompt))
        for offset in range(0, len(entries), self.settings.forward_batch_size):
            batch = entries[offset : offset + self.settings.forward_batch_size]
            laws = self.laws([menu for _, menu in batch])
            tensors = torch.stack(laws).cpu()
            self.cache.update({key: (menu, values) for (key, menu), values in zip(batch, tensors, strict=True)})
        return [self.sample_move(*self.cache[key], k) for key in keys]

    def sample_move(self, menu, law, count):
        indices = torch.multinomial(law.exp(), count, replacement=True, generator=self.generator).tolist()
        values = tuple(law.tolist())
        return [MoveSample(menu.actions[i], menu, values) for i in indices]


def optimize_states(policy, optimizer, states, lr, beta):
    samples = defaultdict(list)
    behavior_menus = {}
    advantages, tied = [], 0
    for state in states:
        returns = [b["return_value"] for b in state.branches]
        tied += len({round(x, 8) for x in returns}) == 1
        for move, value in zip(state.samples, returns, strict=True):
            adv = value - mean(returns)
            advantages.append(abs(adv))
            if move.menu:
                if move.menu in behavior_menus and behavior_menus[move.menu] != move.logps:
                    raise ValueError("Identical focal prefix has two different behavior policies")
                behavior_menus[move.menu] = move.logps
                index = move.menu.actions.index(move.action)
                samples[move.menu].append((index, move.logps[index], adv))
    menus = sorted(samples, key=lambda menu: len(menu.prompt))
    if not menus:
        return {
            "optimizer_step_applied": False,
            "post_full_menu_kl": None,
            "lr": lr,
            "mean_absolute_advantage": mean(advantages),
            "identical_returns_fraction": tied / len(states),
            "kl_trials": [],
            "valid_move_tokens": 0,
        }
    model = policy.model
    references = {}
    batch_size = policy.settings.forward_batch_size
    with torch.no_grad():
        model.set_adapter("reference")
        for i in range(0, len(menus), batch_size):
            batch = menus[i : i + batch_size]
            references.update(zip(batch, (v.detach() for v in policy.laws(batch)), strict=True))
    model.set_adapter("carrier")
    behavior_gap = 0.0
    with torch.no_grad():
        for i in range(0, len(menus), batch_size):
            batch = menus[i : i + batch_size]
            current = torch.stack(policy.laws(batch))
            recorded = current.new_tensor([behavior_menus[menu] for menu in batch])
            gap = (current - recorded).abs().max().item()
            if not isfinite(gap) or gap > 0.05:
                raise ValueError(f"Unchanged focal MOVE behavior log-prob gap exceeds 0.05 nats: {gap}")
            behavior_gap = max(behavior_gap, gap)
    n_valid = sum(map(len, samples.values()))

    def step():
        # Each PPO minibatch comprises complete focal groups. Microbatching changes only memory use.
        clipped = []
        for start in range(0, len(menus), 32):
            minibatch = menus[start : start + 32]
            count = sum(len(samples[menu]) for menu in minibatch)
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(minibatch), batch_size):
                batch = minibatch[i : i + batch_size]
                terms = []
                for menu, current in zip(batch, policy.laws(batch), strict=True):
                    items = samples[menu]
                    choice, behavior, ad = zip(*items, strict=True)
                    old = current.new_tensor(behavior)
                    selected = current[list(choice)]
                    ratio = (selected.detach() - old).exp()
                    clipped.append(((ratio < 0.8) | (ratio > 1.2)).sum())
                    terms.append(clipped_token_loss(selected, old, current.new_tensor(ad), 0.2).sum() / count)
                    terms.append(beta * len(items) / count * menu_kl(current, references[menu]))
                torch.stack(terms).sum().backward()
            torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0, error_if_nonfinite=True)
            optimizer.step()
        kl_sum = 0.0
        with torch.no_grad():
            for i in range(0, len(menus), batch_size):
                batch = menus[i : i + batch_size]
                vals = [
                    len(samples[m]) * menu_kl(v, references[m]) for m, v in zip(batch, policy.laws(batch), strict=True)
                ]
                kl_sum += torch.stack(vals).sum().item()
        if not isfinite(kl_sum):
            raise ValueError("Nonfinite anchor KL on collected focal MOVE prefixes")
        return {
            "roles": {"carrier": {"post_full_menu_kl": max(0.0, kl_sum / n_valid)}},
            "ratio_outside_clip_fraction": torch.stack(clipped).sum().item() / n_valid,
        }, {}

    try:
        metrics, _ = bounded_carrier_update(optimizer, step, lr)
    except KLStepRejected as exc:
        return {
            "optimizer_step_applied": False,
            "post_full_menu_kl": None,
            "lr": lr,
            "behavior_logp_gap_max": behavior_gap,
            "kl_trials": exc.trials,
            "mean_absolute_advantage": mean(advantages),
            "identical_returns_fraction": tied / len(states),
            "valid_move_tokens": n_valid,
            "beta": beta,
        }
    return {
        "optimizer_step_applied": True,
        "behavior_logp_gap_max": behavior_gap,
        "ratio_outside_clip_fraction": metrics["ratio_outside_clip_fraction"],
        "post_full_menu_kl": metrics["roles"]["carrier"]["post_full_menu_kl"],
        "kl_trials": metrics["kl_trials"],
        "lr": metrics["kl_trials"][-1]["learning_rate"],
        "mean_absolute_advantage": mean(advantages),
        "identical_returns_fraction": tied / len(states),
        "valid_move_tokens": n_valid,
        "beta": beta,
    }
