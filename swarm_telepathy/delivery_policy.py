"""Exact bounded action distributions for the delivery policy."""

import inspect
import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from .delivery_map import resolve_move_menu


@dataclass(frozen=True)
class MenuDistribution:
    actions: tuple[str, ...]
    tokens: tuple[tuple[int, ...], ...]
    token_logps: tuple[torch.Tensor, ...]

    @property
    def logps(self):
        return torch.stack([value.sum() for value in self.token_logps])


@dataclass(frozen=True)
class PreparedMenu:
    actions: tuple[str, ...]
    prompt: tuple[int, ...]
    tokens: tuple[tuple[int, ...], ...]
    pad: int


@dataclass(frozen=True)
class FixedMenuScoring:
    temperature: float
    forward_batch_size: int
    width_multiple: int = 32


def prepare_menus(tokenizer, observations):
    """Render the canonical assistant boundary and lossless EOS-terminated action token paths."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The tokenizer must expose EOS")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    menus = []
    for observation in observations:
        actions = tuple(observation["allowed_actions"])
        if (
            not actions
            or len(set(actions)) != len(actions)
            or any(not isinstance(action, str) or not action for action in actions)
        ):
            raise ValueError("Expected distinct nonempty legal actions")
        prompt = tuple(
            tokenizer.apply_chat_template(
                observation["messages"], tokenize=True, add_generation_prompt=True, return_dict=False
            )
        )
        if not prompt:
            raise ValueError("The delivery observation rendered an empty prompt")
        paths = []
        for action in actions:
            tokens = tuple(tokenizer.encode(action, add_special_tokens=False))
            if (
                not tokens
                or eos in tokens
                or tokenizer.decode(list(tokens), clean_up_tokenization_spaces=False) != action
            ):
                raise ValueError(f"Legal action has no lossless tokenizer path: {action!r}")
            paths.append((*tokens, eos))
        if len(set(paths)) != len(paths):
            raise ValueError("Token paths collide between distinct legal actions")
        menus.append(PreparedMenu(actions, prompt, tuple(paths), pad))
    return menus


def decision_label_row(menu, action, max_length):
    """Supervise a token only when multiple legal continuations compete at its prefix."""
    prompt = menu.prompt
    if not prompt:
        raise ValueError("Cannot supervise an action without a nonempty causal prompt")
    target = menu.tokens[menu.actions.index(action)]
    choices = menu.tokens
    decisions = [
        index
        for index in range(len(target))
        if len({peer[index] for peer in choices if len(peer) > index and peer[:index] == target[:index]}) > 1
    ]
    if not decisions:
        raise ValueError(f"Action {action!r} has no discriminative token")
    ids = [*prompt, *target]
    if len(ids) > max_length:
        raise ValueError(f"Exact action row has {len(ids)} tokens and exceeds the fixed length {max_length}")
    positions = [len(prompt) + index for index in decisions]
    labels = [-100] * len(ids)
    for position in positions:
        labels[position] = ids[position]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}, positions


def score_menus(model, prepared, settings):
    """Score each legal trie with the exact same padded shapes under sampling and autograd."""
    if (
        not math.isfinite(settings.temperature)
        or settings.temperature <= 0
        or settings.forward_batch_size < 1
        or settings.width_multiple < 1
    ):
        raise ValueError("Temperature, forward batch size and width multiple must be positive")
    device = next(model.parameters()).device
    scored, positions = [], []
    buckets = defaultdict(list)
    for menu in prepared:
        prefixes = defaultdict(set)
        for path in menu.tokens:
            for index, token in enumerate(path):
                prefixes[path[:index]].add(token)
        slots = {}
        for prefix, choices in prefixes.items():
            index = len(scored)
            slots[prefix] = index
            if len(choices) == 1:
                scored.append({next(iter(choices)): torch.zeros((), device=device)})
            else:
                ids = menu.prompt + prefix
                # One left pad guarantees the same masked attention path even when every prompt shares a length.
                width = (len(ids) // settings.width_multiple + 1) * settings.width_multiple
                buckets[width].append((index, ids, tuple(sorted(choices)), menu.pad))
                scored.append(None)
        positions.append(slots)
    forward = model.get_base_model().forward if hasattr(model, "get_base_model") else model.forward
    supports_last = "logits_to_keep" in inspect.signature(forward).parameters
    batch_size = settings.forward_batch_size
    for width, requests in buckets.items():
        for start in range(0, len(requests), batch_size):
            batch = requests[start : start + batch_size]
            padded = batch + [batch[-1]] * (batch_size - len(batch))
            inputs = torch.tensor([[pad] * (width - len(ids)) + list(ids) for _, ids, _, pad in padded], device=device)
            mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for _, ids, _, _ in padded], device=device)
            kwargs = {
                "input_ids": inputs,
                "attention_mask": mask,
                "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
                "use_cache": False,
            }
            if supports_last:
                kwargs["logits_to_keep"] = 1
            logits = model(**kwargs).logits[: len(batch), -1, :].float()
            for row, (index, _, choices, _) in zip(logits, batch, strict=True):
                legal = (row[list(choices)] / settings.temperature).log_softmax(dim=0)
                scored[index] = dict(zip(choices, legal, strict=True))
    return [
        MenuDistribution(
            menu.actions,
            menu.tokens,
            tuple(
                torch.stack([scored[slots[path[:index]]][token] for index, token in enumerate(path)])
                for path in menu.tokens
            ),
        )
        for menu, slots in zip(prepared, positions, strict=True)
    ]


def action_menus(model, tokenizer, observations, *, temperature=1.0, forward_batch_size=16):
    """Render observations and score their exact legal action distributions."""
    return score_menus(
        model, prepare_menus(tokenizer, observations), FixedMenuScoring(temperature, forward_batch_size)
    )


def menu_kl(current, reference):
    """Compute KL over complete legal commands, including the EOS transition."""
    if current.shape != reference.shape:
        raise ValueError("Policy and reference must share an exact token menu")
    return (current.exp() * (current - reference.to(current.device))).sum()


def clipped_token_loss(current, behavior, advantage, epsilon):
    """Average the clipped GRPO surrogate over a sampled command's tokens."""
    if current.shape != behavior.shape or not 0 < epsilon < 1:
        raise ValueError("Incompatible selected-token logps or epsilon")
    ratio = (current - behavior.to(current.device)).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)


def controller_logps(law, observation, *, legal_mask=False, revisit_guard=False):
    """Return greedy controller log probabilities and whether an empty visible mask fell back."""
    logps = law.logps
    if (not legal_mask and not revisit_guard) or observation.get("role") != "carrier":
        return logps, False
    if set(law.actions) != set("NESW") or any(len(path) != 2 for path in law.tokens):
        raise ValueError("A legal move mask requires four single-token direction commands followed by EOS")
    menu, empty, _ = resolve_move_menu(observation, legal_mask=legal_mask, revisit_guard=revisit_guard)
    forbidden = [action not in menu for action in law.actions]
    if empty:
        return logps, True
    logits = logps.masked_fill(torch.tensor(forbidden, device=logps.device), float("-inf"))
    return torch.log_softmax(logits, dim=-1), False
