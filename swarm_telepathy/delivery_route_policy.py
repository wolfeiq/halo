"""Decode carrier plans freely and score their routes on the communicated post-gate map."""

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from transformers import GenerationConfig

from .delivery_env import distances_to
from .delivery_evaluation import prompt_sha256
from .delivery_map import MOVES, displayed_cells, displayed_gate, post_pickup_grid, resolve_move_menu

ROUTE_TOKEN_LIMIT = 192
_ROUTE = re.compile(r"ROUTE: ([NESW](?: [NESW])*)\nMOVE: ([NESW])\n?")


class RouteCache:
    """Persist width-one greedy replies and MOVE scores across controllers of the same checkpoint."""

    def __init__(self, path, identity):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.identity = identity
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS replies (policy TEXT, prompt TEXT, reply TEXT, PRIMARY KEY(policy,prompt))"
        )

    def get(self, digest):
        row = self.db.execute(
            "SELECT reply FROM replies WHERE policy=? AND prompt=?", (self.identity, digest)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, digest, raw):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO replies VALUES (?,?,?)",
                (self.identity, digest, json.dumps(raw, allow_nan=False)),
            )

    def close(self):
        self.db.close()


class _DirectionScores:
    def __init__(self, tokenizer, device):
        self.token_sets = {}
        for prefix in ("", " "):
            ids = [tokenizer.encode(prefix + move, add_special_tokens=False) for move in MOVES]
            if any(len(path) != 1 for path in ids):
                raise ValueError("MOVE scoring requires one token per direction with and without a leading space")
            self.token_sets[prefix] = [path[0] for path in ids]
        self.ids = torch.tensor([*self.token_sets[""], *self.token_sets[" "]], device=device)
        self.steps = []

    def __call__(self, input_ids, scores):
        self.steps.append(scores.index_select(-1, self.ids).detach())
        return scores


def _generate(model, tokenizer, observations):
    prompts = [
        tokenizer.apply_chat_template(o["messages"], tokenize=True, add_generation_prompt=True, return_dict=False)
        for o in observations
    ]
    width = max(map(len, prompts))
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    ids = torch.tensor([[pad] * (width - len(p)) + list(p) for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    scorer = _DirectionScores(tokenizer, ids.device)
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=pad,
        max_new_tokens=ROUTE_TOKEN_LIMIT,
    )
    generated = model.generate(input_ids=ids, attention_mask=mask, generation_config=config, logits_processor=[scorer])
    scores = torch.stack(scorer.steps, dim=1).float().cpu().tolist()
    results = []
    for tokens, sample_scores in zip(generated[:, width:].tolist(), scores, strict=True):
        terminated = eos in tokens
        if terminated:
            tokens = tokens[: tokens.index(eos)]
        reply = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
        match = _ROUTE.fullmatch(reply) if terminated else None
        move_logits = {}
        if match:
            # Decoding starts at the actual sampled token boundary, including a possible leading space.
            for index in range(len(tokens) - 1, -1, -1):
                prefix = tokenizer.decode(tokens[:index], clean_up_tokenization_spaces=False)
                if len(prefix) > match.start(2):
                    continue
                gap = reply[len(prefix) : match.start(2)]
                if (
                    gap not in scorer.token_sets
                    or tokens[index] != scorer.token_sets[gap][list(MOVES).index(match[2])]
                ):
                    raise ValueError("Parsed MOVE spans an unsupported tokenizer boundary")
                start = 4 if gap else 0
                move_logits = dict(zip(MOVES, sample_scores[index][start : start + 4], strict=True))
                break
        results.append({"route_reply": reply, "route_truncated": not terminated, "move_logits": move_logits})
    return results


def score_route(observation, raw, *, legal_mask=False, revisit_guard=False):
    """Apply MOVE controls only to an intact reply and score the original route independently."""
    match = None if raw["route_truncated"] else _ROUTE.fullmatch(raw["route_reply"])
    result = {
        **raw,
        "action": "INVALID_ROUTE",
        "route_parsed": bool(match),
        "route_outcome": "invalid_reply",
        "first_illegal_route_step": None,
        "route_valid": False,
        "route_excess": None,
        "raw_move": None,
        "move_consistent": None,
        "executed_move_consistent": None,
    }
    if match is None:
        return result
    route, move = match[1].split(), match[2]
    action = move
    if legal_mask or revisit_guard:
        allowed, _, _ = resolve_move_menu(observation, legal_mask=legal_mask, revisit_guard=revisit_guard)
        if move not in allowed:
            action = max(allowed, key=raw["move_logits"].__getitem__)
    cell, dock = displayed_cells(observation)
    grid = post_pickup_grid(observation)
    distances = distances_to(grid, dock)
    excess = len(route) - distances[cell]
    gate, height = displayed_gate(observation)
    for index, direction in enumerate(route, 1):
        dr, dc = MOVES[direction]
        cell = (cell[0] + dr, cell[1] + dc)
        if cell not in distances:
            result["route_outcome"] = "closed_gate" if cell == gate and height > 0.30 else "visible_wall"
            result["first_illegal_route_step"] = index
            break
    else:
        result["route_valid"] = cell == dock
        result["route_outcome"] = "valid" if cell == dock else "wrong_endpoint"
    result.update(
        action=action,
        route_excess=excess,
        raw_move=move,
        move_consistent=route[0] == move,
        executed_move_consistent=route[0] == action,
    )
    return result


@torch.inference_mode()
def route_choices(
    model, tokenizer, observations, *, forward_batch_size=1, legal_mask=False, revisit_guard=False, cache=None
):
    """Decode route-instructed observations and return executable actions with pre-controller evidence."""
    if forward_batch_size < 1 or (cache is not None and forward_batch_size != 1):
        raise ValueError("Use a positive generation batch size and width one with a persistent cache")
    choices = []
    for start in range(0, len(observations), forward_batch_size):
        batch = observations[start : start + forward_batch_size]
        digest = prompt_sha256(batch[0]["messages"]) if cache else None
        cached = cache.get(digest) if cache else None
        raws = [cached] if cached is not None else _generate(model, tokenizer, batch)
        if cache and cached is None:
            cache.put(digest, raws[0])
        choices.extend(
            dict(
                score_route(obs, raw, legal_mask=legal_mask, revisit_guard=revisit_guard),
                route_prompt_sha256=prompt_sha256(obs["messages"]),
            )
            for obs, raw in zip(batch, raws, strict=True)
        )
    return choices


def summarize_routes(episodes):
    rows = [r for ep in episodes for r in ep["decisions"] if "route_parsed" in r]
    parsed = [r for r in rows if r["route_parsed"]]
    valid = [r for r in parsed if r["route_valid"]]
    return {
        "replies": len(rows),
        "route_outcomes": dict(Counter(r["route_outcome"] for r in rows if "route_outcome" in r)),
        "first_illegal_step_counts": dict(
            Counter(r["first_illegal_route_step"] for r in rows if r.get("first_illegal_route_step"))
        ),
        "invalid_count": len(rows) - len(parsed),
        "invalid_rate": (len(rows) - len(parsed)) / len(rows) if rows else None,
        "truncated": sum(r["route_truncated"] for r in rows),
        "valid_count": len(valid),
        "valid_rate_all_replies": len(valid) / len(rows) if rows else None,
        "mean_excess_parsed": mean(r["route_excess"] for r in parsed) if parsed else None,
        "mean_excess_valid": mean(r["route_excess"] for r in valid) if valid else None,
        "move_consistency_parsed": mean(r["move_consistent"] for r in parsed) if parsed else None,
        "executed_move_consistency_parsed": mean(r["executed_move_consistent"] for r in parsed) if parsed else None,
    }
