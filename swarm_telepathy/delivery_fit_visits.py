"""Reconstruct diagnostic decision events and label their position on shortest paths."""

import json
import random
from collections import Counter
from functools import lru_cache

from .delivery_data import accepted_carrier_moves, build_memory_demonstrations
from .delivery_env import DeliveryEnv, distances_to
from .delivery_evaluation import prompt_sha256
from .delivery_map import MOVES, displayed_cells, displayed_grid, post_pickup_grid

FIT_SIZE = 2000
COLLECTION_SEED = 93102026
SAMPLE_SEED = 93112026


@lru_cache(maxsize=2048)
def _path_fields(grid, start, dock):
    toward = distances_to(grid, dock)
    away = distances_to(grid, start)
    path = {start}
    cell = start
    while cell != dock:
        for dr, dc in MOVES.values():
            neighbor = cell[0] + dr, cell[1] + dc
            if toward.get(neighbor) == toward[cell] - 1:
                cell = neighbor
                path.add(cell)
                break
        else:
            raise ValueError("The reference route does not reach the dispatch")
    return toward, away, path


def visit_record(case, observation, index):
    cell, dock = displayed_cells(observation)
    start = tuple(case["map_row"]["start"])
    toward, away, path = _path_fields(post_pickup_grid(observation), start, dock)
    return {
        "case_id": case["case_id"],
        "split": case["split"],
        "geometry_sha256": case["geometry_sha256"],
        "decision_index": index,
        "observation": observation,
        "base_prompt_sha256": prompt_sha256(observation["messages"]),
        "cell": list(cell),
        "dispatched_dock": list(dock),
        "accepted_actions": list(accepted_carrier_moves(observation)),
        "distance": toward[cell],
        "on_expert_path": cell in path,
        "on_any_shortest_path": away[cell] + toward[cell] == toward[start],
    }


def _carriers(cases, buffer):
    envs = []
    for case in cases:
        env = DeliveryEnv(case["map_row"], case["settings"], prompt_version="v3", deadline_buffer_ticks=buffer)
        for role in ("scout", "explorer"):
            if env.role != role:
                raise ValueError("Malformed expert radio prefix")
            env.step(env.reference_action())
        envs.append(env)
    return envs


def replay_visits(cases, visits, *, rl=False):
    """Replay the recorded trajectory and verify each event before extracting its pre-action observation."""
    envs = _carriers(cases, 18)
    by_id = {c["case_id"]: (c, e) for c, e in zip(cases, envs, strict=True)}
    if len(cases) != len(by_id) or any(c["split"] != "train" for c in cases):
        raise ValueError("Training visits require distinct training case IDs")
    records = []
    for row in visits:
        case, env = by_id[row["case_id"]]
        index = row["decision_index"] - int(rl)
        if env.done or env.moves != index or case["geometry_sha256"] != row["geometry_sha256"]:
            raise ValueError(f"Visit identity mismatch for {case['case_id']} at {index}")
        rec = visit_record(case, env.observe(), index)
        if not rl and rec["accepted_actions"] != row["accepted_actions"]:
            raise ValueError("Archived accepted actions disagree with the replayed state")
        if "base_prompt_sha256" in row and row["base_prompt_sha256"] != rec["base_prompt_sha256"]:
            raise ValueError("Archived base prompt disagrees with the replayed state")
        if not rl and row["prompt_sha256"] != prompt_sha256(row["messages"]):
            raise ValueError("Archived training messages disagree with their receipt")
        if not rl:
            rec["training_prompt_sha256"] = row["prompt_sha256"]
        action = row["executed_action"] if rl else row["event"]["action"]
        event = env.step(action)
        if not rl and json.dumps(event, sort_keys=True) != json.dumps(row["event"], sort_keys=True):
            raise ValueError("Replayed training transition differs from the saved visit")
        records.append(rec)
    if not all(e.done for e in envs):
        raise ValueError("Incomplete trajectory in training visits")
    return records


def expert_fit_visits(cases, originals):
    by_grid = {tuple(c["map_row"]["prior"]): c for c in cases}
    converted = build_memory_demonstrations(cases, originals, prompt_version="v3")
    result = []
    for item in converted:
        messages = item["messages"]
        if messages[-1]["content"] not in MOVES:
            continue
        obs = {"role": "carrier", "messages": messages[:-1], "allowed_actions": list(MOVES)}
        result.append(visit_record(by_grid[displayed_grid(obs)], obs, len(result)))
    return result


def selection_pass(cases, policy, *, beta, seed, expert_only=False):
    """Collect S5 visits after scripted dispatch, with the original DAgger ordering of takeover draws."""
    if any(c["split"] != "selection" for c in cases):
        raise ValueError("Diagnostic collection requires selection layouts")
    envs = _carriers(cases, 18)
    rng = random.Random(seed)
    records = []
    while active := [i for i, env in enumerate(envs) if not env.done]:
        observations = [envs[i].observe() for i in active]
        actions = [envs[i].reference_action() for i in active] if expert_only else policy(observations)
        for idx, obs, proposed in zip(active, observations, actions, strict=True):
            env = envs[idx]
            expert = env.reference_action()
            takeover = rng.random() < beta
            action = expert if takeover else proposed
            rec = visit_record(cases[idx], obs, env.moves)
            rec.update(collection_seed=seed, takeover=takeover, policy_action=proposed, executed_action=action)
            records.append(rec)
            env.step(action)
    if expert_only:
        for case in cases:
            if not case["settings"]["changed"]:
                continue
            env = _carriers([case], 18)[0]
            recovery = env.step(case["complexity"]["open_first"])
            if not recovery.get("blocked"):
                raise ValueError("An S5 expert recovery must start after a blocked move")
            while not env.done:
                rec = visit_record(case, env.observe(), env.moves)
                action = env.reference_action()
                rec.update(collection_seed=seed, takeover=True, policy_action=action, executed_action=action)
                records.append(rec)
                env.step(action)
        records = list({row["base_prompt_sha256"]: row for row in records}.values())
    return records


def sample_quotas(counts, size=FIT_SIZE):
    if not counts or any(n <= 0 for n in counts):
        raise ValueError("Each supervised source must contain decision events")
    total = sum(counts)
    quotas = [size * n // total for n in counts]
    order = sorted(range(len(counts)), key=lambda i: -(size * counts[i] % total))
    for index in order[: size - sum(quotas)]:
        quotas[index] += 1
    return quotas


def sample_selection(collect, quota, source_index):
    pool = []
    passes = 0
    while len(pool) < quota:
        rows = collect(COLLECTION_SEED + passes)
        if not rows:
            raise ValueError("An S5 collection pass produced no carrier decisions")
        pool.extend(rows)
        passes += 1
    selection = sorted(random.Random(SAMPLE_SEED + source_index).sample(range(len(pool)), quota))
    return [dict(pool[i], population_index=i) for i in selection], {"passes": passes, "population": len(pool)}


def summarize_fit(rows):
    counts = Counter()
    wins = Counter()
    for row in rows:
        d = row["distance"]
        band = "1-2" if d <= 2 else "3-4" if d <= 4 else "5-8" if d <= 8 else "9+"
        path = "on" if row["on_expert_path"] else "off"
        keys = (
            "all",
            f"distance/{d}",
            f"band/{band}",
            f"expert/{path}",
            f"band_expert/{band}/{path}",
            f"distance_expert/{d}/{path}",
            f"any_shortest/{'on' if row['on_any_shortest_path'] else 'off'}",
        )
        for key in keys:
            counts[key] += 1
            wins[key] += row["prediction"] in row["accepted_actions"]
    keys = set(counts) | {
        f"band_expert/{band}/{path}" for band in ("1-2", "3-4", "5-8", "9+") for path in ("on", "off")
    }
    groups = {
        key: {"count": counts[key], "correct": wins[key], "accuracy": wins[key] / counts[key] if counts[key] else None}
        for key in sorted(keys)
    }
    if "all" not in groups:
        raise ValueError("Cannot summarize an empty decision set")
    return {
        **groups.pop("all"),
        "unique_prompts": len({r["prompt_sha256"] for r in rows}),
        "unique_case_cells": len({(r["case_id"], tuple(r["cell"])) for r in rows}),
        "groups": groups,
    }
