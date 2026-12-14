"""Execute lockstep grid missions from role-local observations."""

from collections import Counter, defaultdict
from statistics import mean

from .delivery_data import accepted_carrier_moves, build_prompt_index, known_blocked_reason, verify_prompt_split
from .delivery_env import DeliveryEnv
from .delivery_evaluation import prompt_sha256
from .delivery_map import resolve_move_menu
from .delivery_navigation_metrics import summarize_navigation


def rollout_missions(
    cases,
    split,
    choose,
    max_turns,
    prompt_index=None,
    *,
    scripted_radio=False,
    prompt_version="v1",
    legal_mask=False,
    revisit_guard=False,
    deadline_buffer_ticks=0,
):
    if max_turns < 1 or not cases or any(c["split"] != split for c in cases):
        raise ValueError(f"Expected nonempty {split} missions and positive max_turns")
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate mission IDs")
    index = build_prompt_index(cases) if prompt_index is None else prompt_index
    worlds = [
        DeliveryEnv(
            c["map_row"], c["settings"], prompt_version=prompt_version, deadline_buffer_ticks=deadline_buffer_ticks
        )
        for c in cases
    ]
    starts = [env.tick for env in worlds]
    visited = [{env.cell} for env in worlds]
    histories = [[] for _ in cases]
    for _ in range(max_turns):
        batches = defaultdict(list)
        for i, env in enumerate(worlds):
            if not env.done:
                obs = env.observe()
                if revisit_guard and obs["role"] == "carrier":
                    obs["visited_cells"] = frozenset(visited[i])
                verify_prompt_split(obs, split, index)
                batches[obs["role"]].append((i, obs))
        if not batches:
            break
        for role, batch in batches.items():
            observations = [obs for _, obs in batch]
            actions = (
                [worlds[i].reference_action() for i, _ in batch]
                if choose is None or (scripted_radio and role != "carrier")
                else choose(role, observations)
            )
            for (i, obs), action in zip(batch, actions, strict=True):
                env = worlds[i]
                metadata = action if isinstance(action, dict) else {}
                action = metadata.get("action", action)
                start = env.tick
                before = env.cell
                if role == "carrier":
                    _, empty, guarded = resolve_move_menu(obs, legal_mask=legal_mask, revisit_guard=revisit_guard)
                    shortest = action in accepted_carrier_moves(obs)
                reason = (
                    known_blocked_reason(obs, action)
                    if role == "carrier" and action in obs["allowed_actions"]
                    else None
                )
                event = env.step(action)
                visited[i].add(env.cell)
                histories[i].append(
                    {
                        **metadata,
                        "role": role,
                        **(
                            {
                                "cell_before": list(before),
                                "accepted_shortest": shortest,
                                "reported_progress_cells": event.get("reported_progress_cells", 0),
                                "all_illegal_fallback": empty,
                                "revisit_guard_fallback": guarded,
                            }
                            if role == "carrier"
                            else {}
                        ),
                        "controller": "scripted"
                        if choose is None or (scripted_radio and role != "carrier")
                        else "policy",
                        "prompt_sha256": prompt_sha256(obs["messages"]),
                        "action": action,
                        "tick_before": start,
                        "tick_after": env.tick,
                        "cell_after": list(env.cell),
                        "blocked": event.get("blocked"),
                        "known_blocked_reason": reason,
                        "outcome": event["reason"],
                    }
                )
    episodes = []
    for case, env, start, trace in zip(cases, worlds, starts, histories, strict=True):
        episodes.append(
            {
                "case_id": case["case_id"],
                "geometry_sha256": case["geometry_sha256"],
                "split": split,
                "delivered": env.success,
                "reason": env.reason if env.done else "turn_horizon",
                "start_tick": start,
                "terminal_tick": env.tick,
                "observed_elapsed_ticks": env.tick - start,
                "deadline_tick": env.deadline,
                "capped_ticks": (env.tick if env.success else env.deadline) - start,
                "carrier_attempts": env.moves,
                "expert_moves": env.expert_moves,
                "blocked_attempts": sum(r["blocked"] is True for r in trace),
                "known_blocked_attempts": sum(r["known_blocked_reason"] is not None for r in trace),
                "decisions": trace,
            }
        )
    return summarize_missions(episodes)


def summarize_missions(episodes):
    """Pool navigation metrics and timing from complete mission traces in roster order."""
    delivered = [r for r in episodes if r["delivered"]]
    known_blocks = sum(r["known_blocked_attempts"] for r in episodes)
    attempts = sum(r["carrier_attempts"] for r in episodes)
    return summarize_navigation(
        {
            "episodes": episodes,
            "summary": {
                "missions": len(episodes),
                "carrier_attempts": attempts,
                "known_blocked_attempts": known_blocks,
                "known_blocked_rate": known_blocks / attempts if attempts else None,
                "deliveries": len(delivered),
                "delivery_rate": len(delivered) / len(episodes),
                "mean_capped_ticks": mean(r["capped_ticks"] for r in episodes),
                "mean_successful_elapsed_ticks": mean(r["observed_elapsed_ticks"] for r in delivered)
                if delivered
                else None,
                "failure_counts": dict(Counter(r["reason"] for r in episodes if not r["delivered"])),
                "blocked_attempts": sum(r["blocked_attempts"] for r in episodes),
            },
        }
    )
