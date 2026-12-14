"""Model-visible v5 carrier prompts and matched collection health checks."""

from collections import Counter
from statistics import median

from .delivery_map_formats import format_observation
from .delivery_route_training import ROUTE_INSTRUCTION


def carrier_observation(observation, map_format, *, plan=False):
    """Render only visible carrier data and remove both single-move instructions for a planning policy."""
    result = format_observation(observation, map_format)
    if not plan or result["role"] != "carrier":
        return result
    system, user = result["messages"]
    old_system = "Reply with exactly one move: N, E, S, or W."
    old_user = " Send your next one-cell move."
    if system["content"].count(old_system) != 1 or user["content"].count(old_user) != 1:
        raise ValueError("Planning requires the expected original carrier system and user instructions")
    return {
        **result,
        "messages": [
            {**system, "content": system["content"].replace(old_system, ROUTE_INSTRUCTION)},
            {**user, "content": user["content"].replace(old_user, "")},
        ],
    }


def collection_health(visits, control_visits, case_ids):
    """Measure raw invalid replies and per-mission decision counts, including the terminal invalid turn."""
    ids = set(case_ids)
    counts = [Counter(r["case_id"] for r in rows) for rows in (visits, control_visits)]
    if not ids or any(set(c) != ids for c in counts):
        raise ValueError("Matched P and C collections must visit every registered mission")
    invalid = sum(not r["route_decision"]["route_parsed"] for r in visits)
    p_median, c_median = (median(c.values()) for c in counts)
    return {
        "cases": len(ids),
        "decisions": len(visits),
        "invalid_decisions": invalid,
        "invalid_rate": invalid / len(visits),
        "plan_median_decisions": p_median,
        "control_median_decisions": c_median,
        "passed": invalid * 50 < len(visits) and 4 * c_median <= 5 * p_median <= 6 * c_median,
    }
