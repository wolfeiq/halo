"""Summarize carrier progress, loops and failures from observed grid transitions."""

from collections import Counter


def summarize_navigation(result):
    """Attach movement metrics to each episode and pool counts over all carrier decisions."""
    totals = Counter()
    failures = {"deadline_known_blocked": 0, "deadline_revisits_no_blocks": 0, "other": 0}
    failure_types = {"single_detour": 0, "loop": 0, "other": 0}
    deviations = Counter()
    for episode in result["episodes"]:
        visited, refused = set(), set()
        counts = {"progress_moves": 0, "revisits": 0, "repeat_refusals": 0, "all_illegal_fallbacks": 0}
        counts.update(oscillation=0, revisit_guard_fallbacks=0)
        step, first_deviation, last_edge = 0, None, None
        for turn in episode["decisions"]:
            after = tuple(turn["cell_after"])
            if turn["role"] == "carrier":
                step += 1
                before = tuple(turn["cell_before"])
                if not turn["accepted_shortest"] and first_deviation is None:
                    first_deviation = step
                counts["oscillation"] += before != after and last_edge == (after, before)
                last_edge = before, after
                counts["revisit_guard_fallbacks"] += turn.get("revisit_guard_fallback", False)
                counts["all_illegal_fallbacks"] += turn.get("all_illegal_fallback", False)
            if turn["role"] == "carrier" and turn["outcome"] != "invalid_action":
                before = tuple(turn["cell_before"])
                visited.add(before)
                turn["progress_move"] = turn["reported_progress_cells"] == 1
                turn["revisit"] = before != after and after in visited
                turn["repeat_refusal"] = bool(turn["blocked"] and (before, turn["action"]) in refused)
                if turn["blocked"]:
                    refused.add((before, turn["action"]))
                counts["progress_moves"] += turn["progress_move"]
                counts["revisits"] += turn["revisit"]
                counts["repeat_refusals"] += turn["repeat_refusal"]
            visited.add(after)
        counts["carrier_decisions"] = step
        episode.update(counts)
        moves = episode["carrier_attempts"]
        episode["progress_rate"] = counts["progress_moves"] / moves if moves else None
        failure = None
        if not episode["delivered"]:
            failure = "other"
            if episode["reason"] == "deadline" and episode["known_blocked_attempts"]:
                failure = "deadline_known_blocked"
            elif episode["reason"] == "deadline" and counts["revisits"] and episode["blocked_attempts"] == 0:
                failure = "deadline_revisits_no_blocks"
            failures[failure] += 1
        episode["failure_class"] = failure
        episode["first_deviation_step"] = first_deviation
        deviations[str(first_deviation) if first_deviation is not None else "none"] += 1
        failure_type = None
        if not episode["delivered"]:
            if counts["oscillation"] >= 3:
                failure_type = "loop"
            elif counts["oscillation"] == 0 and step <= episode["expert_moves"] + 2:
                failure_type = "single_detour"
            else:
                failure_type = "other"
            failure_types[failure_type] += 1
        episode["failure_type"] = failure_type
        totals.update(counts)
    moves = result["summary"]["carrier_attempts"]
    result["summary"].update(
        totals,
        progress_rate=totals["progress_moves"] / moves if moves else None,
        failure_classes=failures,
        failure_types=failure_types,
        first_deviation_step_histogram=dict(deviations),
    )
    return result
