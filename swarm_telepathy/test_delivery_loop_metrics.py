"""Pin mission-wide revisit masking and pre-action route diagnostics."""

from .delivery_map import resolve_move_menu
from .delivery_navigation_metrics import summarize_navigation


def test_revisit_guard_reopens_only_legal_moves_when_every_neighbor_was_seen():
    rows = ["#########"] * 9
    rows[3] = "##....###"
    text = (
        "Its registered destination cell is (3, 5). Carrier currently at (3, 3).\n"
        + "\n".join(f"{r} {cells}" for r, cells in enumerate(rows))
        + "\nOnly the inspected gate cell (3, 4) can change. Post-pickup measured surface height 0.00 m."
        + "\nVisited this mission: (3, 3)"
    )
    obs = {"messages": [{"content": text}], "visited_cells": {(3, 2), (3, 3)}}
    assert resolve_move_menu(obs, legal_mask=True, revisit_guard=True) == (("E",), False, False)
    obs["visited_cells"].add((3, 4))
    assert resolve_move_menu(obs, legal_mask=True, revisit_guard=True) == (("E", "W"), False, True)


def _episode(cells, shortest, expert_moves):
    return {
        "delivered": False,
        "reason": "deadline",
        "blocked_attempts": 0,
        "known_blocked_attempts": 0,
        "carrier_attempts": len(shortest),
        "expert_moves": expert_moves,
        "decisions": [
            {
                "role": "carrier",
                "outcome": None,
                "cell_before": (0, before),
                "cell_after": (0, after),
                "accepted_shortest": accepted,
                "reported_progress_cells": 0,
                "blocked": False,
            }
            for before, after, accepted in zip(cells[:-1], cells[1:], shortest, strict=True)
        ],
    }


def test_overlapping_oscillations_count_from_start_and_stationary_interrupts_reversal():
    loop = _episode([1, 2, 1, 2, 1], [True, False, True, False], 3)
    interrupted = _episode([1, 2, 2, 1], [True, True, False], 1)
    non_loop = _episode([1, 2, 1], [True, False], 1)
    exact = _episode([1, 1], [True], 1)
    result = summarize_navigation(
        {"episodes": [loop, interrupted, non_loop, exact], "summary": {"carrier_attempts": 10}}
    )
    assert (loop["oscillation"], loop["first_deviation_step"], loop["failure_type"]) == (3, 2, "loop")
    assert (interrupted["oscillation"], interrupted["first_deviation_step"], interrupted["failure_type"]) == (
        0,
        3,
        "single_detour",
    )
    assert non_loop["failure_type"] == "other" and exact["first_deviation_step"] is None
    assert result["summary"]["first_deviation_step_histogram"] == {"2": 2, "3": 1, "none": 1}
