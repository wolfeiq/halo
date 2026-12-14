"""Verify buffered expert timing, gate mix, and evaluation split handling."""

from copy import deepcopy

import pytest

from .delivery_confirmation_layouts import reference_budget
from .delivery_data import build_cases, build_prompt_index
from .delivery_missions import rollout_missions
from .delivery_navigation_eval import replay_navigation
from .delivery_navigation_layouts import verify_layouts
from .delivery_procedural import ProceduralCases, build_procedural_exclusions


@pytest.fixture(scope="module")
def mixed():
    fixed = build_cases({"train": 1, "development": 1, "test": 1})
    prior = build_procedural_exclusions(c for cases in fixed.values() for c in cases)
    cases = ProceduralCases(prior, seed=201).generate(update=1, count=8, difficulty=1, closed_quarters=3)["cases"]
    return prior, cases


def test_gate_mix_changes_only_fraction_and_keeps_reference_budget(mixed):
    prior, cases = mixed
    verify_layouts(cases, prior, count=8, closed_count=6)
    with pytest.raises(ValueError, match="closed-gate fraction"):
        verify_layouts(cases, prior, count=8)
    for case in cases:
        assert case["procedural_difficulty"] == 1
        assert reference_budget(case, deadline_buffer_ticks=18)["slack_ticks"] == 54


def test_deadline_shift_changes_slack_without_changing_shortest_route(mixed):
    _, cases = mixed
    case = deepcopy(cases[0])
    reference = reference_budget(case, deadline_buffer_ticks=18)
    case["settings"]["deadline_step"] += 83
    delayed = reference_budget(case, deadline_buffer_ticks=18)
    assert delayed["slack_ticks"] == 137
    assert (reference["expert_moves"], reference["expert_delivery_tick"]) == (
        delayed["expert_moves"],
        delayed["expert_delivery_tick"],
    )
    case["complexity"]["closed_steps" if case["settings"]["changed"] else "open_steps"] += 1
    with pytest.raises(ValueError, match="graph distance"):
        reference_budget(case, deadline_buffer_ticks=18)


def test_confirmation_split_survives_rollout_and_replay(mixed):
    _, original = mixed
    cases = deepcopy(original[:2])
    for case in cases:
        case["split"] = "confirmation"
    index = build_prompt_index(cases)
    report = rollout_missions(cases, "confirmation", lambda _, b: ["S"] * len(b), 4, index, scripted_radio=True)
    replay_navigation(cases, report, build_panel=False)
    assert all(ep["split"] == "confirmation" for ep in report["episodes"])
    cases[0]["split"] = "development"
    with pytest.raises(ValueError, match="evaluation cases"):
        replay_navigation(cases, report, build_panel=False)
