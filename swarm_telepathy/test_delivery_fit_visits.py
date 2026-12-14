"""Check shortest-path membership, fit denominators and held panel sampling."""

import copy

import pytest

from .delivery_dagger_data import collect_visits
from .delivery_data import accepted_carrier_moves, case_candidates, grid_footprint
from .delivery_evaluation import prompt_sha256
from .delivery_fit_visits import (
    COLLECTION_SEED,
    replay_visits,
    sample_quotas,
    sample_selection,
    selection_pass,
    summarize_fit,
    visit_record,
)
from .delivery_map import render_grid


def _case(split, i=0):
    c = next(case_candidates("train", i))
    c.update(split=split, geometry_sha256=grid_footprint(c["map_row"]["prior"]))
    return c


def _grid_observation(cell):
    grid = ("#########", "#...#####", "#...#####", *(["#########"] * 6))
    text = (
        f"Carrier currently at {cell}; registered destination cell is (1, 3).\n"
        f"Only the inspected gate cell (2, 1) has measured surface height 0.00 m.\n{render_grid(grid)}"
    )
    return {"role": "carrier", "messages": [{"role": "user", "content": text}], "allowed_actions": list("NESW")}


def test_alternate_shortest_path_counts_as_correct_outside_canonical_path():
    case = {"case_id": "test", "map_row": {"start": [2, 1]}, "geometry_sha256": "shape", "split": "train"}
    start = visit_record(case, _grid_observation((2, 1)), 0)
    branch = visit_record(case, _grid_observation((2, 2)), 1)
    assert start["accepted_actions"] == ["N", "E"]
    assert start["on_expert_path"] and start["distance"] == 3
    assert not branch["on_expert_path"] and branch["on_any_shortest_path"] and branch["distance"] == 2
    rows = [
        dict(start, prediction="E", prompt_sha256=start["base_prompt_sha256"]),
        dict(branch, prediction="INVALID_ROUTE", prompt_sha256=branch["base_prompt_sha256"]),
    ]
    stats = summarize_fit([rows[0], *rows])
    assert (stats["count"], stats["correct"], stats["unique_prompts"]) == (3, 2, 2)
    assert stats["groups"]["distance_expert/2/off"] == {"correct": 0, "count": 1, "accuracy": 0}
    assert stats["groups"]["band_expert/9+/off"]["accuracy"] is None


def test_replay_checks_actions_and_held_collection_uses_only_its_registered_split():
    cases = [_case("train"), _case("train", 1)]

    def choose(observations):
        return [accepted_carrier_moves(o)[-1] for o in observations]

    visits, _ = collect_visits(cases, choose, "C-s1", 1, 101)
    replayed = replay_visits(cases, visits)
    assert [r["base_prompt_sha256"] for r in replayed] == [r["prompt_sha256"] for r in visits]
    corrupted = copy.deepcopy(visits)
    corrupted[-1]["event"]["reward"] += 1
    with pytest.raises(ValueError, match="transition"):
        replay_visits(cases, corrupted)
    with pytest.raises(ValueError, match="selection layouts"):
        selection_pass(cases, choose, beta=0.5, seed=101)
    held = [{**c, "split": "selection"} for c in cases]
    result = selection_pass(held, choose, beta=0.5, seed=101)
    assert [r["base_prompt_sha256"] for r in result] == [prompt_sha256(r["messages"]) for r in visits]
    assert [r["takeover"] for r in result] == [r["expert_takeover"] for r in visits]


def test_sampling_is_fixed_exact_and_proportional_to_unweighted_visits():
    assert sample_quotas([1, 1, 1], 5) == [2, 2, 1]
    result, info = sample_selection(lambda seed: [{"seed": seed, "k": k} for k in range(7)], 10, 0)
    assert info == {"passes": 2, "population": 14}
    assert len({(r["seed"], r["k"]) for r in result}) == 10
    assert {r["seed"] for r in result} == {COLLECTION_SEED, COLLECTION_SEED + 1}
    again, _ = sample_selection(lambda seed: [{"seed": seed, "k": k} for k in range(7)], 10, 0)
    assert again == result
