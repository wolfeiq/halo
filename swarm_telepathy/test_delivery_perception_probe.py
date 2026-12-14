"""Check map equivalence, distance strata, exact-step labels and registered advancement."""

import re
from collections import Counter

import pytest

from .delivery_data import case_candidates, grid_footprint
from .delivery_env import DeliveryEnv
from .delivery_map import MOVES, displayed_grid, post_pickup_grid
from .delivery_map_formats import MAP_FORMATS, format_observation
from .delivery_perception_probe import CODES, SUBSETS, probe_questions, render_question, select_formats


@pytest.mark.parametrize("closed", [True, False])
def test_renderers_require_only_visible_v3_messages_and_preserve_radios(closed):
    case = next(case_candidates("train", 1))
    env = DeliveryEnv(case["map_row"], {**case["settings"], "changed": closed}, prompt_version="v3")
    for _ in range(2):
        radio = env.observe()
        assert all(format_observation(radio, f) is radio for f in MAP_FORMATS)
        env.step(env.reference_action())
    obs = env.observe()
    bare = {"role": "carrier", "messages": obs["messages"]}
    for f in MAP_FORMATS:
        changed = format_observation(bare, f)
        assert (
            changed["messages"]
            == format_observation({**bare, "oracle_map": None, "changed": not closed}, f)["messages"]
        )
        assert changed["messages"][0] == bare["messages"][0]
        assert (
            changed["messages"][1]["content"].split("\nOnly the inspected gate")[1]
            == bare["messages"][1]["content"].split("\nOnly the inspected gate")[1]
        )
        assert displayed_grid(changed) == tuple(case["map_row"]["prior"])
        assert post_pickup_grid(changed) == post_pickup_grid(bare)


@pytest.mark.parametrize("index", range(4))
def test_question_answers_match_explicit_walks_and_band_counts(index):
    case = next(case_candidates("train", index))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])
    obs, rows = probe_questions(case)
    grid = post_pickup_grid(obs)
    assert Counter(r["kind"] for r in rows) == {"wall": 7, "neighbors": 7, "reachability": 6}
    assert sorted(Counter(r["band"] for r in rows).values()) == [5] * 4
    assert len({r["question"] for r in rows}) == 20
    opened = {(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v == "."}
    for q in rows:
        r, c = q["cell"]
        if q["kind"] == "wall":
            assert (q["answer"] == "Y") == ((r, c) not in opened)
        elif q["kind"] == "neighbors":
            assert SUBSETS[CODES.index(q["answer"])] == "".join(
                m for m, (dr, dc) in MOVES.items() if (r + dr, c + dc) in opened
            )
        else:
            sr, sc, k = map(int, re.search(r"from \((\d+), (\d+)\) in exactly (\d+)", q["question"]).groups())
            frontier = {(sr, sc)}
            for _ in range(k):
                frontier = {(a + dr, b + dc) for a, b in frontier for dr, dc in MOVES.values()} & opened
            assert (q["answer"] == "Y") == ((r, c) in frontier)
        assert render_question(obs, q)[-1]["content"].endswith(q["question"])
        assert "Send your next one-cell move" not in render_question(obs, q)[-1]["content"]


def test_format_selection_inclusive_margin_order_and_fallback():
    def advance(scores):
        return select_formats(
            {f: {"far": {"correct": score, "n": 4500}} for f, score in zip(MAP_FORMATS, scores, strict=True)}
        )

    assert advance([2000, 2450, 2449, 2450]) == ["F1", "F3"]
    assert advance([2000, 2450, 2400, 2449]) == ["F1"]
    assert advance([2000, 2449, 2100, 2449]) == ["F1"]
    assert advance([2000, 2000, 1600, 1300]) == ["F0"]
