"""Check map-format parity in training, collection and held-out control."""

from functools import partial

import pytest

from .delivery_dagger_data import collect_visits
from .delivery_data import accepted_carrier_moves, case_candidates, grid_footprint
from .delivery_env import DeliveryEnv
from .delivery_evaluation import prompt_sha256
from .delivery_map_training_data import carrier_observation, collection_health
from .delivery_route_policy import score_route
from .delivery_route_training import canonical_route_target


def _case():
    case = next(case_candidates("train", 1))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])
    return case


@pytest.mark.parametrize("fmt", ("F0", "F1", "F2", "F3"))
def test_formatted_policy_sees_the_same_legal_targets_in_dagger_and_mission_replay(fmt):
    case = _case()
    env = DeliveryEnv(case["map_row"], case["settings"], prompt_version="v3", deadline_buffer_ticks=18)
    transform = partial(carrier_observation, map_format=fmt, plan=True)
    for _ in range(2):
        radio = env.observe()
        assert transform(radio) is radio
        env.step(env.reference_action())

    def expert(observations):
        results = []
        for obs in observations:
            text = "\n".join(m["content"] for m in obs["messages"])
            assert "exactly one move" not in text and "Send your next one-cell move." not in text
            assert text.count("Reply with two lines:") == 1
            reply = canonical_route_target(obs["messages"], accepted_carrier_moves(obs)[0])
            result = score_route(obs, {"route_truncated": False, "route_reply": reply})
            assert result["route_valid"] and result["route_outcome"] == "valid"
            results.append(result)
        return results

    rows, episodes = collect_visits([case], expert, "P-s1", 1, 23, transform=transform)
    assert episodes[0]["delivered"]
    for row in rows:
        base = env.observe()
        assert row["base_prompt_sha256"] == prompt_sha256(base["messages"])
        assert row["messages"] == transform(base)["messages"] and row["prompt_sha256"] == prompt_sha256(
            row["messages"]
        )
        assert accepted_carrier_moves(base) == tuple(row["accepted_actions"])
        env.step(row["event"]["action"])


def test_health_includes_terminal_invalid_replies_and_applies_strict_two_percent_limit():
    controls = [{"case_id": i} for i in range(5) for _ in range(10)]
    rows = [{**r, "route_decision": {"route_parsed": True}} for r in controls]
    assert collection_health(rows, controls, range(5))["passed"]
    rows[0]["route_decision"]["route_parsed"] = False
    assert not collection_health(rows, controls, range(5))["passed"]
    rows[0]["route_decision"]["route_parsed"] = True
    assert collection_health([r for j, r in enumerate(rows) if j % 10 < 8], controls, range(5))["passed"]
    assert not collection_health([r for j, r in enumerate(rows) if j % 10 < 7], controls, range(5))["passed"]
    with pytest.raises(ValueError, match="every registered mission"):
        collection_health(rows[:-10], controls, range(5))
