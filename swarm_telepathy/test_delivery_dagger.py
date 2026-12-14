"""Verify on-policy labelling, takeover schedules, and aggregate supervision."""

import json
import random
from collections import Counter

import pytest

from . import delivery_dagger_data
from .delivery_dagger_data import collect_visits, parent_adapter, training_examples
from .delivery_data import accepted_carrier_moves, case_candidates, grid_footprint, known_blocked_reason
from .delivery_evaluation import ACTION_CLASSES, prompt_sha256
from .evaluate import hash_file


def test_collect_retains_blocked_recovery_and_does_not_execute_expert_after_round_one():
    case = next(case_candidates("train", 1))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])

    def choose(observations):
        return [next((a for a in row["allowed_actions"] if known_blocked_reason(row, a)), "N") for row in observations]

    rows, episodes = collect_visits([case], choose, "B", 2, 1)
    assert rows and len(episodes) == 1
    assert len(rows) == episodes[0]["moves"]
    assert all(not row["expert_takeover"] and row["policy_action"] == row["event"]["action"] for row in rows)
    first_block = next(i for i, row in enumerate(rows[:-1]) if row["event"]["blocked"])
    next_row = rows[first_block + 1]
    assert "blocked; held position" in next_row["messages"][1]["content"]
    assert "Moves already refused from your current cell: none." not in next_row["messages"][1]["content"]
    assert next_row["accepted_actions"] == list(accepted_carrier_moves(next_row))
    assert next_row["prompt_sha256"] == prompt_sha256(next_row["messages"])
    mixed, _ = collect_visits([case], choose, "A", 1, 1)
    assert {row["expert_takeover"] for row in mixed} == {True, False}
    for row in mixed:
        assert row["event"]["action"] == (row["reference_action"] if row["expert_takeover"] else row["policy_action"])


def test_tied_targets_survive_aggregation_and_exposure_accounting():
    originals = [
        {"messages": [{"role": "user", "content": action}, {"role": "assistant", "content": action}]}
        for actions in ACTION_CLASSES.values()
        for action in actions
    ]
    originals.append(
        {"messages": [{"role": "user", "content": "another north"}, {"role": "assistant", "content": "N"}]}
    )
    prompt = [{"role": "user", "content": "timed grid"}]
    row = {
        "split": "train",
        "role": "carrier",
        "messages": prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "accepted_actions": ["N", "E"],
    }
    examples, counts = training_examples(originals, [row, row], 42)
    assert counts["original_unique_rows"] == 13
    assert counts["original_exposures_per_epoch"] == 24
    assert counts["dagger_visited_rows"] == 2
    assert counts["dagger_distinct_prompts"] == 1
    assert counts["total_exposures_per_epoch"] == 26
    assert sorted(action for _, p, action in examples if p == prompt) == ["E", "N"]
    radio = Counter((r, a) for r, _, a in examples if r != "carrier")
    assert set(radio.values()) == {2}
    with pytest.raises(ValueError, match="Inconsistent"):
        training_examples(originals, [row, {**row, "accepted_actions": ["S"]}], 42)
    with pytest.raises(ValueError, match="non-training"):
        training_examples(originals, [{**row, "split": "development"}], 42)


def test_fixed_loop_supervises_every_visit_and_doubles_only_the_disagreeing_proposal():
    originals = [
        {"messages": [{"role": "user", "content": action}, {"role": "assistant", "content": action}]}
        for actions in ACTION_CLASSES.values()
        for action in actions
    ]
    prompt = [{"role": "user", "content": "two shortest paths"}]
    visit = {
        "split": "train",
        "role": "carrier",
        "messages": prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "accepted_actions": ["N", "E"],
        "reference_action": "N",
        "policy_action": "E",
        "event": {"action": "N"},
    }
    examples, counts = training_examples(
        originals, [visit, {**visit, "policy_action": "W"}], 42, weight_disagreement=True
    )
    assert counts["original_exposures_per_epoch"] == 12
    assert counts["dagger_distinct_prompts"] == 1
    assert counts["dagger_visited_rows"] == 2
    assert counts["dagger_disagreement_visits"] == 1
    assert counts["dagger_additional_disagreement_exposures"] == 2
    assert Counter(action for _, p, action in examples if p == prompt) == {"N": 3, "E": 3}


@pytest.mark.parametrize(("number", "beta"), [(1, 0.5), (2, 0.3), (3, 0.15), (4, 0.05)])
def test_fixed_loop_executes_registered_mixture_and_deadline(number, beta):
    case = next(case_candidates("train", 1))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])
    rows, _ = collect_visits([case], lambda obs: ["W"] * len(obs), "Bprime", number, 17)
    coins = random.Random(17)
    assert [row["expert_takeover"] for row in rows] == [coins.random() < beta for _ in rows]
    assert str(case["settings"]["deadline_step"] - 18) in rows[0]["messages"][-1]["content"]


def test_fixed_loop_restarts_training_but_collects_from_the_previous_round(tmp_path, monkeypatch):
    warm = tmp_path / "study/adapters/checkpoint-612"
    prior = tmp_path / "D/round-1/checkpoint"
    for path in (warm, prior):
        path.mkdir(parents=True)
        (path / "adapter_model.safetensors").write_bytes(path.name.encode())
    warm_hash = hash_file(warm / "adapter_model.safetensors")
    prior_hash = hash_file(prior / "adapter_model.safetensors")
    (prior.parent / "checkpoint-receipt.json").write_text(json.dumps({"adapter_sha256": prior_hash}))
    monkeypatch.setattr(delivery_dagger_data, "WARM_START_SHA256", warm_hash)
    assert parent_adapter(tmp_path / "study", tmp_path, "D", 2) == (prior, prior_hash)
    assert parent_adapter(tmp_path / "study", tmp_path, "D", 2, training=True) == (warm, warm_hash)
    (warm / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        parent_adapter(tmp_path / "study", tmp_path, "D", 2, training=True)
