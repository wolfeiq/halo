"""Test deterministic delivery evidence and dynamic split isolation."""

import json
from hashlib import sha256

import pytest

from .delivery_data import build_cases, build_package, build_prompt_index, prompt_key, verify_prompt_split
from .delivery_env import DeliveryEnv
from .delivery_evaluation import ACTION_CLASSES, score_decisions


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_dynamic_role_prompts_remain_in_their_registered_split():
    cases = build_cases({"train": 4, "development": 4, "test": 4})
    index = build_prompt_index(case for split in cases.values() for case in split)
    for split, group in cases.items():
        for case in group:
            probe = DeliveryEnv(case["map_row"], case["settings"])
            verify_prompt_split(probe.observe(), split, index)
            for bearing in probe.observe()["allowed_actions"]:
                explorer = DeliveryEnv(case["map_row"], case["settings"])
                explorer.step(bearing)
                verify_prompt_split(explorer.observe(), split, index)
                for station in explorer.observe()["allowed_actions"]:
                    carrier = DeliveryEnv(case["map_row"], case["settings"])
                    carrier.step(bearing)
                    carrier.step(station)
                    for _ in range(3):
                        verify_prompt_split(carrier.observe(), split, index)
                        carrier.step(case["complexity"]["open_first"])
                        if carrier.done:
                            break
            with pytest.raises(ValueError, match="not registered"):
                verify_prompt_split(probe.observe(), "test" if split != "test" else "train", index)


def test_package_exports_successful_expert_and_recovery_examples(tmp_path):
    counts = {"train": 8, "development": 4, "test": 4}
    manifest = build_package(tmp_path, counts)
    assert manifest["splits"] == counts
    for name, digest in manifest["sha256"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    traces = _rows(tmp_path / "expert_trace.jsonl")
    assert {row["split"] for row in traces} == {"train", "development"}
    assert not (tmp_path / "test_expert_trace.jsonl").exists()
    assert sum(row["transition"]["success"] for row in traces) == counts["train"] + counts["development"]
    recovery = _rows(tmp_path / "recovery_trace.jsonl")
    probes = {row["prompt_sha256"] for row in recovery if not row["sft_eligible"]}
    assert probes and all(row["transition"]["blocked"] for row in recovery if not row["sft_eligible"])
    assert sum(row["transition"]["success"] for row in recovery) == 6
    train, development = (
        {
            prompt_key(row["messages"][:-1]): row["messages"][-1]["content"]
            for row in _rows(tmp_path / f"sft_{split}.jsonl")
        }
        for split in ("train", "development")
    )
    for row in recovery:
        prompt = row["prompt_sha256"]
        if prompt in probes:
            # The shared first-move prompt teaches the expert's action, not the deliberate probe.
            assert (train if row["split"] == "train" else development)[prompt] != row["action"]
    assert train.keys().isdisjoint(development)
    assert not (tmp_path / "sft_test.jsonl").exists()
    score = json.loads((tmp_path / "baseline_scores.json").read_text())
    assert score["calibration_split"] == "development"
    assert score["policies"]["development"]["expert"]["deliveries"] == counts["development"]
    assert "test" not in score["policies"]
    panel = _rows(tmp_path / "dev_decisions.jsonl")
    assert len({row["decision_id"] for row in panel}) == len(panel)
    assert {row["split"] for row in panel} == {"development"}
    assert all(row["target_action"] in row["accepted_actions"] for row in panel)
    assert any(len(row["accepted_actions"]) > 1 for row in panel)
    assert any(row["context"] == "post-block" and "held position" in row["messages"][-1]["content"] for row in panel)

    predictions = [
        {
            "decision_id": row["decision_id"],
            "prompt_sha256": row["prompt_sha256"],
            "action": row["accepted_actions"][-1],
        }
        for row in panel
    ]
    assert score_decisions(panel, predictions, ACTION_CLASSES)["passed"]
