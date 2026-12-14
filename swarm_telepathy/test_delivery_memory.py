"""Verify conversion of expert and recovery demonstrations from the training case history."""

import pytest

from .delivery_data import build_memory_demonstrations, case_candidates, case_footprints
from .delivery_env import DeliveryEnv


def test_replay_preserves_demonstration_order_and_rejects_mislabeled_rows():
    case = next(case_candidates("train", 1))
    case["geometry_sha256"] = case_footprints(case)[0]
    assert case["settings"]["changed"]
    original = []
    for recovery in (False, True):
        env = DeliveryEnv(case["map_row"], case["settings"])
        while not env.done:
            prompt = env.observe()["messages"]
            probe = recovery and env.role == "carrier" and env.moves == 0
            action = case["complexity"]["open_first"] if probe else env.reference_action()
            result = env.step(action)
            row = {"messages": [*prompt, {"role": "assistant", "content": action}]}
            if probe:
                assert result["blocked"]
            elif row not in original:
                original.append(row)
    original.reverse()
    converted = build_memory_demonstrations([case], original)
    assert len(converted) == len(original)
    for before, after in zip(original, converted, strict=True):
        assert before["messages"][-1] == after["messages"][-1]
        previous = before["messages"][-2]["content"]
        updated = after["messages"][-2]["content"]
        if "Explorer's active receiving station" in previous:
            assert updated.startswith(previous + "\nMoves already refused from your current cell:")
        else:
            assert before == after
        if "blocked; held position" in previous:
            refused = case["complexity"]["open_first"]
            assert f"Moves already refused from your current cell: {refused}." in updated
    original[0]["messages"][-1] = {"role": "assistant", "content": "INVALID"}
    with pytest.raises(ValueError, match="differs from"):
        build_memory_demonstrations([case], original)
    with pytest.raises(ValueError, match="training cases"):
        build_memory_demonstrations([{**case, "split": "development"}], original)
