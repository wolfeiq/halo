"""Verify mission-level selection, split guards and failure timing."""

import json
import sys

import pytest

from .delivery_data import build_cases
from .delivery_mission_eval import _rollout, main


def test_scripted_reference_reaches_every_goal_and_horizon_failures_receive_deadline_cost():
    cases = build_cases({"train": 1, "development": 4, "test": 1})["development"]
    full = _rollout(cases, "development", None, 40)
    assert full["summary"]["deliveries"] == len(cases)
    assert all(r["capped_ticks"] == 106 + 30 * r["carrier_attempts"] for r in full["episodes"])
    short = _rollout(cases, "development", None, 1)
    assert short["summary"]["failure_counts"] == {"turn_horizon": 4}
    assert short["summary"]["mean_successful_elapsed_ticks"] is None
    assert all(r["terminal_tick"] == r["start_tick"] and r["capped_ticks"] > 0 for r in short["episodes"])
    with pytest.raises(ValueError, match="development"):
        _rollout([{**cases[0], "split": "test"}], "development", None, 40)


def test_locked_roster_refuses_changed_cases_before_blind_dispatch(tmp_path, monkeypatch):
    cases = build_cases({"train": 1, "development": 1, "test": 1})["test"]
    source = tmp_path / "cases.jsonl"
    source.write_text(json.dumps(cases[0]) + "\n")
    args = [
        "--cases",
        str(source),
        "--split",
        "test",
        "--profiles",
        "scripted",
        "--output",
        str(tmp_path / "results"),
        "--lock",
        str(tmp_path / "lock.json"),
    ]
    monkeypatch.setattr(sys, "argv", ["eval", "lock", *args])
    main()
    source.write_text(source.read_text() + "\n")
    monkeypatch.setattr(sys, "argv", ["eval", "run", *args])
    with pytest.raises(ValueError, match="differs"):
        main()
    assert not (tmp_path / "results").exists()
