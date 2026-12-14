"""Test empirical timing, matched splits and the expert receipts for the carrier loop study."""

from collections import Counter

import pytest

from . import delivery_loop_layouts as layouts
from .delivery_confirmation_layouts import reference_budget
from .delivery_data import build_cases
from .delivery_navigation_layouts import extend_layout_inventory, verify_layouts
from .delivery_procedural import build_procedural_exclusions
from .evaluate import hash_file
from .mission_data import read_jsonl, write_jsonl


def test_empirical_schedule_preserves_multiplicity_and_tight_prefix():
    schedule = layouts.slack_schedule(4, 12, [68, 68, 140, 271], 4)
    assert schedule[:4] == [("tight", 54)] * 4
    assert Counter(schedule[4:]) == {("dev", 68): 6, ("dev", 140): 3, ("dev", 271): 3}
    assert schedule == layouts.slack_schedule(4, 12, [68, 68, 140, 271], 4)
    assert schedule != layouts.slack_schedule(4, 12, [68, 68, 140, 271], 5)
    with pytest.raises(ValueError, match="multiple"):
        layouts.slack_schedule(4, 3, [1, 2], 1)


def test_build_replays_both_timing_profiles_and_excludes_prior_training(tmp_path, monkeypatch):
    cases = build_cases({"train": 1, "development": 4, "test": 1})
    prior = build_procedural_exclusions(case for group in cases.values() for case in group)
    development = tmp_path / "development.jsonl"
    write_jsonl(development, cases["development"])
    monkeypatch.setattr(layouts, "DEV_SHA256", hash_file(development))
    monkeypatch.setattr(layouts, "_historical_inventory", lambda v2, v3: prior)
    monkeypatch.setattr(
        layouts, "ROSTERS", (("S4", "selection", 340, 4, 4, 2), ("train-s1", "train", 341, 4, 0, None))
    )
    out = tmp_path / "out"
    layouts.build_loop_rosters(None, None, development, out)
    selection, training = (read_jsonl(out / f"{n}.jsonl") for n in ("S4", "train-s1"))
    verify_layouts(training, extend_layout_inventory(prior, selection), count=4)
    assert all(c["split"] == "train" and c["split_slot"] == "train-s1" for c in training)
    assert all(c["split"] == "selection" and c["split_slot"] == "S4" for c in selection)
    for half, profile in ((selection[:4], "tight"), (selection[4:], "dev")):
        assert all(c["slack_profile"] == profile for c in half)
        assert sum(c["settings"]["changed"] for c in half) == 2

    def replay(cases):
        return sorted(reference_budget(c, deadline_buffer_ticks=18)["slack_ticks"] for c in cases)

    assert replay(training + selection[:4]) == [54] * 8
    assert replay(selection[4:]) == replay(cases["development"])
