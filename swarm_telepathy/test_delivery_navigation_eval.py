"""Regressions for visible block classification and fixed development replay."""

import pytest

from .delivery_data import accepted_carrier_moves, build_prompt_index, case_candidates, known_blocked_reason
from .delivery_missions import rollout_missions
from .delivery_navigation_eval import replay_navigation


def test_tied_shortest_moves_and_gate_threshold_come_from_visible_measurement():
    rows = ["#########"] + ["#.......#"] * 7 + ["#########"]
    grid = "\n".join(f"{r} {cells}" for r, cells in enumerate(rows))
    text = (
        "Its registered destination cell is (1, 3). Carrier currently at (2, 2).\n"
        f"{grid}\nOnly the inspected gate cell (1, 2) can change. Post-pickup downward "
        "range 1.20 m; measured surface height 0.30 m."
    )
    obs = {"messages": [{"role": "user", "content": text}]}
    assert set(accepted_carrier_moves(obs)) == {"N", "E"}
    assert known_blocked_reason(obs, "N") is None
    obs["messages"][0]["content"] = text.replace("0.30 m", "0.31 m")
    assert accepted_carrier_moves(obs) == ("E",)
    assert known_blocked_reason(obs, "N") == "closed_gate"
    obs["messages"][0]["content"] = text.replace("currently at (2, 2)", "currently at (2, 1)")
    assert known_blocked_reason(obs, "W") == "wall"


def test_replay_preserves_same_pre_action_states_with_memory_and_rejects_stale_prompts():
    case = next(case_candidates("development", 1))
    case["geometry_sha256"] = "geometry"
    blocked = case["complexity"]["open_first"]
    cases = [case]
    index = build_prompt_index(cases)
    report = rollout_missions(
        cases, "development", lambda role, batch: [blocked] * len(batch), 4, index, scripted_radio=True
    )
    old = replay_navigation(cases, report)
    new = replay_navigation(cases, report, panel_version="v2")
    assert len(old) == len(new) == 2
    assert [r["decision_id"] for r in new] == [r["decision_id"] for r in old]
    assert [r["accepted_actions"] for r in new] == [r["accepted_actions"] for r in old]
    assert new[1]["messages"] != old[1]["messages"]
    assert report["summary"]["known_blocked_by_reason"] == {"closed_gate": 2}
    assert report["summary"]["known_blocked_rate"] == 1
    assert report["episodes"][0]["decisions"][2]["known_blocked_reason"] == "closed_gate"
    report["episodes"][0]["decisions"][3]["prompt_sha256"] = "bad"
    with pytest.raises(ValueError, match="Archived prompt"):
        replay_navigation(cases, report)
