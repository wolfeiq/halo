"""Verify matched training seeds, unprivileged prompts, canonical targets and invalid proposals."""

from collections import Counter

import pytest

from .delivery_dagger_data import collect_visits, round_seed, training_examples
from .delivery_data import case_candidates, grid_footprint
from .delivery_evaluation import ACTION_CLASSES, prompt_sha256
from .delivery_map import render_grid
from .delivery_policy import prepare_menus
from .delivery_route_training import ROUTE_INSTRUCTION, canonical_route_target, route_label_row, route_observation
from .test_delivery_policy import CharacterTokenizer


def _observation(current=(2, 2), dock=(1, 3), height=0.1):
    grid = ["#########", "#...#####", "#...#####", "#...#####", *(["#########"] * 5)]
    content = (
        f"Carrier currently at {current}; registered destination cell is {dock}.\n"
        f"Only the inspected gate cell (1, 2) has measured surface height {height} m.\n" + render_grid(grid)
    )
    return {"role": "carrier", "messages": [{"role": "user", "content": content}]}


def test_only_format_reaches_prompt_and_alternative_targets_use_the_post_gate_map():
    obs = _observation(dock=(1, 3), current=(3, 1))
    prompt = route_observation(obs)["messages"]
    assert prompt == [{**obs["messages"][0], "content": obs["messages"][0]["content"] + "\n" + ROUTE_INSTRUCTION}]
    assert canonical_route_target(prompt, "N") == "ROUTE: N N E E\nMOVE: N"
    assert canonical_route_target(prompt, "E") == "ROUTE: E N N E\nMOVE: E"
    closed = _observation(height=0.95)
    assert canonical_route_target(closed["messages"], "E") == "ROUTE: E N\nMOVE: E"
    with pytest.raises(ValueError, match="shortest"):
        canonical_route_target(closed["messages"], "N")


def test_plan_balancing_replays_radio_bytes_and_doubles_invalid_tied_targets():
    cells = {"N": (3, 2), "E": (2, 1), "S": (1, 2), "W": (2, 3)}
    originals = []
    for role, actions in ACTION_CLASSES.items():
        for action in actions:
            messages = (
                _observation(current=cells[action], dock=(2, 2))["messages"]
                if role == "carrier"
                else [{"role": "user", "content": action}]
            )
            originals.append({"messages": [*messages, {"role": "assistant", "content": action}]})
    obs = route_observation(_observation())
    visit = {
        **obs,
        "split": "train",
        "prompt_sha256": prompt_sha256(obs["messages"]),
        "policy_action": "INVALID_ROUTE",
        "route_decision": {"route_parsed": False},
        "accepted_actions": ["N", "E"],
    }
    rows, counts = training_examples(originals, [visit], 42, plan=True, weight_disagreement=True)
    control, _ = training_examples(originals, [], 42)
    assert sorted((r, str(p), a) for r, p, a in rows if r != "carrier") == sorted(
        (r, str(p), a) for r, p, a in control if r != "carrier"
    )
    assert Counter(a for _, p, a in rows if p == obs["messages"]) == {
        "ROUTE: N E\nMOVE: N": 2,
        "ROUTE: E N\nMOVE: E": 2,
    }
    assert counts["dagger_disagreement_visits"] == 1


def test_unparsed_generated_text_is_audited_and_terminates_without_a_takeover():
    case = next(case_candidates("train", 1))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])

    def choose(observations):
        assert all(obs["messages"][-1]["content"].endswith(ROUTE_INSTRUCTION) for obs in observations)
        return [{"action": "INVALID_ROUTE", "route_parsed": False, "route_reply": "W"} for _ in observations]

    rows, episodes = collect_visits([case], choose, "P-s1", 1, 1)
    assert [r["expert_takeover"] for r in rows] == [True, False]
    assert all(r["route_decision"]["route_reply"] == "W" and r["policy_action"] == "INVALID_ROUTE" for r in rows)
    assert rows[0]["event"]["action"] == rows[0]["reference_action"]
    assert rows[1]["event"]["action"] == "INVALID_ROUTE" and episodes[0]["reason"] == "invalid_action"


def test_full_assistant_only_route_loss_keeps_eos_and_rejects_truncation():
    tokenizer = CharacterTokenizer()
    reply = "ROUTE: N E\nMOVE: N"
    menu = prepare_menus(tokenizer, [{"messages": [7], "allowed_actions": [reply]}])[0]
    row = route_label_row(menu, 80)
    assert row["labels"] == [-100] * 7 + tokenizer.encode(reply) + [tokenizer.eos_token_id]
    assert row["input_ids"][7:] == row["labels"][7:]
    with pytest.raises(ValueError, match="exceeds"):
        route_label_row(menu, 12)


def test_paired_arms_share_only_their_own_training_seed():
    for index, seed in enumerate((81072026, 81082026, 81092026), start=1):
        assert round_seed(f"P-s{index}", 1) == round_seed(f"C-s{index}", 1) == seed
