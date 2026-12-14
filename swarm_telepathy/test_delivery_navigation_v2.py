"""Pin controller legality to visible geometry and progress to completed moves."""

import pytest
import torch

from .delivery_data import case_candidates
from .delivery_env import DeliveryEnv
from .delivery_missions import rollout_missions
from .delivery_policy import MenuDistribution, controller_logps


def _carrier(case, version):
    env = DeliveryEnv(case["map_row"], case["settings"], prompt_version=version)
    radios = []
    for _ in range(2):
        radios.append(env.observe())
        env.step(env.reference_action())
    return radios, env


def test_mask_uses_only_displayed_map_and_gate_and_falls_back_on_empty_menu():
    rows = ["#########"] * 9
    rows[2] = "##...####"
    text = (
        "Its registered destination cell is (2, 4). Carrier currently at (2, 2).\n"
        + "\n".join(f"{r} {cells}" for r, cells in enumerate(rows))
        + "\nOnly the inspected gate cell (2, 3) can change. Post-pickup downward range 1.20 m; measured surface height 0.30 m."
    )
    law = MenuDistribution(
        tuple("NESW"), tuple((i, 5) for i in range(4)), tuple(torch.tensor([x, 0.0]) for x in (0, -2, -1, -3))
    )
    obs = {"role": "carrier", "messages": [{"content": text}], "oracle_shortest": "S", "closed_gate": True}
    logps, fallback = controller_logps(law, obs, legal_mask=True)
    assert logps.exp().tolist() == [0, 1, 0, 0] and not fallback
    obs["messages"][0]["content"] = text.replace("0.30 m", "0.31 m")
    logps, fallback = controller_logps(law, obs, legal_mask=True)
    assert torch.equal(logps, law.logps) and fallback


def test_d_renders_only_carrier_history_and_accepts_only_completed_visits():
    case = next(case_candidates("development", 1))
    base, env2 = _carrier(case, "v2")
    radio, env3 = _carrier(case, "v3")
    assert radio == base
    text = env3.observe()["messages"][-1]["content"]
    assert text.startswith(env2.observe()["messages"][-1]["content"] + "\nAdjacent: N: ")
    assert text.endswith(f"Visited this mission: {env3.cell}")
    start = env3.cell
    blocked = case["complexity"]["open_first"]
    assert env3.step(blocked)["blocked"]
    assert env3.observe()["messages"][-1]["content"].endswith(f"Visited this mission: {start}")
    remaining = env3.dispatched_distance
    env3.step(env3.reference_action())
    assert env3.dispatched_distance == remaining - 1
    assert env3.observe()["messages"][-1]["content"].endswith(f"Visited this mission: {start}, {env3.cell}")


def test_progress_revisit_and_repeat_refusal_classify_deadlines():
    case = next(case_candidates("development", 1))
    case["geometry_sha256"] = "geometry"
    case["settings"]["deadline_step"] = 46 + 30 * 4 + 8
    _, env = _carrier(case, "v2")
    forward = env.reference_action()
    back = {"E": "W", "N": "S", "S": "N", "W": "E"}[forward]
    blocked = case["complexity"]["open_first"]

    def score(actions):
        seq = iter(actions)
        return rollout_missions([case], "development", lambda role, batch: [next(seq)], 40, scripted_radio=True)[
            "summary"
        ]

    refused = score([blocked, blocked, forward, back, forward])
    assert refused["progress_rate"] == pytest.approx(1 / 5)
    assert refused["repeat_refusals"] == 1 and refused["revisits"] == 1
    assert refused["failure_classes"]["deadline_known_blocked"] == 1
    wandered = score([forward, back, forward, back, forward])
    assert wandered["failure_classes"]["deadline_revisits_no_blocks"] == 1
    assert wandered["revisits"] == 3


def test_invalid_carrier_command_ends_episode_without_counting_a_move():
    case = next(case_candidates("development", 1))
    case["geometry_sha256"] = "geometry"
    result = rollout_missions([case], "development", lambda role, batch: ["invalid"], 40, scripted_radio=True)
    episode = result["episodes"][0]
    assert episode["reason"] == "invalid_action"
    assert episode["carrier_attempts"] == 0 and episode["progress_rate"] is None
    assert result["summary"]["failure_classes"]["other"] == 1
