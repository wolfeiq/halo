"""Verify the closed-gate arm's displayed occupancy and matched training conditions."""

import random

import pytest

from .delivery_dagger_data import collect_visits, round_seed
from .delivery_data import accepted_carrier_moves, case_candidates, grid_footprint
from .delivery_env import DeliveryEnv
from .delivery_map import POST_PICKUP_MAP_LABEL, displayed_gate, displayed_grid, post_pickup_grid


@pytest.mark.parametrize(("height", "cell"), [(0.30, "."), (0.31, "#")])
def test_post_pickup_grid_uses_displayed_map_and_report_only(height, cell):
    rows = ["#########"] * 9
    rows[3] = "##...#..#"
    text = "\n".join(f"{r} {row}" for r, row in enumerate(rows))
    text += f"\nOnly the inspected gate cell (3, 3) can change; measured surface height {height:.2f} m."
    observation = {"messages": [{"content": text}], "oracle_grid": (), "gate_is_closed": cell == "."}
    updated = post_pickup_grid(observation)
    assert updated[3] == "##." + cell + ".#..#"
    assert updated[:3] + updated[4:] == tuple(rows[:3] + rows[4:])


@pytest.mark.parametrize("closed", [False, True])
def test_e_keeps_radio_and_carrier_history_exact_and_adds_only_indexed_grid(closed):
    case = next(case_candidates("train", 1))
    settings = {**case["settings"], "changed": closed}
    envs = [DeliveryEnv(case["map_row"], settings, prompt_version=v) for v in ("v3", "v4")]
    for _ in range(2):
        assert envs[0].observe() == envs[1].observe()
        action = envs[0].reference_action()
        for env in envs:
            env.step(action)
    for _ in range(3):
        original, overlay = (env.observe() for env in envs)
        prefix, block = overlay["messages"][-1]["content"].split(POST_PICKUP_MAP_LABEL)
        assert original["messages"][-1]["content"] == prefix
        header, *indexed_rows = block.splitlines()
        assert header == "  012345678"
        rows = list(displayed_grid(original))
        (r, c), height = displayed_gate(original)
        assert (height > 0.30) == closed
        rows[r] = rows[r][:c] + ("#" if closed else ".") + rows[r][c + 1 :]
        assert indexed_rows == [f"{i} {row}" for i, row in enumerate(rows)]
        assert displayed_grid(overlay) == displayed_grid(original)
        assert accepted_carrier_moves(overlay) == accepted_carrier_moves(original)
        for env in envs:
            env.step("S")


def test_matched_gate_mix_arms_and_seed_replication_use_their_registered_coin_sequences():
    case = next(case_candidates("train", 1))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])
    for arm, seed in (("D", 39588), ("Ds2", 71062026), ("Dg", 39588), ("E", 39588)):
        assert round_seed(arm, 1) == seed
        visits, _ = collect_visits([case], lambda batch: ["S"] * len(batch), arm, 1, seed)
        coins = random.Random(seed)
        assert [v["expert_takeover"] for v in visits] == [coins.random() < 0.5 for _ in visits]
    assert round_seed("E", 2) == 39589
