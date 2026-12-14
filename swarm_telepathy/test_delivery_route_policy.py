"""Verify free decoding, MOVE-only controls, signed route errors and invalid termination."""

import pytest
import torch

from .delivery_data import case_candidates, grid_footprint
from .delivery_missions import rollout_missions
from .delivery_route_policy import RouteCache, route_choices, score_route, summarize_routes

_DIRECTIONS = ("N", "E", "S", "W", " N", " E", " S", " W")


class Tokenizer:
    pieces = ("", "PROMPT", "ROUTE:", "\nMOVE:", "\n", *_DIRECTIONS)
    eos_token_id = 0
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return [1]

    def encode(self, text, **kwargs):
        return [self.pieces.index(text)]

    def decode(self, tokens, **kwargs):
        return "".join(self.pieces[t] for t in tokens)


class GreedyModel:
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def generate(self, input_ids, attention_mask, generation_config, logits_processor):
        self.calls += 1
        assert generation_config.do_sample is False
        assert generation_config.max_new_tokens == 192
        tokens = [2, 10, 10, 3, 12, 4, 0]  # ROUTE: E E / MOVE: W, trailing newline, EOS.
        for token in tokens:
            logits = torch.zeros(input_ids.shape[0], 13)
            logits[:, 10] = 4
            logits[:, token] = 10
            old = logits.clone()
            logits = logits_processor[0](input_ids, logits)
            torch.testing.assert_close(old, logits)
            input_ids = torch.cat([input_ids, logits.argmax(-1, keepdim=True)], dim=-1)
        return input_ids


def _observation():
    rows = ["#########"] * 9
    rows[2] = "#....####"
    text = "Its registered destination cell is (2, 3). Carrier currently at (2, 1).\n"
    text += "\n".join(f"{r} {cells}" for r, cells in enumerate(rows))
    text += "\nOnly the inspected gate cell (2, 4) can change; measured surface height 0.03 m."
    return {"role": "carrier", "messages": [{"role": "user", "content": text}], "visited_cells": {(2, 1)}}


def test_generated_move_scores_use_the_actual_token_boundary_and_preserve_the_raw_reply(tmp_path):
    model, tok, obs = GreedyModel(), Tokenizer(), _observation()
    path = tmp_path / "replies.sqlite"
    cache = RouteCache(path, "checkpoint-1")
    (raw,) = route_choices(model, tok, [obs], cache=cache)
    cache.close()
    assert raw["route_valid"] and raw["route_excess"] == 0
    assert raw["action"] == "W" and not raw["move_consistent"]
    cache = RouteCache(path, "checkpoint-1")
    (masked,) = route_choices(model, tok, [obs], legal_mask=True, revisit_guard=True, cache=cache)
    cache.close()
    assert model.calls == 1
    assert masked["raw_move"] == "W" and masked["action"] == "E"
    assert masked["executed_move_consistent"] and not masked["move_consistent"]
    assert masked["route_reply"] == "ROUTE: E E\nMOVE: W\n"
    other = RouteCache(path, "checkpoint-2")
    route_choices(model, tok, [obs], cache=other)
    other.close()
    assert model.calls == 2


@pytest.mark.parametrize(
    ("reply", "truncated"),
    [
        ("ROUTE: E E\nMOVE: E\nextra", False),
        ("ROUTE: E E\nMOVE: E", True),
        ("MOVE: E", False),
        ("ROUTE: e\nMOVE: E", False),
    ],
)
def test_bad_free_reply_is_terminal_even_under_both_controllers(reply, truncated):
    case = next(case_candidates("development", 1))
    case["geometry_sha256"] = grid_footprint(case["map_row"]["prior"])
    raw = {"route_reply": reply, "route_truncated": truncated, "move_logits": {}}
    report = rollout_missions(
        [case],
        "development",
        lambda _, obs: [score_route(o, raw, legal_mask=True, revisit_guard=True) for o in obs],
        40,
        scripted_radio=True,
        legal_mask=True,
        revisit_guard=True,
    )
    (episode,) = report["episodes"]
    assert not episode["delivered"] and episode["reason"] == "invalid_action"
    summary = summarize_routes([episode])
    assert summary["invalid_rate"] == 1 and summary["replies"] == 1
    assert summary["truncated"] == int(truncated)
    assert summary["move_consistency_parsed"] is None


def test_signed_excess_does_not_make_an_illegal_or_incomplete_route_optimal():
    obs = _observation()
    for route, expected in (("W E", 0), ("E", -1), ("E W E E", 2)):
        row = score_route(
            obs, {"route_reply": f"ROUTE: {route}\nMOVE: E", "route_truncated": False, "move_logits": {}}
        )
        assert row["route_excess"] == expected
        assert row["route_valid"] == (expected == 2)
