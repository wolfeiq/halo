"""Verify the sampled route, selected MOVE token and actual continuation share one causal prefix."""

import torch

from .delivery_step_rollout import MoveSample
from .delivery_step_routes import sample_route_moves
from .test_delivery_route_policy import Tokenizer


class RouteTokenizer(Tokenizer):
    def batch_decode(self, batch, **kwargs):
        return [self.decode(row.tolist(), **kwargs) for row in batch]


class RouteModel:
    device = "cpu"

    def __init__(self, *, bad_tail=False):
        self.bad_tail = bad_tail

    def generate(self, input_ids, attention_mask, generation_config, stopping_criteria):
        assert generation_config.do_sample and generation_config.top_k == 0 and generation_config.top_p == 1
        if stopping_criteria:
            for t in [2, 10, 3]:  # ROUTE: E / MOVE:
                input_ids = torch.cat([input_ids, torch.full((input_ids.shape[0], 1), t)], dim=1)
                stop = stopping_criteria[0](input_ids, None)
            assert stop.all()
            return input_ids
        assert input_ids.tolist() == [[1, 2, 10, 3, 12]]  # The continuation sees the sampled W exactly once.
        return torch.cat([input_ids, torch.tensor([[2, 0]] if self.bad_tail else [[4, 0]])], dim=1)


class RoutePolicy:
    def __init__(self, bad_tail=False):
        self.tokenizer = RouteTokenizer()
        self.model = RouteModel(bad_tail=bad_tail)

    def check_time(self):
        pass

    def laws(self, menus):
        assert len(menus) == 1 and menus[0].prompt == (1, 2, 10, 3)
        return [torch.tensor([-10.0, -10.0, -10.0, 0.0]).log_softmax(0)]

    def sample_move(self, menu, law, count):
        assert count == 1 and menu.tokens[3][0] == 12
        return [MoveSample("W", menu, tuple(law.tolist()))]


def test_actual_conditional_move_and_optional_newline_are_preserved():
    (sample,) = sample_route_moves(RoutePolicy(), [{"messages": []}])
    assert sample.action == "W" and sample.reply == "ROUTE: E\nMOVE: W\n"
    assert sample.route_event()["move_prefix_tokens"] == (2, 10, 3)
    assert sample.route_event()["reply"] == sample.reply


def test_malformed_actual_continuation_is_an_invalid_reply():
    (sample,) = sample_route_moves(RoutePolicy(bad_tail=True), [{"messages": []}])
    assert sample.action == "INVALID_ROUTE" and sample.menu is None
    assert sample.reply == "ROUTE: E\nMOVE: WROUTE:"
