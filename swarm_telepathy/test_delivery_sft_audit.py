"""Guard the causal offset and full-vocabulary decision loss when SFT also supervises the header."""

from types import SimpleNamespace

import pytest
import torch

from .delivery_sft_audit import _losses


class KnownLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, *, input_ids, logits_to_keep, **kwargs):
        logits = torch.zeros(*input_ids.shape, 7)
        logits.scatter_(2, ((input_ids + 1) % 7).unsqueeze(-1), 3.0)
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


def test_decision_loss_ignores_header_and_uses_preceding_logit_at_each_batch_offset():
    first = (
        [0, 0, 1, 3, 4],
        [-100, 0, 1, 3, 4],
        {
            "supervised_positions": [1, 2, 3, 4],
            "prefix_and_action_match": True,
            "decision_position": 3,
            "entire_action_supervised": True,
            "expected_action_ids": [3],
        },
    )
    second = (
        [3, 4, 0],
        [-100, 4, -100],
        {
            "supervised_positions": [1],
            "prefix_and_action_match": True,
            "decision_position": 1,
            "entire_action_supervised": True,
            "expected_action_ids": [4],
        },
    )
    _losses(KnownLogits(), SimpleNamespace(pad_token_id=6), [first, second])
    log_z = torch.tensor([3.0, 0, 0, 0, 0, 0, 0]).logsumexp(0).item()
    assert first[2]["decision_full_vocab_nll"] == pytest.approx(log_z)
    assert first[2]["decision_full_vocab_argmax"] == 2
    assert second[2]["decision_full_vocab_nll"] == pytest.approx(log_z - 3)
    assert second[2]["decision_full_vocab_argmax"] == 4
