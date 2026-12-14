"""Numerical parity and pre-step drift regressions for masked delivery scoring."""

from types import SimpleNamespace

import pytest
import torch

from swarm_telepathy.delivery_online import Episode, Turn, optimize
from swarm_telepathy.delivery_policy import FixedMenuScoring, prepare_menus, score_menus


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        return [2] * messages[0]

    def encode(self, action, **kwargs):
        return [ord(c) - ord("A") + 3 for c in action]

    def decode(self, tokens, **kwargs):
        return "".join(chr(token - 3 + ord("A")) for token in tokens)


class ShapeSensitiveModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.03))
        self.shapes = []

    def set_adapter(self, adapter):
        pass

    def forward(self, input_ids, attention_mask, position_ids, *, use_cache, logits_to_keep):
        self.shapes.append(tuple(input_ids.shape))
        assert not bool(attention_mask[:, 0].any())
        assert not use_cache and logits_to_keep == 1
        force_shape_dependency = input_ids.shape[0] + input_ids.shape[1]
        factors = torch.arange(8).view(1, 1, 8)
        logits = factors * self.weight * force_shape_dependency
        return SimpleNamespace(logits=logits.expand(len(input_ids), 1, -1))


def test_prepared_menu_replays_exactly_across_grouping_and_batch_remainders():
    model = ShapeSensitiveModel()
    tok = CharacterTokenizer()
    settings = FixedMenuScoring(0.8, 3, 4)
    observations = [{"messages": [length], "allowed_actions": ["A", "AB", "C"]} for length in (4, 2, 8, 4, 11)]
    prepared = prepare_menus(tok, observations)
    with torch.no_grad():
        rollout = score_menus(model, prepared, settings)
    permutation = [3, 1, 2, 4, 0]
    for index in permutation:
        (replay,) = score_menus(model, [prepared[index]], settings)
        for old, new in zip(rollout[index].token_logps, replay.token_logps, strict=True):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        torch.testing.assert_close(replay.logps.exp().sum(), torch.tensor(1.0))
        assert replay.logps.requires_grad
    assert set(model.shapes) == {(3, 4), (3, 8), (3, 12), (3, 16)}


def test_unchosen_legal_token_drift_aborts_before_optimizer_step():
    model = ShapeSensitiveModel()
    settings = FixedMenuScoring(1.0, 3)
    observation = {"messages": [3], "allowed_actions": ["A", "AB", "C"]}
    (prepared,) = prepare_menus(CharacterTokenizer(), [observation])
    with torch.no_grad():
        (behavior,) = score_menus(model, [prepared], settings)
    paths = [path.clone() for path in behavior.token_logps]
    paths[1][1] += 0.01
    turn = Turn(
        "carrier",
        observation,
        2,
        behavior.token_logps[2],
        behavior.logps.tolist(),
        behavior.logps,
        "C",
        {"reward": 0.0},
        behavior.tokens[2],
        prepared,
        settings,
        tuple(paths),
    )
    episode = Episode("geometry", 0, 0, SimpleNamespace(success=False), turns=[turn])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    original = model.weight.detach().clone()
    config = {
        "role": "carrier",
        "train_roles": ["carrier"],
        "temperature": 1.0,
        "forward_batch_size": 3,
        "optimization_batch_size": 1,
        "behavior_logp_tolerance": 1e-4,
        "clip_epsilon": 0.2,
        "beta": 0.02,
    }
    with pytest.raises(RuntimeError, match="optimizer not stepped"):
        optimize(model, CharacterTokenizer(), optimizer, [episode], config)
    torch.testing.assert_close(model.weight, original, atol=0, rtol=0)
    assert not optimizer.state
