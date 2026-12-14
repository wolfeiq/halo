"""Potential shaping, KL retry and eligibility regressions for the conditional carrier specialist."""

import pytest
import torch

from swarm_telepathy.delivery_potential import bounded_carrier_update, resolve_kl_coefficient, score_potential_attempt
from swarm_telepathy.delivery_potential_grpo import verify_entry
from swarm_telepathy.test_delivery_env import scenario


@pytest.mark.parametrize("succeed", [True, False])
def test_distance_shaping_telescopes_to_start_distance_with_absorbing_terminal(succeed):
    env = scenario(changed=True, move_budget=36 if succeed else 1)
    env.step(env.reference_action())
    env.step(env.reference_action())
    start = env.dispatched_distance
    total = 0.0
    while not env.done:
        before = env.dispatched_distance
        obs = env.observe()
        move = env.reference_action() if succeed else "N"
        transition = env.step(move)
        scored = score_potential_attempt(obs, move, transition, before, env.dispatched_distance)
        total += scored["reward"]
        if not env.done:
            assert scored["reward"] == 1
    assert scored["potential_after"] == 0
    assert total == start + (1 if succeed else -1.5)


def test_failed_kl_step_rolls_back_moments_and_weights_before_retry():
    param = torch.nn.Parameter(torch.tensor([0.0]))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    initial = []

    def objective():
        initial.append((param.item(), len(optimizer.state)))
        optimizer.zero_grad()
        (-param).backward()
        optimizer.step()
        # Deliberately sensitive synthetic diagnostic so full and half steps overshoot.
        return {"roles": {"carrier": {"post_full_menu_kl": param.item() ** 2 * 8}}}, {}

    result, _ = bounded_carrier_update(optimizer, objective, 0.1)
    assert len(result["kl_trials"]) == 3
    assert initial == [(0.0, 0)] * 3
    assert param.item() == pytest.approx(0.025)
    assert optimizer.state[param]["step"].item() == 1


def test_kl_exhaustion_preserves_restartable_state_and_raises():
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=0.2)

    def objective():
        param.grad = torch.ones_like(param)
        optimizer.step()
        return {"roles": {"carrier": {"post_full_menu_kl": 0.011}}}, {}

    with pytest.raises(RuntimeError, match="No candidate"):
        bounded_carrier_update(optimizer, objective, 0.2, retries=1)
    assert param.item() == 1.0 and not optimizer.state
    assert optimizer.param_groups[0]["lr"] == 0.2


def test_kl_scheduling_and_stage_eligibility():
    assert resolve_kl_coefficient(0.02, 0.009) == 0.04
    assert resolve_kl_coefficient(0.02, 0.001) == 0.01
    entry = {
        "correct": {"missions": 32, "deliveries": 25},
        "role_scores": {role: {"balanced_accuracy": 1} for role in ("scout", "explorer")},
        "policy_identity": {"adapters": {"shared": {"adapter_model.safetensors": "example"}}},
        "protocol": "v3",
        "legal_mask": False,
    }
    verify_entry(entry, "example", "v3")
    for changed in ({"legal_mask": True}, {"correct": {"missions": 32, "deliveries": 26}}):
        with pytest.raises(ValueError):
            verify_entry({**entry, **changed}, "example", "v3")
