"""Verify focal reward paths, independent terminal branches, and bounded MOVE-only policy updates."""

import time
from types import SimpleNamespace

import pytest
import torch

from . import delivery_step_rl, delivery_step_rollout
from .delivery_policy import FixedMenuScoring, PreparedMenu
from .delivery_step_policy import optimize_states
from .delivery_step_rollout import FocalState, MoveSample, collect_focal_states, suffix_return
from .test_delivery_env import scenario


def test_physical_potential_telescopes_across_a_two_move_loop_and_failures():
    env = scenario()
    env.step(env.reference_action())
    env.step(env.reference_action())
    before = env.dispatched_distance
    env.step("W")
    mid = env.dispatched_distance
    env.step("E")
    after = env.dispatched_distance
    assert mid != before and after == before
    outward = suffix_return(before, mid, False, 1)
    back = suffix_return(mid, after, False, 1)
    assert outward + back == pytest.approx(-0.04)
    assert (outward + 0.02) + (back + 0.02) == pytest.approx(0.0)
    assert suffix_return(5, 3, False, 4) == pytest.approx(1.92)
    assert suffix_return(5, 0, True, 5) == pytest.approx(5.9)


def test_all_visited_states_branch_and_duplicate_first_moves_keep_their_own_suffix(monkeypatch):
    env = scenario(move_budget=3)
    monkeypatch.setattr(delivery_step_rollout, "DeliveryEnv", lambda *args, **kw: env)
    case = {"case_id": "sample", "geometry_sha256": "geometry", "map_row": {}, "settings": {}}

    def draw(envs, k):
        return [
            [MoveSample("N" if k == 8 or index % 2 == 0 else "S", None, ()) for _ in range(k)]
            for index in range(len(envs))
        ]

    states = collect_focal_states([case], draw)
    assert [s.index for s in states] == [1, 2, 3]
    assert all(len(s.branches) == 8 for s in states)
    assert all(s.samples[0].action == "N" for s in states)
    assert states[0].branches[0]["reason"] == "delivered"
    assert states[0].branches[1]["reason"] == "move_budget"
    assert states[0].branches[0]["return_value"] > states[0].branches[1]["return_value"]
    assert [t["actions"] for t in states[0].branches] == [["N", "N", "N"], ["N", "S", "S"]] * 4
    assert all(t["reason"] is not None for s in states for t in s.branches)


class ScalarPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.carrier = torch.nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 0.0]))
        self.anchor = torch.zeros(4)
        self.active = None
        self.settings = FixedMenuScoring(1.0, 4)

    @property
    def model(self):
        return self

    def set_adapter(self, adapter):
        self.active = adapter

    def laws(self, menus):
        logits = self.carrier if self.active == "carrier" else self.anchor
        return [logits.log_softmax(0) for _ in menus]


def test_clipped_optimizer_rewards_focal_move_and_rolls_back_until_anchor_kl_meets_cap():
    policy = ScalarPolicy()
    old = tuple(policy.anchor.log_softmax(0).tolist())
    menu = PreparedMenu(tuple("NESW"), (21,), ((1, 5), (2, 5), (3, 5), (4, 5)), 0)
    state = FocalState(
        "c",
        "g",
        1,
        4,
        [MoveSample(move, menu, old) for move in "NESWNESW"],
        [{"return_value": value} for value in (3.0, -1.0, -1.0, -1.0) * 2],
    )
    optimizer = torch.optim.SGD([policy.carrier], lr=1.0)
    result = optimize_states(policy, optimizer, [state], 1.0, 0.02)
    assert result["identical_returns_fraction"] == 0
    assert result["valid_move_tokens"] == 8
    assert result["mean_absolute_advantage"] == pytest.approx(1.5)
    assert 0 < result["post_full_menu_kl"] <= 0.01 and len(result["kl_trials"]) > 1
    assert policy.carrier.argmax().item() == 0 and torch.equal(policy.anchor, torch.zeros(4))


def test_unparseable_plans_have_no_move_to_differentiate():
    policy = SimpleNamespace()
    states = [FocalState("c", "g", 1, 2, [MoveSample("INVALID_ROUTE", None, ())] * 8, [{"return_value": -0.02}] * 8)]
    metrics = optimize_states(policy, None, states, 0.1, 0.02)
    assert not metrics["optimizer_step_applied"] and metrics["valid_move_tokens"] == 0
    assert metrics["identical_returns_fraction"] == 1 and metrics["mean_absolute_advantage"] == 0


def test_changed_behavior_distribution_fails_before_optimizer_writes():
    policy = ScalarPolicy()
    old = tuple((policy.anchor + torch.tensor([1.0, 0.0, 0.0, 0.0])).log_softmax(0).tolist())
    menu = PreparedMenu(tuple("NESW"), (21,), ((1, 5), (2, 5), (3, 5), (4, 5)), 0)
    state = FocalState("c", "g", 1, 1, [MoveSample("N", menu, old)] * 8, [{"return_value": 1}] * 8)
    optimizer = torch.optim.SGD([policy.carrier], lr=0.1)
    with pytest.raises(ValueError, match="Unchanged focal MOVE behavior"):
        optimize_states(policy, optimizer, [state], 0.1, 0.02)
    assert torch.equal(policy.carrier, torch.zeros(4))


def test_nonfinite_post_update_kl_restores_optimizer(monkeypatch):
    policy = ScalarPolicy()
    old = tuple(policy.anchor.log_softmax(0).tolist())
    menu = PreparedMenu(tuple("NESW"), (21,), ((1, 5), (2, 5), (3, 5), (4, 5)), 0)
    state = FocalState(
        "c",
        "g",
        1,
        1,
        [MoveSample(move, menu, old) for move in "NESWNESW"],
        [{"return_value": v} for v in (1, 0, 0, 0) * 2],
    )
    optimizer = torch.optim.SGD([policy.carrier], lr=0.1)
    laws = policy.laws

    def poison_post_step(menus):
        result = laws(menus)
        if not torch.is_grad_enabled() and policy.carrier.detach().abs().max().item() > 0:
            return [torch.full_like(row, float("nan")) for row in result]
        return result

    monkeypatch.setattr(policy, "laws", poison_post_step)
    with pytest.raises(ValueError, match="Nonfinite anchor KL"):
        optimize_states(policy, optimizer, [state], 0.1, 0.02)
    assert torch.equal(policy.carrier, torch.zeros(4))


def test_resumed_budget_charges_prior_gpu_work_without_charging_time_between_attempts(tmp_path, monkeypatch):
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"fixture")
    sha = delivery_step_rl.digest(weights)
    cfg = SimpleNamespace(
        output=tmp_path / "run",
        anchor=tmp_path,
        anchor_sha256=sha,
        protocol=weights,
        protocol_sha256=sha,
        seed_number=1,
        map_format="F0",
        route_plan=False,
        selection=weights,
        anchor_score=weights,
        started_epoch=time.time() - 10000,
        budget_seconds=5400,
        durability_dir=None,
    )

    def anchor(*args):
        return {"update": 0, "deliveries": 10, "adapter_path": str(tmp_path), "adapter_sha256": sha}

    monkeypatch.setattr(delivery_step_rl, "_selection_point", anchor)
    first = delivery_step_rl.run(cfg)
    assert first["elapsed_seconds"] >= 10000
    (cfg.output / "selected.json").unlink()
    cfg.started_epoch = time.time() - 120

    def interrupt(*args):
        raise delivery_step_rl.BudgetExpired

    monkeypatch.setattr(delivery_step_rl, "resolve_pinned_snapshot", interrupt)
    recovered = delivery_step_rl.run(cfg)
    assert 120 <= recovered["elapsed_seconds"] < 125 and recovered["completed_updates"] == 0
