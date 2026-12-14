"""Credit and curriculum regressions for the online delivery trainer."""

import json
from types import SimpleNamespace

import pytest
import torch

from swarm_telepathy import delivery_online as online
from swarm_telepathy.delivery_online import (
    Episode,
    advantages,
    resolve_next_difficulty,
    terminal_contrast,
    turn_credit,
)
from swarm_telepathy.test_delivery_env import scenario


def test_dense_carrier_penalties_and_terminal_reward_follow_observable_gate():
    env = scenario(changed=True)
    env.step(env.reference_action())
    env.step(env.reference_action())
    obs = env.observe()
    blocked = env.step("N")
    reward = online.score_carrier_attempt(obs, "N", blocked)
    assert reward["known_blocked_reason"] == "closed_gate"
    assert reward["reward"] == pytest.approx(-0.7)
    assert reward["environment_reward_components"] == blocked["reward_components"]
    assert online.score_carrier_attempt(obs, "E", blocked)["reward"] == pytest.approx(-0.2)
    while not env.done:
        obs = env.observe()
        action = env.reference_action()
        result = env.step(action)
        assert online.score_carrier_attempt(obs, action, result)["reward"] == float(env.done)
    failure = scenario(changed=True, move_budget=1)
    failure.step(failure.reference_action())
    failure.step(failure.reference_action())
    obs = failure.observe()
    assert online.score_carrier_attempt(obs, "N", failure.step("N"))["reward"] == pytest.approx(-1.7)


def test_dense_carrier_requires_exact_pre_step_parity(tmp_path):
    recipe = tmp_path / "carrier.json"
    values = {
        "model_name_or_path": "x",
        "model_revision": "x",
        "cases": "train",
        "output_dir": "out",
        "role": "carrier",
        "carrier_reward": "delivery_and_blocks",
        "allow_base_reference_for_smoke": True,
    }
    recipe.write_text(json.dumps(values))
    assert online.resolve_config(recipe)["behavior_logp_tolerance"] == 0.0
    values["behavior_logp_tolerance"] = 1e-8
    recipe.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="exact unchanged-weight"):
        online.resolve_config(recipe)
    values.update(role="scout", behavior_logp_tolerance=0.0)
    recipe.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="carrier specialist"):
        online.resolve_config(recipe)


def test_specialist_credit_excludes_other_roles_and_preceding_turns():
    earlier = SimpleNamespace(role="carrier", event={"reward": -3.0})
    later = SimpleNamespace(role="carrier", event={"reward": 2.0})
    other = SimpleNamespace(role="carrier", event={"reward": 0.0})
    scout = SimpleNamespace(role="scout", event={"reward": 90.0})
    a = Episode("case", 0, 0, SimpleNamespace(success=False), turns=[scout, earlier, later])
    b = Episode("case", 0, 1, SimpleNamespace(success=False), turns=[other])
    config = {"role": "carrier", "train_roles": ("carrier",)}
    by_role, credit = turn_credit([(a, 0.0), (b, 0.0)], config)
    assert list(by_role) == ["carrier"]
    assert credit[id(earlier)]["role_return_to_go"] == -1.0
    assert credit[id(later)]["role_return_to_go"] == 2.0
    assert credit[id(later)]["advantage"] == 0.0
    assert credit[id(earlier)]["advantage"] < credit[id(other)]["advantage"]


def test_joint_aux_credit_does_not_change_pure_terminal_contrast():
    first = SimpleNamespace(role="carrier", event={"reward": 1.5, "reward_components": {"terminal": 1.0}})
    second = SimpleNamespace(role="carrier", event={"reward": -0.5, "reward_components": {"terminal": -1.0}})
    a = Episode("case", 0, 0, SimpleNamespace(success=True), turns=[first], terminal_reward=1.0)
    b = Episode("case", 0, 1, SimpleNamespace(success=False), turns=[second])
    config = {"role": "joint", "train_roles": ("carrier",), "joint_aux_weight": 0.1}
    weighted, nonuniform = advantages([a, b], config)
    _, credit = turn_credit(weighted, config)
    assert nonuniform == 1
    assert terminal_contrast([a, b]) == {
        "groups": 1,
        "mixed_groups": 1,
        "contrast_rate": 1.0,
        "all_failed_groups": 0,
        "all_delivered_groups": 0,
        "success_rate": 0.5,
    }
    assert credit[id(first)]["role_return_to_go"] == credit[id(second)]["role_return_to_go"] == 0.5
    assert credit[id(first)]["role_local_advantage"] == credit[id(second)]["role_local_advantage"] == 0.0
    assert credit[id(first)]["advantage"] == credit[id(first)]["team_terminal_advantage"] > 0
    assert credit[id(second)]["advantage"] == credit[id(second)]["team_terminal_advantage"] < 0


@pytest.mark.parametrize(
    ("level", "contrast", "success", "expected"),
    [(1, 0.3, 0.8, 1), (2, 0.0, 0.0, 1), (1, 0.0, 1.0, 2), (0, 0.0, 0.0, 0), (3, 0.0, 1.0, 3)],
)
def test_difficulty_responds_to_terminal_batch_contrast(level, contrast, success, expected):
    assert (
        resolve_next_difficulty(level, {"contrast_rate": contrast, "success_rate": success}, 0.2, role="joint")
        == expected
    )


def test_carrier_cycles_closed_gate_levels_when_all_authorized_deliveries_fail():
    wrong_dispatches = {"contrast_rate": 0.0, "success_rate": 0.0}
    levels = [1]
    for _ in range(4):
        levels.append(resolve_next_difficulty(levels[-1], wrong_dispatches, 0.2, role="carrier"))
    assert levels == [1, 2, 3, 0, 1]


def _transaction_run(tmp_path, monkeypatch):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("fixture\n")
    output = tmp_path / "out"
    config = {
        **online.DEFAULTS,
        "cases": str(cases),
        "development_cases": str(cases),
        "output_dir": str(output),
        "groups_per_update": 1,
        "updates": 2,
        "model_name_or_path": "example",
        "model_revision": "example",
        "train_roles": online.ROLES,
    }
    events = []

    class Model:
        def __init__(self, value):
            self.value = torch.nn.Parameter(torch.tensor(float(value)))

        def set_adapter(self, role):
            pass

        def save_pretrained(self, path, *, selected_adapters):
            for role in selected_adapters:
                folder = path / role
                folder.mkdir(parents=True)
                (folder / "adapter_model.safetensors").write_text(str(self.value.item()))
                (folder / "adapter_config.json").write_text("{}")

    def load_policy(config, resume):
        value = float((resume / "adapters" / "scout" / "adapter_model.safetensors").read_text()) if resume else 0
        return Model(value), None

    def rollout(model, tokenizer, batch, factory, config, generator, *, prompt_index):
        value = int(torch.randint(10, (1,), generator=generator).item())
        prepared = online.PreparedMenu(("N",), (2,), ((3, 1),), 0)
        settings = online.FixedMenuScoring(config["temperature"], config["forward_batch_size"])
        turn = online.Turn(
            "carrier",
            {"draw": value},
            0,
            torch.zeros(2),
            [0],
            None,
            "N",
            {"reward": 1},
            prepared.tokens[0],
            prepared,
            settings,
            (torch.zeros(2),),
        )
        return [Episode("case", 0, 0, SimpleNamespace(success=True), turns=[turn], done=True)]

    def optimize(model, tokenizer, optimizer, episodes, config):
        optimizer.zero_grad()
        sample = episodes[0].turns[0].observation["draw"]
        loss = model.value * (sample + torch.rand(1).item())
        loss.backward()
        optimizer.step()
        events.append("update")
        return {"value": model.value.item()}, {}

    for name, substitute in {
        "load_cases": lambda path, split: [{"case_id": split}],
        "resolve_training_assets": lambda config: {},
        "build_prompt_index": lambda batch: {},
        "load_policy": load_policy,
        "resolve_factory": lambda config: None,
        "rollout": rollout,
        "optimize": optimize,
        "optimizer_for": lambda model, config: torch.optim.AdamW([model.value], lr=0.1),
    }.items():
        monkeypatch.setattr(online, name, substitute)
    return config, output, events


def test_resume_retries_interrupted_evaluation_without_repeating_the_update(tmp_path, monkeypatch):
    config, output, events = _transaction_run(tmp_path, monkeypatch)
    calls = []

    def interrupted(*args, **kwargs):
        calls.append("eval")
        assert (output / "checkpoint-000001" / "manifest.json").is_file()
        assert (output / "update-000001.json").is_file()
        assert calls == ["commit", "eval"]
        raise RuntimeError("evaluation interrupted")

    monkeypatch.setattr(online, "evaluate_missions", interrupted)
    with pytest.raises(RuntimeError, match="evaluation interrupted"):
        online.run(config, commit=lambda: calls.append("commit"))
    assert not (output / "development-000001.json").exists()
    assert events == ["update"]

    def evaluate(*args, **kwargs):
        torch.rand(3)
        return {"summary": {"deliveries": 1, "mean_capped_ticks": 8}, "episodes": []}

    monkeypatch.setattr(online, "evaluate_missions", evaluate)
    online.run(config, resume="latest", commit=lambda: calls.append("commit"))
    assert events == ["update", "update"]
    assert (output / "development-000001.json").is_file()
    assert (output / "development-000002.json").is_file()
    assert json.loads((output / "best-development.json").read_text())["step"] == 1

    baseline = tmp_path / "uninterrupted"
    online.run({**config, "output_dir": str(baseline)})
    assert (output / "update-000002.json").read_bytes() == (baseline / "update-000002.json").read_bytes()


def test_failed_commit_prevents_evaluation_and_resume_verifies_raw_trajectory(tmp_path, monkeypatch):
    config, output, events = _transaction_run(tmp_path, monkeypatch)
    evaluations = []

    def unavailable():
        raise OSError("volume commit failed")

    monkeypatch.setattr(online, "evaluate_missions", lambda *a, **k: evaluations.append(True))
    with pytest.raises(OSError, match="volume commit failed"):
        online.run(config, commit=unavailable)
    assert events == ["update"] and not evaluations
    trajectory = output / "checkpoint-000001" / "update-000001.json"
    assert trajectory.is_file()
    trajectory.write_text("{}")
    with pytest.raises(ValueError, match="raw update artifact"):
        online.run(config, resume="latest")
    assert events == ["update"] and not evaluations


def test_resume_replays_publication_after_evaluation_commit_failure(tmp_path, monkeypatch):
    config, output, events = _transaction_run(tmp_path, monkeypatch)
    config["updates"] = 1
    evaluations = []
    commits = []

    def evaluate(*args, **kwargs):
        evaluations.append(True)
        return {"summary": {"deliveries": 1, "mean_capped_ticks": 8}}

    def commit():
        commits.append(True)
        if len(commits) == 2:
            raise OSError("evaluation commit failed")

    monkeypatch.setattr(online, "evaluate_missions", evaluate)
    with pytest.raises(OSError, match="evaluation commit failed"):
        online.run(config, commit=commit)
    (output / "development-000001.json").unlink()
    online.run(config, resume="latest", commit=commit)
    assert events == ["update"] and len(evaluations) == 1
    assert (output / "development-000001.json").is_file()


def test_historical_resume_checks_sidecars_and_requires_explicit_rng_reset(tmp_path, monkeypatch):
    config, output, events = _transaction_run(tmp_path, monkeypatch)
    config.pop("development_cases")
    online.run({**config, "updates": 1})
    checkpoint = output / "checkpoint-000001"
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("update_artifacts")
    manifest.pop("evaluation_required")
    state_path = checkpoint / "trainer-state.pt"
    state = torch.load(state_path, weights_only=True)
    state.pop("cpu_rng")
    state.pop("cuda_rng")
    torch.save(state, state_path)
    manifest["trainer_state_sha256"] = online.digest(state_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Exact resume requires saved process RNG"):
        online.run(config, resume=checkpoint)
    online.run(config, resume=checkpoint, allow_legacy_rng_reset=True)
    assert events == ["update", "update"]


def test_carrier_dock_rate_curriculum_revisits_gates_and_preserves_signal():
    for level, success, expected in ((0, 0, 1), (1, 0.10, 0), (1, 0.3, 1), (2, 0.6, 3), (3, 1, 3)):
        assert (
            resolve_next_difficulty(
                level, {"success_rate": success}, 0.2, role="carrier", carrier_curriculum="dock_rate"
            )
            == expected
        )


def test_carrier_gate_stops_before_another_update_and_respects_block_rate_tie_break(tmp_path, monkeypatch):
    config, output, events = _transaction_run(tmp_path, monkeypatch)
    config.update(role="carrier", carrier_reward="delivery_and_blocks", updates=4)
    monkeypatch.setattr(
        online,
        "load_cases",
        lambda path, split: [{"case_id": str(i)} for i in range(32 if split == "development" else 1)],
    )
    summaries = iter([(25, 0.2, 300), (25, 0.1, 330), (26, 0.3, 400)])

    def evaluate(*args, **kwargs):
        delivered, known_rate, ticks = next(summaries)
        return {
            "summary": {
                "missions": 32,
                "deliveries": delivered,
                "mean_capped_ticks": ticks,
                "known_blocked_rate": known_rate,
            },
            "episodes": [],
        }

    monkeypatch.setattr(online, "evaluate_missions", evaluate)
    online.run(config)
    assert events == ["update"] * 3 and not (output / "checkpoint-000004").exists()
    decision = json.loads((output / "checkpoint-000002/evaluation/result.json").read_text())
    assert decision["best_development"]["step"] == 2
    online.run(config, resume="latest")
    assert events == ["update"] * 3
