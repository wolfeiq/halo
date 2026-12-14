"""Radio panel coverage, correct-dispatch mission scoring and adapter binding."""

import json
from types import SimpleNamespace

import pytest
import torch

from . import delivery_gates as gates
from . import delivery_online as online
from .delivery_data import build_cases, build_prompt_index
from .delivery_env import DeliveryEnv
from .delivery_evaluation import prompt_sha256
from .delivery_missions import rollout_missions


def test_phase_gate_requires_all_scout_reports_and_binds_the_exact_sft(tmp_path, monkeypatch):
    cases = build_cases({"train": 1, "development": 8, "test": 1})["development"]
    path = tmp_path / "development_cases.jsonl"
    panel = tmp_path / "dev_decisions.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases))
    rows = []
    for case in cases:
        for report in (None, *gates.COMPASS):
            env = DeliveryEnv(case["map_row"], case["settings"])
            if report:
                env.step(report)
            obs = env.observe()
            rows.append(
                {
                    **obs,
                    "decision_id": f"{case['case_id']}-{report}",
                    "split": "development",
                    "geometry_id": case["geometry_id"],
                    "predecessor": {"scout": report} if report else None,
                    "target_action": env.reference_action(),
                }
            )
    panel.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="four different"):
        gates._complete_radio_panel(cases, rows[:-1])
    sft = tmp_path / "sft"
    sft.mkdir()
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        (sft / name).write_text(name)
    labels = {row["decision_id"]: row["target_action"] for row in rows}

    class Policy:
        def __init__(self, args):
            self.identity = {"adapters": {"shared": gates._adapter_weights(args.adapter)}}

        def predict(self, reqs, size):
            assert all(set(r) == {"decision_id", "role", "allowed_actions", "messages"} for r in reqs)
            return [
                dict(
                    r,
                    action=labels[r["decision_id"]],
                    prompt_sha256=prompt_sha256(r["messages"]),
                    policy_sha256="fixture",
                )
                for r in reqs
            ]

    monkeypatch.setattr(gates, "CheckpointPolicy", Policy)
    args = SimpleNamespace(
        phase="carrier",
        cases=path,
        sft_adapter=sft,
        output=tmp_path / "radio.json",
        team=None,
        readiness=None,
        batch_size=8,
        device="cpu",
        dtype="float32",
    )
    assert gates.run_gate(args)
    receipt = json.loads(args.output.read_text())
    kw = {
        "phase": "carrier",
        "weights": receipt["weights"],
        "development_sha256": gates.hash_file(path),
        "panel_sha256": gates.hash_file(panel),
    }
    gates.validate_phase_gate(receipt, **kw)
    with pytest.raises(ValueError, match="differs"):
        gates.validate_phase_gate(receipt, **{**kw, "weights": {"reference": {}}})
    receipt["role_scores"]["explorer"]["balanced_accuracy"] = 0.94
    with pytest.raises(ValueError, match="did not pass"):
        gates.validate_phase_gate(receipt, **kw)


def test_closed_loop_carrier_cannot_delegate_to_scripted_navigation():
    cases = build_cases({"train": 1, "development": 8, "test": 1})["development"]
    seen = []

    def carrier(role, batch):
        assert role == "carrier"
        seen.extend(b["messages"][1]["content"] for b in batch)
        return ["N"] * len(batch)

    report = rollout_missions(cases, "development", carrier, 40, build_prompt_index(cases), scripted_radio=True)
    assert len(seen) > len(cases)
    assert report["summary"]["delivery_rate"] < 0.8
    for ep in report["episodes"]:
        assert [d["controller"] for d in ep["decisions"][:2]] == ["scripted"] * 2
        assert all(d["controller"] == "policy" for d in ep["decisions"][2:])
    scores = {
        r: {"passed": True, "balanced_accuracy": 1.0, "prediction_coverage": 1.0, "classes_with_support": 4}
        for r in gates.ACTION_CLASSES
    }
    evidence = {"phase": "joint", "role_scores": scores, "dock": report["summary"]}
    assert not gates.phase_pass(evidence)
    assert gates.phase_pass({**evidence, "dock": {"missions": 10, "deliveries": 8}})


def test_carrier_specialist_forks_only_after_correct_scripted_radio(monkeypatch):
    cases = build_cases({"train": 2, "development": 1, "test": 1})["train"]
    expected = []
    for case in cases:
        env = DeliveryEnv(case["map_row"], case["settings"])
        actions = []
        for _ in range(2):
            actions.append(env.reference_action())
            env.step(actions[-1])
        expected.append((actions, env.observe()))
    observed = []

    def prepare(tokenizer, rows):
        observed.extend(rows)
        return rows

    def menus(model, rows, settings, role, config, **kwargs):
        assert role == "carrier"
        return [
            SimpleNamespace(
                actions=obs["allowed_actions"],
                logps=torch.full((4,), -1.3863),
                token_logps=[torch.zeros(1)] * 4,
                tokens=[(i,) for i in range(4)],
            )
            for obs in rows
        ]

    monkeypatch.setattr(online, "prepare_menus", prepare)
    monkeypatch.setattr(online, "role_menus", menus)
    config = {**online.DEFAULTS, "train_roles": ["carrier"], "role": "carrier", "max_turns": 3, "samples_per_group": 4}
    episodes = online.rollout(None, None, cases, DeliveryEnv, config, torch.Generator().manual_seed(7))
    assert len(episodes) == len(observed) == 8
    for ep in episodes:
        prefix, obs = expected[ep.group]
        assert [r["action"] for r in ep.scripted_prefix] == prefix
        assert [t.role for t in ep.turns] == ["carrier"]
        assert ep.turns[0].observation == obs


def test_pinned_raw_trainer_requires_gate_even_with_smoke_flag():
    with pytest.raises(ValueError, match="phase gate"):
        online.run(
            {
                "role": "carrier",
                "model_name_or_path": gates.BASE_MODEL,
                "model_revision": gates.BASE_REVISION,
                "allow_base_reference_for_smoke": True,
            }
        )
