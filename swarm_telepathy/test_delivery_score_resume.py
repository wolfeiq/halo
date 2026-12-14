"""Verify interrupted width-one scoring preserves completed missions and binds their identities."""

import json
from types import SimpleNamespace

import pytest

from . import delivery_navigation_eval
from .delivery_data import build_cases
from .delivery_missions import rollout_missions


def test_resume_reuses_only_verified_cases_and_modes(tmp_path, monkeypatch):
    cases = build_cases({"train": 1, "development": 3, "test": 1})["development"]
    policy = SimpleNamespace(policy_sha256="adapter", role_adapters={}, model=None, tokenizer=None, identity={})
    calls = []

    def score(model, tokenizer, rows, **kwargs):
        case_id = rows[0]["case_id"]
        calls.append((kwargs["scripted_radio"], case_id))
        if len(calls) == 5:
            raise TimeoutError("provider interruption")
        trace = rollout_missions(rows, "development", None, 40)
        for ep in trace["episodes"]:
            for turn in ep["decisions"]:
                if turn["role"] == "carrier" or not kwargs["scripted_radio"]:
                    turn["controller"] = "policy"
        return trace

    monkeypatch.setattr(delivery_navigation_eval, "evaluate_missions", score)

    def evaluate(identity):
        return delivery_navigation_eval.evaluate_checkpoint(
            policy,
            cases,
            None,
            None,
            tmp_path,
            mission_batch_size=1,
            modes=("correct", "full"),
            resume_identity=identity,
        )

    with pytest.raises(TimeoutError):
        evaluate("locked")
    assert len(list((tmp_path / "case-receipts" / "correct").glob("*.json"))) == 3
    assert len(list((tmp_path / "case-receipts" / "full").glob("*.json"))) == 1
    assert (tmp_path / "correct.json").exists() and not (tmp_path / "full.json").exists()
    with pytest.raises(ValueError, match="receipt conflicts"):
        evaluate("other")
    assert len(calls) == 5
    completed = (tmp_path / "correct.json").read_bytes()
    (tmp_path / "correct.json").write_bytes(completed.replace(b'"delivered": true', b'"delivered": false', 1))
    with pytest.raises(ValueError, match="Published correct"):
        evaluate("locked")
    assert len(calls) == 5
    (tmp_path / "correct.json").write_bytes(completed)
    receipt = next((tmp_path / "case-receipts" / "full").glob("*.json"))
    original = receipt.read_bytes()
    corrupted = json.loads(original)
    corrupted["payload"]["episode"]["terminal_tick"] += 1
    receipt.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="receipt conflicts"):
        evaluate("locked")
    assert len(calls) == 5
    receipt.write_bytes(original)
    outcome = evaluate("locked")
    assert outcome["correct"]["deliveries"] == outcome["full"]["deliveries"] == 3
    assert calls[5:] == [(False, case["case_id"]) for case in cases[1:]]
    assert (tmp_path / "correct.json").read_bytes() == completed
