"""Regression cases for complete action KL and native checkpoint identity binding."""

import hashlib
import json
import math
from fnmatch import fnmatch

import pytest

from .delivery_evaluation import prompt_sha256
from .delivery_policy_eval import _checkpoint_adapters, compare_profiles, resolve_pinned_snapshot, serve


def profile(probabilities):
    labels = list("NESW")
    req = {
        "decision_id": "step-1",
        "role": "carrier",
        "geometry_id": "g1",
        "allowed_actions": labels,
        "messages": [{"role": "user", "content": "Observed gate closed."}],
        "target_action": "S",
    }
    row = {
        **req,
        "action": labels[probabilities.index(max(probabilities))],
        "prompt_sha256": prompt_sha256(req["messages"]),
        "rendered_prompt_sha256": "f" * 64,
        "menu_probabilities": dict(zip(labels, probabilities, strict=True)),
        "menu_first_token_ids": dict(zip(labels, (10, 11, 12, 12), strict=True)),
    }
    return req, row


def test_nonwinning_probability_shifts_preserve_the_argmax_but_change_kl():
    req, base = profile([0.6, 0.1, 0.2, 0.1])
    _, tuned = profile([0.6, 0.25, 0.1, 0.05])
    (row,) = compare_profiles([req], [base], [tuned])
    expected = 0.25 * math.log(2.5) + 0.15 * math.log(0.5)
    assert row["kl_trained_to_frozen_nats"] == pytest.approx(expected)
    assert row["first_token_probability_shifts"]["12"]["delta"] == pytest.approx(-0.15)
    assert row["winning_probability_delta"] == pytest.approx(-0.1)
    assert row["action_changed"] is False


def test_divergence_preserves_zero_support_and_rejects_mismatched_prompts():
    req, base = profile([1, 0, 0, 0])
    _, tuned = profile([0.5, 0.5, 0, 0])
    assert compare_profiles([req], [base], [tuned])[0]["kl_trained_to_frozen_nats"] == "Infinity"
    for patch in (
        {"prompt_sha256": "0" * 64},
        {"allowed_actions": list("WENS")},
        {"rendered_prompt_sha256": "1" * 64},
        {"decision_id": "wrong"},
    ):
        with pytest.raises(ValueError):
            compare_profiles([req], [base], [{**tuned, **patch}])


def test_restored_role_checkpoint_detects_changed_weights(tmp_path):
    adapters = {}
    for role in ("scout", "explorer", "carrier"):
        folder = tmp_path / role
        folder.mkdir()
        (folder / "adapter_config.json").write_bytes(b"{}")
        (folder / "adapter_model.safetensors").write_bytes(role.encode())
        adapters[role] = {
            "path": role,
            "sha256": hashlib.sha256(role.encode()).hexdigest(),
            "config_sha256": hashlib.sha256(b"{}").hexdigest(),
        }
    (tmp_path / "manifest.json").write_text(
        json.dumps({"adapters": adapters, "model_name_or_path": "base", "model_revision": "rev"})
    )
    assert _checkpoint_adapters(tmp_path, "base", "rev")["carrier"] == tmp_path / "carrier"
    (tmp_path / "carrier/adapter_model.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="carrier adapter"):
        _checkpoint_adapters(tmp_path, "base", "rev")


def test_native_worker_refuses_old_checkpoint_replies(tmp_path):
    req, base = profile([1, 0, 0, 0])
    (tmp_path / "requests-carrier-00.jsonl").write_text(json.dumps(req) + "\n")
    (tmp_path / "replies-carrier-00.jsonl").write_text(json.dumps({**base, "policy_sha256": "old"}) + "\n")

    class Policy:
        identity = {"profile": "trained"}
        policy_sha256 = "new"

    with pytest.raises(ValueError, match="different checkpoint"):
        serve(Policy(), tmp_path, 1, 1)


def test_pinned_partial_snapshot_needs_only_model_files(tmp_path, monkeypatch):
    revision = "a" * 40
    selected = [revision]

    def offline(model, *, revision, local_files_only, allow_patterns):
        assert model == "fixture/model" and local_files_only
        for required in ("model.safetensors", "config.json", "special_tokens.txt", "chat_template.jinja"):
            assert any(fnmatch(required, pattern) for pattern in allow_patterns)
        for missing in ("README.md", ".gitattributes"):
            if any(fnmatch(missing, pattern) for pattern in allow_patterns):
                raise FileNotFoundError(missing)
        return str(tmp_path / selected[0])

    monkeypatch.setattr("huggingface_hub.snapshot_download", offline)
    assert resolve_pinned_snapshot("fixture/model", revision) == tmp_path / revision
    selected[0] = "b" * 40
    with pytest.raises(ValueError, match="requested commit"):
        resolve_pinned_snapshot("fixture/model", revision)
