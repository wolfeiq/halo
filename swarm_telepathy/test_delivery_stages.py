"""Lineage checks for teams which retain SFT for already competent roles."""

import json

import pytest

from .delivery_stages import MODEL, REVISION, assemble, digest


def test_retain_sft_and_reject_mixed_lineage(tmp_path):
    sft = tmp_path / "warm"
    sft.mkdir()
    (sft / "adapter_config.json").write_text("{}")
    (sft / "adapter_model.safetensors").write_bytes(b"warm")
    source = tmp_path / "specialist"
    role = source / "adapters/carrier"
    role.mkdir(parents=True)
    (role / "adapter_config.json").write_text("{}")
    (role / "adapter_model.safetensors").write_bytes(b"learned")
    reference = {"adapter_model.safetensors": digest(sft / "adapter_model.safetensors")}
    manifest = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "train_roles": ["carrier"],
        "config_signature": {"initial_assets": {"reference": reference}},
        "adapters": {
            "carrier": {
                "path": "adapters/carrier",
                "sha256": digest(role / "adapter_model.safetensors"),
                "config_sha256": digest(role / "adapter_config.json"),
            }
        },
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "team"
    assemble([None, None, source], output, sft)
    assert (output / "adapters/explorer/adapter_model.safetensors").read_bytes() == b"warm"
    assert (output / "adapters/carrier/adapter_model.safetensors").read_bytes() == b"learned"
    (sft / "adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="different SFT reference"):
        assemble([None, None, source], tmp_path / "mixed", sft)
    assert not (tmp_path / "mixed").exists()
