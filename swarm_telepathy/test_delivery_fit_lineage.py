"""Verify checkpoint-by-checkpoint scope and ancestry of budgeted fit diagnostics."""

import json

import pytest

from .delivery_fit_lineage import checkpoint_fit_specs
from .evaluate import hash_file


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_rl_fit_retains_inherited_supervision_and_all_preceding_focal_states(tmp_path):
    anchor = tmp_path / "anchor"
    anchor.mkdir()
    (anchor / "adapter_model.safetensors").write_bytes(b"starting checkpoint")
    digest = hash_file(anchor / "adapter_model.safetensors")
    parent = digest
    inherited = {"kind": "dagger", "directory": "original"}
    spec = {
        "adapter": str(anchor),
        "adapter_sha256": digest,
        "map_format": "F1",
        "plan": False,
        "s5_sha256": "abc",
        "sources": [inherited],
    }
    budget = tmp_path / "budget"
    for update in (1, 2):
        folder = budget / f"update-{update:04d}"
        ck = folder / "checkpoint"
        ck.mkdir(parents=True)
        for f in ("cases.jsonl", "visits.jsonl", "checkpoint/adapter_model.safetensors"):
            (folder / f).write_text(f + "-" + str(update))
        hashes = {str(p.relative_to(folder)): hash_file(p) for p in folder.rglob("*") if p.is_file()}
        _write(
            folder / "metrics.json",
            {
                "update": update,
                "parent_adapter_sha256": parent,
                "files": hashes,
                "identity": {
                    "anchor_sha256": digest,
                    "map_format": "F1",
                    "route_plan": False,
                    "selection_sha256": "abc",
                },
            },
        )
        parent = hashes["checkpoint/adapter_model.safetensors"]
    preview, pending = checkpoint_fit_specs(spec, budget, "R", through=1)
    assert pending is None and list(preview) == ["update-0001"]
    with pytest.raises(ValueError, match="No persisted checkpoint"):
        checkpoint_fit_specs(spec, budget, "R", through=3)
    _write(budget / "selected.json", {"adapter_sha256": digest, "adapter_path": str(anchor), "update": 0})
    result, selected = checkpoint_fit_specs(spec, budget, "R")
    assert selected == "anchor" and preview["update-0001"] == result["update-0001"]
    assert result["update-0002"]["sources"] == [
        inherited,
        {"kind": "rl", "directory": str(budget / "update-0001")},
        {"kind": "rl", "directory": str(budget / "update-0002")},
    ]
    assert len(result["update-0001"]["sources"]) == 2 and len(spec["sources"]) == 1
    _write(
        budget / "selected.json",
        {"adapter_sha256": parent, "adapter_path": str(budget / "update-0002/checkpoint"), "update": 2},
    )
    assert checkpoint_fit_specs(spec, budget, "R")[1] == "update-0002"
    _write(
        budget / "selected.json",
        {"adapter_sha256": parent, "adapter_path": str(budget / "update-0001/checkpoint"), "update": 2},
    )
    with pytest.raises(ValueError, match="Selected weights"):
        checkpoint_fit_specs(spec, budget, "R")
    (budget / "update-0001" / "visits.jsonl").write_text("different")
    with pytest.raises(ValueError, match="fit source"):
        checkpoint_fit_specs(spec, budget, "R")
