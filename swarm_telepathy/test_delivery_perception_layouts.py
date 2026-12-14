"""Verify stage-four allocation preserves registered geometry across interrupted or extended runs."""

import json

import pytest

from . import delivery_optimization_layouts as layouts
from .delivery_data import build_cases
from .delivery_navigation_layouts import extend_layout_inventory, verify_layouts
from .delivery_procedural import build_procedural_exclusions
from .evaluate import hash_file
from .mission_data import read_jsonl


def test_extend_and_resume_reject_tampering_and_cross_stream_collisions(tmp_path, monkeypatch):
    stage0 = tmp_path / "stage0"
    stage0.mkdir()
    prior = build_procedural_exclusions(
        c for group in build_cases({"train": 1, "development": 1, "test": 1}).values() for c in group
    )
    exclusion_file = stage0 / "stage4-exclusions.json"
    exclusion_file.write_text(json.dumps(prior))
    registration = stage0 / "layout-audit.json"
    registration.write_text(json.dumps({"stage4_exclusions_sha256": hash_file(exclusion_file)}))
    digest = hash_file(registration)
    monkeypatch.setattr(layouts, "STREAMS", (("R-s1", 403, 4), ("X-s1", 431, 4)))
    first, second = tmp_path / "first", tmp_path / "second"
    layouts.build_optimization_rosters(stage0, first, 1, digest)
    layouts.build_optimization_rosters(stage0, first, 2, digest)
    layouts.build_optimization_rosters(stage0, second, 2, digest)
    for n in (1, 2):
        receipt = first / f"wave-{n}/layout-audit.json"
        assert receipt.read_bytes() == (second / f"wave-{n}/layout-audit.json").read_bytes()
        for label in ("R-s1", "X-s1"):
            name = f"{label}-u{n}"
            case_file = first / f"{name}.jsonl"
            assert case_file.read_bytes() == (second / case_file.name).read_bytes()
            cases = read_jsonl(case_file)
            verify_layouts(cases, prior, count=4)
            assert all(c["procedural_update"] == n and c["split_slot"] == name for c in cases)
            prior = extend_layout_inventory(prior, cases)
    with pytest.raises(ValueError, match="registration digest"):
        layouts.build_optimization_rosters(stage0, first, 2, "wrong")
    (first / "X-s1-u1.jsonl").write_text("[]\n")
    with pytest.raises(ValueError, match="digest|differs"):
        layouts.build_optimization_rosters(stage0, first, 3, digest)
