"""Verify symmetry-aware allocation and the separation between training and selection."""

from copy import deepcopy

import pytest

from .delivery_data import build_cases, case_footprints
from .delivery_navigation_layouts import verify_layouts
from .delivery_procedural import ProceduralCases, build_procedural_exclusions


@pytest.fixture(scope="module")
def layouts():
    cases = build_cases({"train": 1, "development": 1, "test": 1})
    fixed = build_procedural_exclusions(case for roster in cases.values() for case in roster)
    rows = ProceduralCases(fixed, seed=17).generate(update=1, count=4, difficulty=1)["cases"]
    return fixed, rows


def test_preflight_rejects_an_occupied_closed_variant_even_with_fresh_open_geometry(layouts):
    fixed, rows = layouts
    verify_layouts(rows, fixed, count=len(rows))
    open_gate, closed_gate = case_footprints(rows[0])
    assert open_gate != closed_gate
    exclusions = dict(fixed, footprints=fixed["footprints"] + [closed_gate])
    with pytest.raises(ValueError, match="Geometry or seed registration"):
        verify_layouts(rows, exclusions, count=len(rows))


def test_preflight_recomputes_fingerprints_and_checks_duplicates_and_balance(layouts):
    fixed, rows = layouts
    tampered = deepcopy(rows)
    tampered[0]["map_row"]["update"] = tampered[0]["map_row"]["start"]
    with pytest.raises(ValueError, match="Geometry or seed registration"):
        verify_layouts(tampered, fixed, count=len(rows))
    with pytest.raises(ValueError, match="Geometry or seed registration"):
        verify_layouts(rows + rows, fixed, count=2 * len(rows))
    with pytest.raises(ValueError, match="closed-gate fraction"):
        verify_layouts([c for c in rows if c["settings"]["changed"]], fixed, count=2)
