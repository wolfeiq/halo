"""Verify compute-limited extra DAgger never selects an unevaluated partial candidate."""

import json
from argparse import Namespace

import pytest

from . import delivery_map_budget as budget
from .evaluate import hash_file


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("changed", [False, True])
def test_budgeted_selection_uses_completed_s5_guard_and_earliest_tie(tmp_path, monkeypatch, changed):
    args = Namespace(
        output=tmp_path / "output",
        anchor=tmp_path / "anchor",
        anchor_collection=tmp_path / "initial",
        anchor_score=tmp_path / "baseline/summary.json",
        selection=tmp_path / "s5.jsonl",
        cases_dir=tmp_path / "rosters",
        protocol=tmp_path / "protocol.json",
        budget_seconds=5400,
        map_format="F0",
        route_plan=False,
        seed_number=1,
        study=tmp_path,
        durability_dir=None,
        started_epoch=None,
    )
    for dest in (
        args.anchor / "adapter_model.safetensors",
        args.anchor_collection / "collection.json",
        args.selection,
        args.protocol,
    ):
        _save(dest, {})
    args.anchor_sha256, args.protocol_sha256 = (
        hash_file(args.anchor / "adapter_model.safetensors"),
        hash_file(args.protocol),
    )

    def guard(n):
        return {
            "correct": {"deliveries": n, "progress_rate": 0.5, "missions": 256},
            "legal_mask": True,
            "revisit_guard": True,
        }

    _save(args.anchor_score, guard(190))
    _save(
        args.anchor_score.parent / "registration.json",
        {"cases_sha256": hash_file(args.selection), "adapter": args.anchor_sha256},
    )
    for n in range(1, 6):
        key = f"X-s1-u{n}"
        _save(args.cases_dir / f"wave-{n}/layout-audit.json", {"rosters": {key: {"file_sha256": str(n)}}})

    def stub(module, flags, deadline):
        if module.endswith("map_training"):
            directory = flags[flags.index("--directory") + 1]
            number = flags[flags.index("--round") + 1]
            if number == 6:
                raise TimeoutError()
            if flags[0] == "collect":
                _save(directory / "collection.json", {})
            else:
                assert flags[flags.index("--aggregate") + 1 :] == [
                    args.anchor_collection,
                    *(args.output / f"round-{i}" for i in range(2, number)),
                ]
                _save(directory / "checkpoint-receipt.json", {"adapter_sha256": str(number)})
        else:
            directory = flags[flags.index("--output") + 1]
            _save(directory / "summary.json", guard(190 + int(changed)))

    monkeypatch.setattr(budget, "_command", stub)
    budget._study(args, budget.time.time())
    selected = budget._read(args.output / "selected.json")
    rounds = budget._read(args.output / "rounds.json")
    assert [r["s5_deliveries"] for r in rounds] == [
        None,
        190 + int(changed),
        190 + int(changed),
        190 + int(changed),
        None,
    ]
    assert selected["round"] == (3 if changed else 1)
    assert selected["update"] == (8 if changed else 0)
    assert rounds[-1]["status"] == "budget_exhausted"
