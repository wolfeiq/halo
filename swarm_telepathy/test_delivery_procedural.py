"""Verify reproducible procedural generation and feedback-sensitive difficulty."""

import json

import pytest

from .delivery_data import build_cases, build_prompt_index, case_footprints, verify_prompt_split
from .delivery_env import DeliveryEnv
from .delivery_procedural import ProceduralCases, build_procedural_exclusions


@pytest.fixture(scope="module")
def fixed():
    cases = build_cases({"train": 4, "development": 4, "test": 4})
    return build_procedural_exclusions(case for rows in cases.values() for case in rows)


def test_update_replay_is_exact_and_requires_the_registered_state(fixed):
    original = ProceduralCases(fixed, seed=7)
    first = original.generate(update=1, count=4, difficulty=1)
    replay = ProceduralCases(fixed, seed=7)
    assert replay.generate(update=1, count=4, difficulty=1) == first
    state = json.loads(json.dumps(original.state_dict()))
    restored = ProceduralCases(fixed, seed=7)
    restored.load_state_dict(state)
    assert original.generate(update=2, count=5, difficulty=3) == restored.generate(update=2, count=5, difficulty=3)
    with pytest.raises(ValueError, match="Expected procedural update 3"):
        restored.generate(update=2, count=1, difficulty=1)
    with pytest.raises(ValueError, match="does not match"):
        ProceduralCases(fixed, seed=8).load_state_dict(state)
    state["footprints"] = []
    with pytest.raises(ValueError, match="Invalid procedural continuation"):
        restored.load_state_dict(state)


def test_layouts_seeds_and_radio_do_not_cross_fixed_inventory(fixed):
    generator = ProceduralCases(fixed, seed=1559)
    seeds, footprints = set(fixed["seeds"]), set(fixed["footprints"])
    procedural_radio = set()
    for update in range(1, 13):
        batch = generator.generate(update=update, count=4, difficulty=update % 4)
        cases, audit = batch["cases"], batch["audit"]
        hashes = set(build_prompt_index(cases)["radio"])
        assert hashes.isdisjoint(fixed["radio"])
        assert audit["unique_radio_prompts"] == len(hashes)
        assert audit["new_radio_prompts"] == len(hashes - procedural_radio)
        procedural_radio.update(hashes)
        assert audit["unique_case_seeds"] == 4 and audit["unique_gate_variant_footprints"] == 8
        for case in cases:
            variants = set(case_footprints(case))
            assert case["split"] == "train" and case["seed"] not in seeds and len(variants) == 2
            assert variants.isdisjoint(footprints)
            seeds.add(case["seed"])
            footprints.update(variants)
    assert len(seeds) == len(set(fixed["seeds"])) + 48


def test_hard_cases_allow_reference_delivery_but_charge_a_blocked_turn(fixed):
    generator = ProceduralCases(fixed, seed=9)
    batch = generator.generate(update=1, count=4, difficulty=3)
    assert batch["audit"]["closed_cases"] == len(batch["cases"])
    index = build_prompt_index(batch["cases"])
    for case in batch["cases"]:
        assert case["complexity"]["closure_detour_steps"] >= 4
        for blocked_probe in (False, True):
            environment = DeliveryEnv(case["map_row"], case["settings"], deadline_buffer_ticks=18)
            for _ in range(2):
                environment.step(environment.reference_action())
            if blocked_probe:
                event = environment.step(case["complexity"]["open_first"])
                assert event["blocked"]
            while not environment.done:
                verify_prompt_split(environment.observe(), "train", index)
                environment.step(environment.reference_action())
            assert environment.success is not blocked_probe
