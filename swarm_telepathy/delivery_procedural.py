"""Generate reproducible, disjoint procedural delivery cases for online updates."""

import argparse
import json
from hashlib import sha256
from itertools import islice
from pathlib import Path

from .delivery_data import build_prompt_index, case_candidates, case_footprints, case_prompt_surface
from .mission_data import read_jsonl

_SCHEMA_VERSION = 1
# Fraction of closed layouts, minimum actual route, minimum closure detour, and
# spare physics ticks beyond immediate reference delivery.
_LEVELS = ((0, 5, 2, 100), (2, 6, 2, 72), (3, 8, 2, 48), (4, 10, 4, 24))
_NAMESPACE = 1 << 62
_DIGEST_LENGTH = 64
_MAX_SEED_PROBES = 256


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def build_procedural_exclusions(fixed_cases):
    """Return a hash-only exclusion inventory so training need not read held-out cases."""
    cases = tuple(fixed_cases)
    if {case["split"] for case in cases} != {"train", "development", "test"}:
        raise ValueError("Provide the complete fixed train, development, and test registration")
    index = build_prompt_index(cases)
    seeds = set()
    footprints = set()
    for case in cases:
        seeds.add(case["seed"] if "seed" in case else case["settings"]["seed"])
        footprints.update(case_footprints(case))
    return {
        "version": _SCHEMA_VERSION,
        "seeds": sorted(seeds),
        "footprints": sorted(footprints),
        "radio": sorted(index["radio"]),
        "fixed_case_count": len(cases),
    }


def _valid_hash(value):
    return isinstance(value, str) and len(value) == _DIGEST_LENGTH and all(c in "0123456789abcdef" for c in value)


def _unique_values(values, predicate):
    if (
        not isinstance(values, list)
        or not all(predicate(value) for value in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("Procedural state inventory contains invalid or duplicate values")
    return set(values)


def _seed_value(value):
    return type(value) is int and 0 <= value < 1 << 63


def _spawn_seed(master_seed, update, case_index, probe):
    # Keep procedural seeds in a signed-64-bit namespace above ordinary fixed seed ranges.
    digest = int(_digest([master_seed, update, case_index, probe])[:16], 16)
    return _NAMESPACE | (digest & (_NAMESPACE - 1))


def _configure_case(case, closed, level):
    _, min_route, min_detour, slack = _LEVELS[level]
    shape = case["complexity"]
    steps = shape["closed_steps"] if closed else shape["open_steps"]
    detour = shape["closed_steps"] - shape["open_steps"]
    if steps < min_route or detour < min_detour:
        return False
    case["settings"]["changed"] = closed
    case["settings"]["deadline_step"] = 46 + 30 * steps + 105 + slack
    case["complexity"].update(route_steps=steps, closure_detour_steps=detour, deadline_slack_ticks=slack)
    return True


class ProceduralCases:
    """Allocate fresh geometry and track deterministic continuation across updates."""

    def __init__(self, exclusions, *, seed, first_update=1):
        if not _seed_value(seed) or type(first_update) is not int or first_update < 0:
            raise ValueError("Use a nonnegative first update and a signed-64-bit master seed")
        if (
            not isinstance(exclusions, dict)
            or set(exclusions) != {"version", "seeds", "footprints", "radio", "fixed_case_count"}
            or exclusions["version"] != _SCHEMA_VERSION
        ):
            raise ValueError("Use a compatible procedural exclusion inventory")
        if type(exclusions["fixed_case_count"]) is not int or exclusions["fixed_case_count"] < 1:
            raise ValueError("The fixed exclusion inventory may not be empty")
        self._fixed_seeds = _unique_values(exclusions["seeds"], _seed_value)
        self._fixed_footprints = _unique_values(exclusions["footprints"], _valid_hash)
        self._fixed_radio = _unique_values(exclusions["radio"], _valid_hash)
        if not self._fixed_seeds or not self._fixed_footprints or not self._fixed_radio:
            raise ValueError("Fixed seeds, geometry, and radio exclusions are required")
        self._fixed_sha256 = _digest(exclusions)
        self._seed = seed
        self._next_update = self._first_update = first_update
        self._seeds = set()
        self._footprints = set()
        self._radio = set()

    def generate(self, *, update, count, difficulty, closed_quarters=None):
        """Generate the next update's case rows and an audit of effective prompt diversity."""
        if type(update) is not int or update != self._next_update:
            raise ValueError(f"Expected procedural update {self._next_update}")
        if type(count) is not int or count < 1 or type(difficulty) is not int or not 0 <= difficulty < len(_LEVELS):
            raise ValueError("Use a positive case count and difficulty in 0..3")
        cases = []
        footprints = set()
        seeds = set()
        radio = set()
        repeats = 0
        if closed_quarters is None:
            closed_quarters = _LEVELS[difficulty][0]
        if type(closed_quarters) is not int or not 0 <= closed_quarters <= 4:
            raise ValueError("Provide the closed-gate fraction in quarters from 0 to 4")
        for slot in range(count):
            closed = (slot + update) % 4 < closed_quarters
            case, shape, messages = self._pick(update, slot, closed, difficulty, seeds, footprints, radio)
            case_prompt_surface(case)
            repeats += sum(key in self._radio or key in radio for key in messages)
            cases.append(case)
            seeds.add(case["seed"])
            footprints.update(shape)
            radio.update(messages)
        audit = {
            "update": update,
            "difficulty": difficulty,
            "cases": len(cases),
            "case_seeds": [case["seed"] for case in cases],
            "unique_case_seeds": len(seeds),
            "unique_gate_variant_footprints": len(footprints),
            "unique_radio_prompts": len(radio),
            "repeat_radio_prompts": repeats,
            "new_radio_prompts": len(radio - self._radio),
            "closed_cases": sum(case["settings"]["changed"] for case in cases),
            "route_steps": [case["complexity"]["route_steps"] for case in cases],
            "fixed_exclusion_sha256": self._fixed_sha256,
        }
        self._seeds.update(seeds)
        self._footprints.update(footprints)
        self._radio.update(radio)
        self._next_update += 1
        return {"cases": cases, "audit": audit}

    def state_dict(self):
        """Return JSON-safe allocation state for the next update."""
        return {
            "version": _SCHEMA_VERSION,
            "fixed_exclusion_sha256": self._fixed_sha256,
            "master_seed": self._seed,
            "first_update": self._first_update,
            "next_update": self._next_update,
            "case_seeds": sorted(self._seeds),
            "footprints": sorted(self._footprints),
            "radio": sorted(self._radio),
        }

    def load_state_dict(self, state):
        """Restore an allocation checkpoint after checking its seed and exclusions."""
        current = self.state_dict()
        if (
            not isinstance(state, dict)
            or set(state) != set(current)
            or any(
                state[key] != current[key]
                for key in ("version", "fixed_exclusion_sha256", "master_seed", "first_update")
            )
        ):
            raise ValueError("Procedural state does not match the fixed exclusions and seed")
        next_update = state["next_update"]
        seeds = _unique_values(state["case_seeds"], _seed_value)
        footprints = _unique_values(state["footprints"], _valid_hash)
        radio = _unique_values(state["radio"], _valid_hash)
        if (
            type(next_update) is not int
            or next_update < self._first_update
            or len(seeds) < next_update - self._first_update
            or bool(seeds) != (next_update > self._first_update)
            or any(seed < _NAMESPACE for seed in seeds)
            or len(footprints) != 2 * len(seeds)
            or len(radio) > 5 * len(seeds)
            or bool(radio) != bool(seeds)
            or not seeds.isdisjoint(self._fixed_seeds)
            or not footprints.isdisjoint(self._fixed_footprints)
            or not radio.isdisjoint(self._fixed_radio)
        ):
            raise ValueError("Invalid procedural continuation state")
        self._next_update = next_update
        self._seeds, self._footprints, self._radio = seeds, footprints, radio

    def _pick(self, update, slot, closed, difficulty, batch_seeds, batch_footprints, batch_radio):
        fallback = None
        for probe in range(_MAX_SEED_PROBES):
            seed = _spawn_seed(self._seed, update, slot, probe)
            if seed in self._fixed_seeds or seed in self._seeds or seed in batch_seeds:
                continue
            # Bound work per seed. The next probe deterministically gets an independent seed.
            candidates = case_candidates("train", slot + update, seed=seed)
            for candidate in islice(candidates, 8):
                if not _configure_case(candidate, closed, difficulty):
                    continue
                open_shape, closed_shape = case_footprints(candidate)
                shapes = {open_shape, closed_shape}
                if len(shapes) != 2 or any(
                    not shapes.isdisjoint(occupied)
                    for occupied in (self._fixed_footprints, self._footprints, batch_footprints)
                ):
                    continue
                messages, _ = case_prompt_surface(candidate, verify_carrier=False)
                if not messages.isdisjoint(self._fixed_radio):
                    continue
                candidate.update(
                    source="synthetic_procedural_grid",
                    procedural_update=update,
                    procedural_slot=slot,
                    procedural_difficulty=difficulty,
                    footprints=sorted(shapes),
                    geometry_sha256=open_shape,
                )
                overlap = sum(key in self._radio or key in batch_radio for key in messages)
                if overlap == 0:
                    return candidate, shapes, messages
                if fallback is None or overlap < fallback[0]:
                    fallback = overlap, (candidate, shapes, messages)
            if fallback is not None and probe >= 3:
                return fallback[1]
        if fallback is not None:
            return fallback[1]
        raise RuntimeError(f"No split-safe procedural geometry found for update {update}, slot {slot}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, action="append", required=True, help="Audited case JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Hash-only exclusion inventory output")
    args = parser.parse_args()
    inventory = build_procedural_exclusions(case for path in args.fixed for case in read_jsonl(path))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
