"""Generate and audit disjoint synthetic delivery cases and successful expert traces."""

import argparse
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .delivery_env import DeliveryEnv, distances_to
from .delivery_evaluation import prompt_sha256 as prompt_key
from .delivery_map import MOVES, displayed_cells, displayed_grid, post_pickup_grid
from .delivery_map import known_blocked_reason as known_blocked_reason
from .mission_data import write_jsonl

SPLIT_SEEDS = {"train": 135401, "development": 145401, "test": 155401}
DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")
BAYS = ("AMBER", "COBALT", "JADE", "IVORY")
ROLES = ("scout", "explorer", "carrier")
BASELINES = ("expert", "frequency", "scout-expert", "radio-expert", "gate-blind-carrier")


def grid_footprint(grid):
    """Return one translation-, rotation-, and reflection-invariant walkable footprint."""
    points = [(row, col) for row, line in enumerate(grid) for col, value in enumerate(line) if value == "."]
    options = []
    for swap in (False, True):
        for row_sign in (-1, 1):
            for col_sign in (-1, 1):
                rotated = [(row_sign * (c if swap else r), col_sign * (r if swap else c)) for r, c in points]
                row_min = min(r for r, _ in rotated)
                col_min = min(c for _, c in rotated)
                options.append(sorted((r - row_min, c - col_min) for r, c in rotated))
    return sha256(json.dumps(min(options), separators=(",", ":")).encode()).hexdigest()


def _neighbors(grid, cell):
    for action, (dr, dc) in MOVES.items():
        row, col = cell[0] + dr, cell[1] + dc
        if 0 <= row < len(grid) and 0 <= col < len(grid[row]) and grid[row][col] == ".":
            yield action, (row, col)


def _first_moves(grid, current, distances):
    if current not in distances:
        return ()
    return tuple(
        direction for direction, cell in _neighbors(grid, current) if distances.get(cell) == distances[current] - 1
    )


def _closed_grid(grid, gate):
    row, col = gate
    closed = list(grid)
    closed[row] = grid[row][:col] + "#" + grid[row][col + 1 :]
    return closed


def _sector(cell):
    row, col = (index - 4 for index in cell)
    if abs(row) == abs(col):
        return None
    if abs(row) > abs(col):
        return 0 if row < 0 else 2
    return 3 if col < 0 else 1


def case_candidates(split, index, *, seed=None):
    """Yield deterministic candidate layouts before any split or curriculum filtering."""
    if seed is None:
        seed = SPLIT_SEEDS[split] + index
    rng = random.Random(seed)
    side = index % 4
    case_id = f"delivery-{seed}"
    closed = (index % 2 + index // 4) % 2 == 1
    for attempt in range(1, 2001):
        density = rng.uniform(0.60, 0.71)
        grid = [
            "".join("." if 1 <= r <= 7 and 1 <= c <= 7 and rng.random() < density else "#" for c in range(9))
            for r in range(9)
        ]
        floors = [(r, c) for r in range(1, 8) for c in range(1, 8) if grid[r][c] == "."]
        if len(floors) < 21:
            continue
        rng.shuffle(floors)
        goals = [cell for cell in floors if _sector(cell) == side]
        for goal in goals:
            open_distances = distances_to(grid, goal)
            for start in floors[:8]:
                if not 5 <= open_distances.get(start, 0) <= 12:
                    continue
                openings = _first_moves(grid, start, open_distances)
                if len(openings) != 1:
                    continue
                gate = dict(_neighbors(grid, start))[openings[0]]
                blocked = _closed_grid(grid, gate)
                blocked_distances = distances_to(blocked, goal)
                if not open_distances[start] + 2 <= blocked_distances.get(start, 0) <= 18:
                    continue
                detours = _first_moves(blocked, start, blocked_distances)
                if len(detours) != 1:
                    continue
                reachable = distances_to(blocked, start)
                dock_cells = []
                for direction in range(4):
                    cells = [
                        cell for cell in floors if _sector(cell) == direction and 4 <= reachable.get(cell, 0) <= 19
                    ]
                    if not cells:
                        break
                    dock_cells.append(goal if direction == side else rng.choice(cells))
                if len(dock_cells) != len(DIRECTIONS):
                    continue
                names = list(BAYS)
                rng.shuffle(names)
                target_name = BAYS[(index + index // 4) % 4]
                name_index = names.index(target_name)
                names[name_index], names[side] = names[side], names[name_index]
                longest = max(reachable[cell] for cell in dock_cells)
                yield {
                    "case_id": case_id,
                    "split": split,
                    "geometry_id": case_id,
                    "source": "synthetic_grid",
                    "seed": seed,
                    "generation_attempt": attempt,
                    "map_row": {"map_id": case_id, "prior": grid, "start": list(start), "update": list(gate)},
                    "settings": {
                        "seed": seed,
                        "base_heading": rng.randrange(4),
                        "turn_clockwise_quarters": rng.choice((-2, -1, 1, 2)),
                        "explorer_heading": rng.randrange(4),
                        "target_direction": side,
                        "first_dir": (side + rng.randrange(1, 4)) % 4,
                        "bays": {
                            direction: {"bay": name, "cell": list(cell)}
                            for direction, name, cell in zip(DIRECTIONS, names, dock_cells, strict=True)
                        },
                        "changed": closed,
                        "deadline_step": 45 + 105 + 70 + 32 * longest,
                        "move_budget": 36,
                        "gate_height_m": round(rng.uniform(0.60, 1.0), 3),
                        "gate_sensor_z_m": round(rng.uniform(1.35, 1.64), 3),
                    },
                    "complexity": {
                        "open_steps": open_distances[start],
                        "closed_steps": blocked_distances[start],
                        "open_first": openings[0],
                        "closed_first": detours[0],
                    },
                }


def _env(case):
    return DeliveryEnv(case["map_row"], case["settings"])


def case_footprints(case):
    """Hash the open and closed variants of a registered case modulo planar symmetry."""
    grid = case["map_row"]["prior"]
    closed = _closed_grid(grid, case["map_row"]["update"])
    return grid_footprint(grid), grid_footprint(closed)


def _observed_grid_key(grid):
    return sha256("\n".join(grid).encode()).hexdigest()


def case_prompt_surface(case, *, verify_carrier=True):
    """Enumerate reachable radio prompts and optionally verify immutable carrier grid rendering."""
    initial = _env(case).observe()
    radio = {prompt_key(initial["messages"])}
    grid = tuple(case["map_row"]["prior"])
    for bearing in initial["allowed_actions"]:
        explorer = _env(case)
        explorer.step(bearing)
        observation = explorer.observe()
        radio.add(prompt_key(observation["messages"]))
        for station in observation["allowed_actions"] if verify_carrier else ():
            carrier = _env(case)
            carrier.step(bearing)
            carrier.step(station)
            if displayed_grid(carrier.observe()) != grid:
                raise ValueError("Initial carrier prompt omits or changes the immutable prior grid")
    return radio, grid


def build_cases(counts):
    """Allocate whole geometry groups and reject every cross-split radio prompt collision."""
    if set(counts) != SPLIT_SEEDS.keys() or any(type(value) is not int or value < 1 for value in counts.values()):
        raise ValueError("All three splits require a positive integer scene count")
    footprints = set()
    other_radio = set()
    result = {}
    for split in SPLIT_SEEDS:
        cases = []
        split_radio = set()
        for index in range(counts[split]):
            for case in case_candidates(split, index):
                shapes = set(case_footprints(case))
                if len(shapes) != 2 or not shapes.isdisjoint(footprints):
                    continue
                radio, _ = case_prompt_surface(case)
                if not radio.isdisjoint(other_radio) or not radio.isdisjoint(split_radio):
                    continue
                case["footprints"] = sorted(shapes)
                case["geometry_sha256"] = case_footprints(case)[0]
                cases.append(case)
                footprints.update(shapes)
                split_radio.update(radio)
                break
            else:
                raise RuntimeError(f"No split-disjoint layout available for {split}/{index}")
        other_radio.update(split_radio)
        result[split] = cases
    return result


def build_prompt_index(cases):
    """Index all radio observations and immutable carrier grids across registered splits."""
    index = {"radio": {}, "carrier": {}}
    footprint_owners = {}
    seen_ids = set()
    for case in cases:
        split = case["split"]
        if (split not in SPLIT_SEEDS and split not in {"selection", "confirmation"}) or case["case_id"] in seen_ids:
            raise ValueError(f"Unknown split or duplicate case ID for {case['case_id']!r}")
        seen_ids.add(case["case_id"])
        radio, grid = case_prompt_surface(case)
        for shape in set(case_footprints(case)):
            owner = footprint_owners.setdefault(shape, split)
            if owner != split:
                raise ValueError("A geometry footprint crosses the delivery split boundary")
        for key in radio:
            if index["radio"].setdefault(key, split) != split:
                raise ValueError("A reachable radio prompt crosses the delivery split boundary")
        if index["carrier"].setdefault(_observed_grid_key(grid), split) != split:
            raise ValueError("A carrier grid crosses the delivery split boundary")
    return index


def verify_prompt_split(observation, split, index):
    """Reject an online prompt that violates the registered split's exact coverage."""
    role = observation["role"]
    if role == "carrier":
        owner = index["carrier"].get(_observed_grid_key(displayed_grid(observation)))
    elif role in ("scout", "explorer"):
        owner = index["radio"].get(prompt_key(observation["messages"]))
    else:
        raise ValueError(f"Unknown delivery role {role!r}")
    if owner != split:
        raise ValueError(f"Observed {role} prompt is not registered for split {split!r}")


def _expert_rollout(case, index, blocked_prefix=False):
    env = _env(case)
    steps = []
    while not env.done:
        observation = env.observe()
        verify_prompt_split(observation, case["split"], index)
        probe = blocked_prefix and observation["role"] == "carrier" and env.moves == 0
        action = case["complexity"]["open_first"] if probe else env.reference_action()
        if action not in observation["allowed_actions"]:
            raise ValueError(f"Expert has no valid {observation['role']} action in {case['case_id']}")
        result = env.step(action)
        if probe and not result.get("blocked"):
            raise ValueError(f"Recovery prefix was not blocked in {case['case_id']}")
        steps.append(
            {
                "case_id": case["case_id"],
                "split": case["split"],
                "decision_index": len(steps),
                "geometry_id": case["geometry_id"],
                "geometry_sha256": case["geometry_sha256"],
                "role": observation["role"],
                "messages": observation["messages"],
                "prompt_sha256": prompt_key(observation["messages"]),
                "allowed_actions": observation["allowed_actions"],
                "action": action,
                "transition": result,
                "sft_eligible": not probe,
                "trajectory": "blocked-recovery" if blocked_prefix else "expert",
            }
        )
    if not env.success:
        raise ValueError(f"Expert failed {case['case_id']} with terminal reason {env.reason!r}")
    return steps


def _action_counts(rows):
    counts = {role: Counter() for role in ROLES}
    for row in rows:
        counts[row["role"]][row["action"]] += 1
    return {role: dict(sorted(actions.items())) for role, actions in counts.items()}


def _sft_rows(rows):
    targets = {}
    for row in rows:
        if not row["sft_eligible"]:
            continue
        key = row["prompt_sha256"]
        action = row["action"]
        if key in targets:
            if targets[key] != action:
                raise ValueError("An exact expert prompt has conflicting action labels")
            continue
        targets[key] = action
        yield {"messages": [*row["messages"], {"role": "assistant", "content": action}]}


def build_memory_demonstrations(train_cases, original_sft_rows, *, prompt_version="v2"):
    """Replay the original train demonstrations and verify every v1 prompt and label before converting it."""
    if not train_cases or any(case["split"] != "train" for case in train_cases):
        raise ValueError("Memory demonstration replay requires only training cases")
    index = build_prompt_index(train_cases)
    versions = {}
    for recovery in (False, True):
        for case in train_cases:
            if recovery and not case["settings"]["changed"]:
                continue
            env = DeliveryEnv(case["map_row"], case["settings"], prompt_version=prompt_version)
            for step in _expert_rollout(case, index, blocked_prefix=recovery):
                obs = env.observe()
                if step["sft_eligible"]:
                    key = step["prompt_sha256"]
                    label = {"role": "assistant", "content": step["action"]}
                    if obs["role"] in ("scout", "explorer") and obs["messages"] != step["messages"]:
                        raise ValueError(f"{prompt_version} changed a radio prompt during demonstration replay")
                    versions.setdefault(key, ([*step["messages"], label], [*obs["messages"], label]))
                env.step(step["action"])
    converted = []
    for row in original_sft_rows:
        key = prompt_key(row["messages"][:-1])
        pair = versions.pop(key, None)
        if pair is None or pair[0] != row["messages"]:
            raise ValueError(f"Original demonstration differs from the training replay at {key}")
        converted.append({**row, "messages": pair[1]})
    if versions:
        raise ValueError("Original demonstrations omit eligible training replay states")
    return converted


def _baseline_action(name, env, observation, calibration):
    role = observation["role"]
    if (
        name in ("expert", "gate-blind-carrier")
        or (name == "scout-expert" and role == "scout")
        or (name == "radio-expert" and role in ("scout", "explorer"))
    ):
        return env.reference_action()
    counts = calibration[role]
    return min(observation["allowed_actions"], key=lambda action: (-counts.get(action, 0), action))


def accepted_carrier_moves(observation):
    """Return all equally short moves to the dispatched dock on the displayed post-pickup graph."""
    cell, goal = displayed_cells(observation)
    grid = post_pickup_grid(observation)
    choices = _first_moves(grid, cell, distances_to(grid, goal))
    if not choices:
        raise ValueError("Carrier decision has no shortest move toward the dispatched dock")
    return choices


def _gate_blind_action(observation):
    cell, goal = displayed_cells(observation)
    grid = displayed_grid(observation)
    moves = _first_moves(grid, cell, distances_to(grid, goal))
    return moves[0] if moves else observation["allowed_actions"][0]


def _baselines(cases, index, calibration):
    reports = {}
    for name in BASELINES:
        deliveries = 0
        terminal = Counter()
        agreement = Counter()
        attempted = Counter()
        for case in cases:
            env = _env(case)
            while not env.done:
                observation = env.observe()
                verify_prompt_split(observation, case["split"], index)
                role = observation["role"]
                expected = env.reference_action()
                action = (
                    _gate_blind_action(observation)
                    if name == "gate-blind-carrier" and role == "carrier"
                    else _baseline_action(name, env, observation, calibration)
                )
                attempted[role] += 1
                agreement[role] += action == expected
                env.step(action)
            deliveries += env.success
            terminal[env.reason] += 1
        reports[name] = {
            "cases": len(cases),
            "deliveries": deliveries,
            "terminal_reasons": dict(terminal),
            "role_decisions": dict(attempted),
            "reference_agreement_given_input": dict(agreement),
        }
    return reports


def _case_panel(case, index):
    known = set()
    grid = case["map_row"]["prior"]
    if case["settings"]["changed"]:
        grid = _closed_grid(grid, case["map_row"]["update"])
    case_id = case["case_id"]

    def panel_row(env, context, predecessor=None):
        observation = env.observe()
        verify_prompt_split(observation, "development", index)
        key = prompt_key(observation["messages"])
        if key in known:
            return None
        known.add(key)
        target = env.reference_action()
        alternatives = (
            _first_moves(grid, tuple(env.cell), distances_to(grid, displayed_cells(observation)[1]))
            if observation["role"] == "carrier"
            else (target,)
        )
        if target not in alternatives:
            raise ValueError(f"Reference action disagrees with role-local targets for {case_id}")
        return {
            "decision_id": f"{case_id}-{key[:16]}",
            "geometry_id": case["geometry_id"],
            "split": "development",
            "geometry_sha256": case["geometry_sha256"],
            "role": observation["role"],
            "messages": observation["messages"],
            "allowed_actions": observation["allowed_actions"],
            "target_action": target,
            "accepted_actions": list(alternatives),
            "context": context,
            "predecessor": predecessor,
            "prompt_sha256": key,
        }

    initial = _env(case)
    yield panel_row(initial, "survey")
    for bearing in initial.observe()["allowed_actions"]:
        relay = _env(case)
        relay.step(bearing)
        row = panel_row(relay, "scout-report", {"scout": bearing})
        if row is not None:
            yield row
    bearing = initial.reference_action()
    relay = _env(case)
    relay.step(bearing)
    for station in relay.observe()["allowed_actions"]:
        carrier = _env(case)
        carrier.step(bearing)
        carrier.step(station)
        row = panel_row(carrier, "relayed-destination", {"scout": bearing, "explorer": station})
        if row is not None:
            yield row
        valid_moves = dict(_neighbors(grid, carrier.cell))
        for action in carrier.observe()["allowed_actions"]:
            if action in valid_moves:
                continue
            recovering = _env(case)
            recovering.step(bearing)
            recovering.step(station)
            movement = recovering.step(action)
            if recovering.done or not movement["blocked"]:
                raise ValueError(f"Development recovery probe did not leave a reachable state in {case_id}")
            # Only the role-local prompt reaches inference. Predecessor links describe its source.
            row = panel_row(
                recovering,
                "post-block",
                {
                    "scout": bearing,
                    "explorer": station,
                    "blocked_action": action,
                    "attempted_cell": movement["attempted_cell"],
                },
            )
            if row is not None:
                yield row
        while not carrier.done:
            action = carrier.reference_action()
            carrier.step(action)
            if not carrier.done:
                row = panel_row(carrier, "in-motion", {"scout": bearing, "explorer": station})
                if row is not None:
                    yield row


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def build_package(out, counts):
    """Write all case splits, train/dev chat rows, and actual expert/baseline terminals."""
    splits = build_cases(counts)
    index = build_prompt_index(case for cases in splits.values() for case in cases)
    expert = {
        split: [row for case in cases for row in _expert_rollout(case, index)]
        for split, cases in splits.items()
        if split != "test"
    }
    recovery = {
        split: [
            row
            for case in splits[split]
            if case["settings"]["changed"]
            for row in _expert_rollout(case, index, blocked_prefix=True)
        ]
        for split in ("train", "development")
    }
    calibration = _action_counts(expert["development"])
    sft = {split: list(_sft_rows([*expert[split], *recovery[split]])) for split in recovery}
    coverage = _action_counts(expert["train"])
    expected = {"scout": set(DIRECTIONS), "explorer": set(BAYS), "carrier": set(MOVES)}
    if counts["train"] >= 4 and any(set(coverage[role]) != expected[role] for role in ROLES):
        raise ValueError("Expert training split did not cover the full action vocabulary")
    out.mkdir(parents=True, exist_ok=True)
    for split, cases in splits.items():
        write_jsonl(out / f"{split}_cases.jsonl", cases)
    for split, rows in sft.items():
        write_jsonl(out / f"sft_{split}.jsonl", rows)
    write_jsonl(out / "expert_trace.jsonl", (row for split in recovery for row in expert[split]))
    write_jsonl(out / "recovery_trace.jsonl", (row for rows in recovery.values() for row in rows))
    panel = [row for case in splits["development"] for row in _case_panel(case, index)]
    write_jsonl(out / "dev_decisions.jsonl", panel)
    _write_json(out / "prompt-index.json", index)
    _write_json(
        out / "baseline_scores.json",
        {
            "calibration_split": "development",
            "calibrated_action_counts": calibration,
            "policies": {"development": _baselines(splits["development"], index, calibration)},
        },
    )
    filenames = (
        *(f"{split}_cases.jsonl" for split in splits),
        "sft_train.jsonl",
        "sft_development.jsonl",
        "expert_trace.jsonl",
        "recovery_trace.jsonl",
        "dev_decisions.jsonl",
        "baseline_scores.json",
        "prompt-index.json",
    )
    files = [out / name for name in filenames]
    manifest = {
        "engine": "synthetic_grid",
        "provenance": "Procedurally authored 9x9 grid cases and synthetic delivery environment outputs",
        "source_sha256": {
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("delivery_data.py", "delivery_env.py", "delivery_evaluation.py")
        },
        "policy_evidence": "Actual synthetic environment transitions",
        "seed_starts": SPLIT_SEEDS,
        "splits": counts,
        "expert_rows": {split: len(rows) for split, rows in expert.items()},
        "recovery_rows": {split: len(rows) for split, rows in recovery.items()},
        "development_panel_rows": dict(Counter(row["context"] for row in panel)),
        "sft_rows": {split: len(rows) for split, rows in sft.items()},
        "train_action_counts": coverage,
        "registered_radio_prompt_count": len(index["radio"]),
        "registered_carrier_grid_count": len(index["carrier"]),
        "split_proof": (
            "All legal scout reports exhaustively enumerate the possible explorer prompts. Every carrier prompt "
            "includes the unchanging prior grid, checked at runtime. No registered radio prompt or carrier grid "
            "crosses splits, and open and closed geometry footprints are checked modulo planar symmetries."
        ),
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in files},
    }
    _write_json(out / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-scenes", type=int, default=24)
    parser.add_argument("--development-scenes", type=int, default=8)
    parser.add_argument("--test-scenes", type=int, default=8)
    args = parser.parse_args()
    build_package(
        args.out, {"train": args.train_scenes, "development": args.development_scenes, "test": args.test_scenes}
    )


if __name__ == "__main__":
    main()
