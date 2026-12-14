"""Replay archived Isaac and Gazebo dispatches against the grid proxy and report measured agreement."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .delivery_env import DeliveryEnv


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _native_reason(outcome):
    reason = outcome["terminal_reason"]
    if outcome["success"]:
        return "delivered"
    if "deadline" in reason:
        return "deadline"
    if "rejected delivery" in reason:
        return "wrong_dock"
    return reason


def _cohort(root, engine, folder):
    files = [folder / "decisions.jsonl", folder / "outcomes.jsonl"]
    decisions, outcomes = (_lines(p) for p in files)
    settings, maps, movements = {}, {}, {}
    if engine == "gazebo":
        files.extend([folder / "layouts.json", folder / "movement_events.jsonl"])
        for layout in json.loads(files[2].read_text()):
            for condition in layout["conditions"]:
                key = layout["geometry_id"] + "-" + condition
                maps[key] = layout
                settings[key] = dict(layout["settings"], seed=layout["seed"], changed=condition == "closed")
        movements = {(m["episode_id"], m["move_index"]): m for m in _lines(files[3])}
    else:
        files.append(folder / "job.json")
        source = root / engine / "cohorts" / json.loads(files[2].read_text())["cohort"]
        files.extend([source / "maps.json", source / "settings.json"])
        maps = {r["map_id"]: r for r in json.loads(files[3].read_text())}
        settings = json.loads(files[4].read_text())
    by_episode = defaultdict(dict)
    for decision in decisions:
        by_episode[decision["episode_id"]][decision["id"]] = decision
    counts, records = Counter(), []
    timings = []
    for outcome in outcomes:
        episode = outcome["episode_id"]
        key = outcome["layout_id"]
        env = DeliveryEnv(maps[key], settings[key])
        last = None
        for decision_id in outcome["decision_ids"]:
            row = by_episode[episode][decision_id]
            counts["native_decisions"] += 1
            if env.done:
                continue
            counts["comparable_decisions"] += 1
            movement = movements.get((episode, env.moves + 1)) if row["role"] == "carrier" else None
            if engine == "gazebo" and not movement:
                cell = maps[key]["start"] if row["role"] != "carrier" else None
            else:
                cell = movement["from"] if movement else row["cell"]
            if cell is not None:
                counts["observed_cells"] += 1
                counts["cell_role_matches"] += tuple(cell) == env.cell and row["role"] == env.role
            counts["reference_action_matches"] += row["reference_given_input"] == env.reference_action()
            counts["menu_matches"] += env.observe()["allowed_actions"] == row.get("request", row)["allowed_actions"]
            if row["role"] == "explorer":
                counts["explorer_prompts"] += 1
                counts["exact_explorer_prompt_matches"] += env.observe()["messages"] == row["messages"]
            if row.get("feedback") and last:
                counts["observed_effects"] += 1
                counts["blocked_or_moved_matches"] += last["blocked"] == row["feedback"]["result"].startswith(
                    "blocked"
                )
            last = env.step(row["action"])
            if movement:
                counts["observed_effects"] += 1
                counts["blocked_or_moved_matches"] += last["blocked"] == movement["range_geometry"]["blocked"]
        reason = _native_reason(outcome)
        counts["episodes"] += 1
        counts["native_terminal_replayed"] += env.done
        counts["same_terminal_reason"] += env.reason == reason
        counts["native_deliveries"] += outcome["success"]
        counts["proxy_deliveries"] += env.success
        timings.append(env.tick - outcome["terminal_step"])
        records.append(
            {
                "episode": episode,
                "layout": key,
                "native_reason": reason,
                "proxy_reason": env.reason,
                "native_moves": outcome["moves"],
                "proxy_moves": env.moves,
                "native_terminal_tick": outcome["terminal_step"],
                "proxy_tick_at_trace_end": env.tick,
            }
        )
    return {
        "counts": counts,
        "episodes": records,
        "proxy_minus_native_last_tick_range": [min(timings), max(timings)],
        "inputs_sha256": {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Step-feedback archive containing gazebo/ and isaac/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {
        "units": {
            "coordinates": "zero-based row,column",
            "cell_width_m": 0.6,
            "clock": "nominal 60 Hz simulation ticks",
            "move_ticks": 30,
            "settle_ticks": 105,
            "acquisition": "Analytic beacon center and gate height in proxy. Native observations from recorded scene sensors.",
        },
        "cohorts": {},
    }
    for engine in ("isaac", "gazebo"):
        folders = ["heldout/reference", "heldout/frozen", "heldout/selected"]
        folders.extend(
            ["validation/frozen-hybrid", "validation/selected-hybrid"]
            if engine == "isaac"
            else ["validation/reference", "validation/frozen", "validation/selected"]
        )
        for folder in folders:
            key = f"{engine}/{folder}"
            data = _cohort(args.archive, engine, args.archive / key)
            report["cohorts"][key] = data
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
