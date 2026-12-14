"""Generate scripted counterfactual trajectories and disjoint evaluation scenarios."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from . import simulator as sim

TRAIN_SEED = 1559
EVAL_SEEDS = (13, 37, 71)
TRAIN_MODES = ("code", "text")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=True) + "\n")


def read_rows(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def scene_from_row(row):
    branches = []
    for branch in row["branches"]:
        readings = tuple(sim.Reading(**reading) for reading in branch["readings"])
        branches.append(sim.Branch(**{**branch, "readings": readings}))
    return sim.Scene(**{**row, "branches": tuple(branches)})


def group(prompt, candidates, key, role, channel):
    return {
        "id": key,
        "role": role,
        "channel": channel,
        "prompt": prompt,
        "completions": [[{"role": "assistant", "content": text}] for text, _ in candidates],
        "rewards": [round(reward, 6) for _, reward in candidates],
    }


def branch_reports(scene, branch, protocol, action):
    return sim.transmit(scene, branch, protocol, action)[0]


def scout_candidates(scene, branch, protocol, others):
    actions = [(0, 0), *((priority, count) for priority in sim.PRIORITIES for count in (1, 2))]
    results = []
    for action in actions:
        own, used = sim.transmit(scene, branch, protocol, action)
        reports = others + own
        outcome = sim.mission_score(scene, protocol, reports, sim.best_dispatch(scene, protocol, reports))
        priority, count = action
        grounded = 0.35 if priority == branch.priority else -0.5
        overflow = int(bool(priority) and count * sim.packet_bytes(protocol, priority) > scene.budget)
        reward = outcome + grounded - 0.05 * used / scene.budget - 0.14 * overflow
        results.append((sim.scout_text(protocol, action), reward))
    return results


def dispatch_candidates(scene, protocol, reports):
    actions = [("", 0), *((branch.site, n) for branch in scene.branches for n in sim.PRIORITIES)]
    best = sim.best_dispatch(scene, protocol, reports)
    return [
        (
            sim.dispatch_text(action),
            sim.mission_score(scene, protocol, reports, action) + (0.25 if action == best else 0),
        )
        for action in actions
    ]


def generate_training(scenes, modes, seed):
    rng = random.Random(seed)
    for scene in scenes:
        for protocol in modes:
            expert = {
                b.site: branch_reports(scene, b, protocol, sim.expert_scout(scene, b, protocol))
                for b in scene.branches
            }
            for branch in scene.branches:
                others = [report for site, reports in expert.items() if site != branch.site for report in reports]
                candidates = scout_candidates(scene, branch, protocol, others)
                rng.shuffle(candidates)
                yield group(
                    sim.scout_prompt(scene, branch, protocol),
                    candidates,
                    f"{scene.id}-{protocol}-{branch.site}",
                    "scout",
                    protocol,
                )

            reports = [report for group_reports in expert.values() for report in group_reports]
            # Include receiver states caused by under-transmitting scouts, without changing the radio.
            if rng.random() < 0.35:
                reports = [report for report in reports if rng.random() < 0.65]
            candidates = dispatch_candidates(scene, protocol, reports)
            rng.shuffle(candidates)
            yield group(
                sim.dispatch_prompt(scene, protocol, reports),
                candidates,
                f"{scene.id}-{protocol}-dispatch",
                "dispatcher",
                protocol,
            )


def generate_sft(scenes, modes):
    """Teach the exact radio grammar and a grounded dispatcher on train scenes."""
    for scene in scenes:
        for protocol in modes:
            reports = []
            for branch in scene.branches:
                action = sim.expert_scout(scene, branch, protocol)
                reports.extend(sim.transmit(scene, branch, protocol, action)[0])
                yield {
                    "id": f"{scene.id}-{protocol}-{branch.site}",
                    "messages": sim.scout_prompt(scene, branch, protocol)
                    + [{"role": "assistant", "content": sim.scout_text(protocol, action)}],
                }
            yield {
                "id": f"{scene.id}-{protocol}-dispatch",
                "messages": sim.dispatch_prompt(scene, protocol, reports)
                + [{"role": "assistant", "content": sim.dispatch_text(sim.best_dispatch(scene, protocol, reports))}],
            }


def evaluation_scenes(split, seed, n, grid):
    for index in range(n):
        for loss, budget in grid:
            scene = sim.make_scene(split, seed, index, loss=loss, budget=budget)
            # Keep impairment grids paired across underlying scenarios.
            yield asdict(scene)


def merge_rewards(source, scored, weight):
    def key(row):
        return json.dumps(row["prompt"], sort_keys=True, ensure_ascii=True)

    scores = {}
    for row in scored:
        prompt_key = key(row)
        if prompt_key in scores:
            raise ValueError("White Circle scoring returned a duplicate prompt")
        if len(row["completions"]) != len(row["rewards"]):
            raise ValueError("White Circle returned misaligned completions and rewards")
        scores[prompt_key] = {
            json.dumps(c, sort_keys=True): r for c, r in zip(row["completions"], row["rewards"], strict=False)
        }
    for row in source:
        # A policy ablation changes dispatcher rewards only.
        if row["role"] == "scout":
            yield row
            continue
        policy_scores = scores.pop(key(row), {})
        rewards = []
        for completion, reward in zip(row["completions"], row["rewards"], strict=False):
            policy_score = policy_scores.get(json.dumps(completion, sort_keys=True))
            if policy_score is None or not 0 <= policy_score <= 1:
                raise ValueError(f"{row['id']} needs a valid White Circle score for every completion")
            rewards.append(round(reward + weight * policy_score, 6))
        yield {**row, "rewards": rewards}
    if scores:
        raise ValueError("White Circle scores include unexpected prompts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/swarm_telepathy"))
    parser.add_argument("--train-scenes", type=int, default=500)
    parser.add_argument("--eval-scenes", type=int, default=64)
    parser.add_argument("--modes", choices=("both", *TRAIN_MODES), default="both")
    parser.add_argument("--whitecircle-scored", type=Path)
    parser.add_argument("--policy-weight", type=float, default=0.25)
    args = parser.parse_args()
    if min(args.train_scenes, args.eval_scenes) < 1:
        parser.error("scene counts must be positive")
    if not 0 <= args.policy_weight <= 1:
        parser.error("--policy-weight must be between 0 and 1")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.whitecircle_scored:
        rows = list(
            merge_rewards(read_rows(args.out / "train.jsonl"), read_rows(args.whitecircle_scored), args.policy_weight)
        )
        write_rows(args.out / "train_with_whitecircle.jsonl", rows)
        return

    scenes = [sim.make_scene("train", TRAIN_SEED, i) for i in range(args.train_scenes)]
    modes = TRAIN_MODES if args.modes == "both" else (args.modes,)
    rows = list(generate_training(scenes, modes, TRAIN_SEED))
    # Keep one group per distinct prompt per role. This also makes White Circle joins auditable.
    by_prompt = {}
    for row in rows:
        by_prompt.setdefault(json.dumps(row["prompt"], sort_keys=True), row)
    rows = list(by_prompt.values())
    sft_rows = {}
    for row in generate_sft(scenes, modes):
        prompt = json.dumps(row["messages"][:-1], sort_keys=True)
        sft_rows.setdefault(prompt, row)
    write_rows(args.out / "train_scenes.jsonl", map(asdict, scenes))
    write_rows(args.out / "train.jsonl", rows)
    write_rows(args.out / "sft_train.jsonl", sft_rows.values())
    write_rows(
        args.out / "whitecircle_input.jsonl",
        ({"prompt": row["prompt"], "completions": row["completions"]} for row in rows if row["role"] == "dispatcher"),
    )
    grid = [(loss, budget) for loss in (0.0, 0.25, 0.5, 0.75) for budget in (6, 12)]
    for split in ("heldout", "fresh"):
        write_rows(
            args.out / f"{split}.jsonl",
            (scene for seed in EVAL_SEEDS for scene in evaluation_scenes(split, seed, args.eval_scenes, grid)),
        )
    print(  # noqa: T201
        f"{len(rows)} training groups and {len(sft_rows)} SFT rows "
        f"from {len(scenes)} scripted four-robot scenarios"
    )


if __name__ == "__main__":
    main()
