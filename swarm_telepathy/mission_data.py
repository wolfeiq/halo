"""Generate disjoint mission cases and role-conditioned Halo SFT rows."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .mission import Mission, make_case, scripted_action
from .mission_policy import action_messages, action_text

ROLES = ("scout", "explorer", "manipulator")
EVAL_SEEDS = (13, 37, 71)
TRAIN_SITES = {
    "a": {"seed": 1559, "loss": 0.0, "budget": 16, "max_delay": 0, "outage_ticks": ()},
    "b": {"seed": 1560, "loss": 0.5, "budget": 12, "max_delay": 1, "outage_ticks": ()},
    "c": {"seed": 1561, "loss": 0.25, "budget": 12, "max_delay": 2, "outage_ticks": (3, 4)},
}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def training_cases(site, scenes_per_site):
    if site not in (*TRAIN_SITES, "central"):
        raise ValueError(f"Unknown training site {site!r}")
    sites = TRAIN_SITES if site == "central" else {site: TRAIN_SITES[site]}
    for settings in sites.values():
        for index in range(scenes_per_site):
            yield make_case("train", settings["seed"], index, **{k: v for k, v in settings.items() if k != "seed"})


def evaluation_cases(split, scenes_per_seed, loss=0.5, budget=12, max_delay=1, outage_ticks=()):
    if split not in ("heldout", "fresh"):
        raise ValueError("Evaluation split must be heldout or fresh")
    for seed in EVAL_SEEDS:
        for index in range(scenes_per_seed):
            yield make_case(
                split, seed, index, loss=loss, budget=budget, max_delay=max_delay, outage_ticks=outage_ticks
            )


def scripted_rows(cases, mode="team"):
    for case in cases:
        mission = Mission(case)
        while not mission.done:
            actions = {}
            for role in ROLES:
                observation = mission.observe(role)
                action = scripted_action(role, observation, mode=mode)
                actions[role] = action
                yield {
                    "id": f"{case.id}:{mission.tick}:{role}",
                    "messages": action_messages(role, observation)
                    + [{"role": "assistant", "content": action_text(action)}],
                }
            mission.step(actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/swarm_telepathy/mission"))
    parser.add_argument("--site", choices=(*TRAIN_SITES, "central"), default="central")
    parser.add_argument("--train-scenes", type=int, default=100, help="Cases per training site")
    parser.add_argument("--eval-scenes", type=int, default=24, help="Cases per evaluation seed")
    args = parser.parse_args()
    if min(args.train_scenes, args.eval_scenes) < 1:
        parser.error("Scene counts must be positive")
    train = list(training_cases(args.site, args.train_scenes))
    fresh = list(evaluation_cases("fresh", args.eval_scenes))
    heldout = list(evaluation_cases("heldout", args.eval_scenes))
    write_jsonl(args.out / "train_cases.jsonl", (asdict(case) for case in train))
    write_jsonl(args.out / "sft_train.jsonl", scripted_rows(train))
    write_jsonl(args.out / "heldout_cases.jsonl", (asdict(case) for case in heldout))
    write_jsonl(args.out / "fresh_cases.jsonl", (asdict(case) for case in fresh))
    print(f"Generated {len(train)} train, {len(heldout)} heldout, {len(fresh)} fresh cases")  # noqa: T201


if __name__ == "__main__":
    main()
