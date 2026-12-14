"""Score role actions by counterfactual full-mission outcomes for Halo Offline GRPO."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from .mission import SITES, Action, Mission, case_from_dict, scripted_action
from .mission_data import ROLES, read_jsonl, write_jsonl
from .mission_policy import action_messages, action_text


def candidate_actions(role, observation, expert):
    candidates = [expert, Action("hold"), replace(expert, message="")]
    candidates.extend(Action("move", neighbor) for neighbor in observation["neighbors"])
    if role == "scout":
        candidates.extend(Action("scan", site) for site in SITES)
    elif role == "explorer":
        candidates.extend(Action("clear", neighbor) for neighbor in observation["blocked_neighbors"])
    else:
        candidates.extend((Action("pickup"), Action("drop")))
    return list({action_text(action): action for action in candidates}.values())


def team_reward(mission):
    """Return a bounded team objective using completion, time and invalid actions."""
    if not mission.success:
        return 0.0
    return round(max(0.0, 1.0 - 0.25 * mission.tick / mission.case.deadline - 0.02 * mission.unsupported_actions), 6)


def counterfactual_reward(mission, role, candidate, expert_actions):
    clone = deepcopy(mission)
    clone.step({**expert_actions, role: candidate})
    while not clone.done:
        clone.step({teammate: scripted_action(teammate, clone.observe(teammate)) for teammate in ROLES})
    return team_reward(clone)


def training_groups(cases, max_groups_per_case=18):
    for case in cases:
        mission = Mission(case)
        emitted = 0
        while not mission.done:
            expert_actions = {role: scripted_action(role, mission.observe(role)) for role in ROLES}
            for role in ROLES:
                if emitted >= max_groups_per_case:
                    break
                observation = mission.observe(role)
                candidates = candidate_actions(role, observation, expert_actions[role])
                rewards = [counterfactual_reward(mission, role, action, expert_actions) for action in candidates]
                if len(set(rewards)) < 2:
                    continue
                emitted += 1
                yield {
                    "id": f"{case.id}:{mission.tick}:{role}",
                    "prompt": action_messages(role, observation),
                    "completions": [[{"role": "assistant", "content": action_text(action)}] for action in candidates],
                    "rewards": rewards,
                }
            mission.step(expert_actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-groups-per-case", type=int, default=18)
    args = parser.parse_args()
    if args.max_groups_per_case < 1:
        parser.error("--max-groups-per-case must be positive")
    cases = [case_from_dict(row) for row in read_jsonl(args.cases)]
    groups = list(training_groups(cases, args.max_groups_per_case))
    if not groups:
        raise RuntimeError("No counterfactual mission groups had reward variance")
    write_jsonl(args.out, groups)
    print(  # noqa: T201
        json.dumps(
            {"cases": len(cases), "groups": len(groups), "completions": sum(len(row["completions"]) for row in groups)}
        )
    )


if __name__ == "__main__":
    main()
