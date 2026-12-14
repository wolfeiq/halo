"""Verify paired policy continuations and their terminal reward signals."""

import json
import unittest

from .mission import Action, make_case, scripted_action
from .mission_policy import action_text
from .mission_policy_rollouts import collect_groups, team_score


class ScriptedSampler:
    def __init__(self):
        self.calls = 0

    def __call__(self, prompts, seed):
        self.calls += 1
        observations = [json.loads(prompt[1]["content"]) for prompt in prompts]
        if len(prompts) == 2 and observations[0] == observations[1]:
            expert = scripted_action(observations[0]["role"], observations[0])
            return [action_text(expert), action_text(Action("hold"))], [0, 0]
        return [action_text(scripted_action(row["role"], row)) for row in observations], [0] * len(prompts)


class PolicyRolloutTests(unittest.TestCase):
    def test_candidate_actions_share_state_and_are_scored_by_complete_team_runs(self):
        case = make_case("train", 13, 0, loss=0.0, budget=16, max_delay=0)
        policy = ScriptedSampler()
        groups = list(collect_groups([case], policy, group_size=2, max_groups_per_case=1, max_anchors_per_case=3))
        self.assertEqual(len(groups), 1)
        group, trace = groups[0]
        self.assertEqual(group["id"], trace["id"])
        self.assertEqual(len(group["completions"]), 2)
        self.assertEqual(len(set(group["rewards"])), 2)
        self.assertEqual({branch["result"]["trace_identity"] for branch in trace["branches"]}, {trace["trace_identity"]})
        for branch in trace["branches"]:
            self.assertTrue(branch["result"]["done"])
            self.assertGreater(len(branch["turns"]), 3)
            self.assertEqual({turn["role"] for turn in branch["turns"]}, {"scout", "explorer", "manipulator"})
            self.assertEqual(branch["reward"], team_score(branch["result"], case.budget))
        self.assertGreater(policy.calls, 2)

    def test_holdout_cases_cannot_enter_training_export(self):
        case = make_case("fresh", 13, 0)
        with self.assertRaisesRegex(ValueError, "Only train-split cases"):
            list(collect_groups([case], ScriptedSampler()))

    def test_wire_and_unsupported_actions_reduce_reward(self):
        result = {
            "success": True,
            "scout_found": True,
            "explorer_cleared": True,
            "manipulator_picked": True,
            "ticks": 8,
            "deadline": 16,
            "unsupported_actions": 0,
            "bytes_sent": 0,
        }
        clean = team_score(result, 16)
        self.assertGreater(clean, team_score(result | {"bytes_sent": 96}, 16))
        self.assertGreater(clean, team_score(result | {"unsupported_actions": 3}, 16))
        self.assertGreater(clean, team_score(result | {"ticks": 12}, 16))
        self.assertGreater(clean, team_score(result | {"success": False}, 16))


if __name__ == "__main__":
    unittest.main()
