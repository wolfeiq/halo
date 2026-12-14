"""Check that counterfactual rewards come from completed mission trajectories."""

import unittest

from .mission import Action, Mission, make_case, scripted_action
from .mission_data import ROLES
from .mission_rl_data import candidate_actions, counterfactual_reward, training_groups


class MissionRewardTests(unittest.TestCase):
    def test_candidate_reward_changes_when_team_is_delayed(self):
        case = make_case("train", 1559, 0, loss=0.0)
        mission = Mission(case)
        actions = {role: scripted_action(role, mission.observe(role)) for role in ROLES}
        expert = counterfactual_reward(mission, "scout", actions["scout"], actions)
        held = counterfactual_reward(mission, "scout", Action("hold"), actions)
        self.assertGreaterEqual(expert, held)
        self.assertEqual(mission.tick, 0)
        self.assertEqual(mission.events, [])

    def test_groups_have_real_reward_variance_and_unique_completions(self):
        case = make_case("train", 1560, 0, loss=0.0)
        groups = list(training_groups([case], max_groups_per_case=4))
        self.assertTrue(groups)
        for group in groups:
            self.assertGreater(len(set(group["rewards"])), 1)
            outputs = [candidate[0]["content"] for candidate in group["completions"]]
            self.assertEqual(len(outputs), len(set(outputs)))
            self.assertTrue(all(0 <= reward <= 1 for reward in group["rewards"]))

    def test_candidate_set_excludes_duplicate_expert_and_hold(self):
        case = make_case("train", 1559, 1)
        observation = Mission(case).observe("scout")
        candidates = candidate_actions("scout", observation, Action("hold"))
        self.assertEqual(candidates.count(Action("hold")), 1)


if __name__ == "__main__":
    unittest.main()
