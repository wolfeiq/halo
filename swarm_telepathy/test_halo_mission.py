"""Exercise the Halo mission episode lifecycle inside the Halo image."""

import importlib.util
import json
import unittest
from dataclasses import asdict

from .mission import Action, make_case, scripted_action
from .mission_policy import action_text

HALO_AVAILABLE = importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("ray") is not None
if HALO_AVAILABLE:
    from halo.environments.registry import build_environment

    from .halo_mission import HaloMissionEnvironment, register_halo_mission


@unittest.skipUnless(HALO_AVAILABLE, "Halo dependencies are available only in the training image")
class HaloMissionTests(unittest.TestCase):
    def setUp(self):
        self.case = make_case("train", 13, 0, loss=0.0, budget=16, max_delay=0)
        self.env = HaloMissionEnvironment()
        self.addCleanup(self.env.close)
        ids, steps = self.env.reset([self.case.id], [{"case": asdict(self.case)}])
        self.episode_id = ids[0]
        self.first = steps[0]

    def test_role_view_is_local_and_tick_waits_for_all_roles(self):
        self.assertEqual(len(self.first.observation), 2)
        self.assertIn("scout", self.first.observation[0]["content"])
        scout_view = json.loads(self.first.observation[1]["content"])
        self.assertNotIn("target", scout_view)
        self.assertNotIn("case_id", scout_view)
        self.assertIsNone(scout_view["known_target"])
        self.assertEqual(self.first.trajectory.info["context"], {})
        step = self.env.step([self.episode_id], [action_text(Action("hold"))])[0]
        self.assertEqual(step.trajectory.info["_mission"].tick, 0)
        self.assertEqual(len(step.observation), 2)
        self.assertIn("explorer", step.observation[0]["content"])
        self.assertNotIn("known_target", json.loads(step.observation[1]["content"]))
        step = self.env.step([self.episode_id], [action_text(Action("hold"))])[0]
        self.assertIn("manipulator", step.observation[0]["content"])
        step = self.env.step([self.episode_id], [action_text(Action("hold"))])[0]
        self.assertEqual(step.trajectory.info["_mission"].tick, 1)
        self.assertEqual(len(step.trajectory.info["actions"]), 3)
        self.assertEqual(len(step.trajectory.info["mission_result"]["events"]), 3)

    def test_invalid_action_is_counted_and_public_log_keeps_raw_output(self):
        self.env.step([self.episode_id], ["not-json"])
        self.env.step([self.episode_id], [action_text(Action("hold"))])
        step = self.env.step([self.episode_id], [action_text(Action("hold"))])[0]
        self.assertEqual(step.trajectory.info["mission_result"]["unsupported_actions"], 1)
        self.assertEqual(step.trajectory.info["actions"][0]["raw"], "not-json")

    def test_empty_turn_retries_same_role_without_advancing_mission(self):
        step = self.env.step([self.episode_id], [""])[0]
        self.assertFalse(step.done)
        self.assertEqual(step.trajectory.info["_role_index"], 0)
        self.assertEqual(step.trajectory.info["_mission"].tick, 0)
        self.assertIn("Return one action JSON", step.observation[-1]["content"])
        step = self.env.step([self.episode_id], [action_text(Action("hold"))])[0]
        self.assertIn("explorer", step.observation[0]["content"])

    def test_scripted_team_reward_and_metrics_match_public_result(self):
        steps = 0
        while not self.env.get_trajectories([self.episode_id])[0].done:
            trajectory = self.env.get_trajectories([self.episode_id])[0]
            mission = trajectory.info["_mission"]
            role = ("scout", "explorer", "manipulator")[trajectory.info["_role_index"]]
            action = scripted_action(role, mission.observe(role))
            self.env.step([self.episode_id], [action_text(action)])
            steps += 1
            self.assertLessEqual(steps, self.case.deadline * 3)
        trajectory = self.env.get_trajectories([self.episode_id])[0]
        result = trajectory.info["mission_result"]
        self.assertTrue(result["success"])
        self.assertEqual(trajectory.total_reward, float(result["success"]))
        self.assertTrue(result["done"])
        self.assertEqual(len(trajectory.info["actions"]), steps)
        self.assertNotIn("_mission", trajectory.info)
        metrics = self.env.rollout_metrics(trajectory)
        self.assertEqual(metrics["outcome/solve_rate"], float(result["success"]))
        self.assertEqual(metrics["episode/wire_bytes"], result["bytes_sent"])

    def test_registration_resolves_same_environment_class(self):
        register_halo_mission()
        instance = build_environment("swarm_mission", {})
        self.addCleanup(instance.close)
        self.assertIsInstance(instance, HaloMissionEnvironment)


if __name__ == "__main__":
    unittest.main()
