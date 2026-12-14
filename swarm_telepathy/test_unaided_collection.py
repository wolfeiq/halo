"""Verify the collection intervention and label path on registered-size-independent CPU fixtures."""

import unittest

from .delivery_data import case_candidates
from .delivery_env import DeliveryEnv
from .unaided_grid import roll


class Scores:
    def choose(self, role, observations, width):
        return [{m: -i for i, m in enumerate(o["allowed_actions"])} for o in observations]


class TestCollection(unittest.TestCase):
    def test_radio_dispatch_source_for_training_and_scoring(self):
        cases = [next(case_candidates("train", i, seed=354 + i)) for i in range(8)]
        for case in cases:
            case["geometry_sha256"] = case["case_id"]
        training, _, _ = roll(cases, Scores(), "raw", arm="X+")
        scored, _, _ = roll(cases, Scores(), "raw")
        disagreement = False
        for case, train, score in zip(cases, training, scored, strict=True):
            env = DeliveryEnv(case["map_row"], case["settings"], prompt_version="v3", deadline_buffer_ticks=18)
            for role, a, b in zip(("scout", "explorer"), train["trace"][:2], score["trace"][:2], strict=True):
                self.assertEqual((a["role"], b["role"]), (role, role))
                self.assertEqual((a["dispatch_source"], a["action"]), ("v5-expert", env.reference_action()))
                self.assertEqual((b["dispatch_source"], b["action"]), ("frozen-radio", b["policy_action"]))
                disagreement |= a["action"] != a["policy_action"]
                env.step(a["action"])
        self.assertTrue(disagreement)

    def test_injected_moves_change_visits_without_becoming_labels(self):
        cases = [next(case_candidates("train", i, seed=300 + i)) for i in range(12)]
        for c in cases:
            c["geometry_sha256"] = c["case_id"]
        _, a, _ = roll(cases, Scores(), "raw", arm="X+", seed=1, number=4)
        _, b, counts = roll(cases, Scores(), "raw", arm="N", seed=1, number=4)
        self.assertFalse(any(v["injection"] for v in a))
        changes = [v for v in b if v["injection"]]
        self.assertTrue(changes)
        self.assertEqual(counts["scheduled"], 12)
        for v in changes:
            self.assertNotIn(v["action"], v["accepted_actions"])
            self.assertFalse(v["expert_takeover"])
            self.assertFalse(v["known_blocked"])
            self.assertIn(v["reference_action"], v["accepted_actions"])
        self.assertTrue(all(v["allowed_actions"] == list("NESW") for v in a + b))
