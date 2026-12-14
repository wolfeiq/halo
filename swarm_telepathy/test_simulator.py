import unittest

from . import simulator as sim
from .data import generate_sft, generate_training, merge_rewards
from .evaluate import intervention


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        readings = (sim.Reading(1, True, True, 2), sim.Reading(4, False, False, 1))
        self.branch = sim.Branch("ARCH", 2, 1, readings, (0.25, 0.75), (0, 0), True)
        self.second = sim.Branch("WELL", 3, 1, readings, (0.75, 0.75), (0, 0), True)
        self.scene = sim.Scene("test", "heldout", 0.5, 6, 3, (self.branch, self.second))

    def test_equal_budget_and_identical_erasure_draws(self):
        code, code_bytes = sim.transmit(self.scene, self.branch, "code", (2, 2))
        text, text_bytes = sim.transmit(self.scene, self.branch, "text", (2, 2))
        self.assertEqual(code, [sim.Report("ARCH", "R", 2)])
        self.assertEqual(text, [])
        self.assertEqual((code_bytes, text_bytes), (6, 4))
        digit, digit_bytes = sim.transmit(self.scene, self.branch, "digit", (2, 2))
        self.assertEqual(digit, [sim.Report("ARCH", "2", 2)])
        self.assertEqual(digit_bytes, code_bytes)

    def test_missing_or_unconfirmed_report_cannot_earn_credit(self):
        self.assertLess(sim.mission_score(self.scene, "code", [], ("ARCH", 2)), 0)
        self.assertEqual(sim.mission_score(self.scene, "code", [], ("", 0)), 0)
        blocked = sim.Branch(
            "ARCH", 2, 1, (sim.Reading(0, False, True, 3), sim.Reading(1, True, True, 2)), (0.75, 0.75), (0, 0), True
        )
        self.assertEqual(blocked.priority, 0)

    def test_edit_changes_destination(self):
        reports = [sim.Report("ARCH", "R", 1), sim.Report("WELL", "K", 1)]
        changed, expected = intervention(self.scene, "code", reports)
        self.assertEqual(sim.best_dispatch(self.scene, "code", reports), ("ARCH", 2))
        self.assertEqual(expected, ("WELL", 3))
        self.assertEqual(sim.best_dispatch(self.scene, "code", changed), expected)

    def test_whitecircle_merge_matches_reordered_completions(self):
        scene = sim.make_scene("train", 1, 0)
        train = list(generate_training([scene], ("code",), 1))
        dispatch = train[-1]
        count = len(dispatch["completions"])
        policy = {
            **dispatch,
            "completions": list(reversed(dispatch["completions"])),
            "rewards": [1.0, *([0.0] * (count - 1))],
        }
        merged = list(merge_rewards(train, [policy], 0.25))
        self.assertEqual(merged[:-1], train[:-1])
        self.assertAlmostEqual(merged[-1]["rewards"][-1], dispatch["rewards"][-1] + 0.25)
        with self.assertRaises(ValueError):
            list(merge_rewards(train, [], 0.25))

    def test_sft_rows_teach_grounded_radio_and_observed_inbox(self):
        rows = list(generate_sft([self.scene], ("code",)))
        self.assertEqual(len(rows), 3)
        for row, branch in zip(rows[:2], self.scene.branches, strict=True):
            expected = sim.expert_scout(self.scene, branch, "code")
            self.assertEqual(sim.parse_scout("code", row["messages"][-1]["content"]), expected)
        observed = [
            report
            for branch in self.scene.branches
            for report in sim.transmit(self.scene, branch, "code", sim.expert_scout(self.scene, branch, "code"))[0]
        ]
        self.assertEqual(
            sim.parse_dispatch(rows[2]["messages"][-1]["content"]),
            sim.best_dispatch(self.scene, "code", observed),
        )
        silent_scene = sim.Scene("silent", "heldout", 0.5, 6, 3, ())
        [hold] = list(generate_sft([silent_scene], ("code",)))
        self.assertEqual(hold["messages"][-1]["content"], "HOLD")


if __name__ == "__main__":
    unittest.main()
