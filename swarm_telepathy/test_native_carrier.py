"""Regression coverage for native carrier progress and backtracking decisions."""

import unittest

from .native_carrier import prepare_turn


class NativeCarrierTest(unittest.TestCase):
    def observation(self, rows, current, dock, gate=(1, 1), height=0.0):
        grid = "\n".join(f"{r} {cells}" for r, cells in enumerate(rows))
        text = (
            f"Its registered destination cell is {dock}. Carrier currently at {current}.\n{grid}\n"
            f"Only the inspected gate cell {gate} can change. Post-pickup measured surface height {height:.2f} m."
        )
        return [{"role": "system", "content": "Choose a move."}, {"role": "user", "content": text}]

    def test_return_through_seen_junction_over_fresh_dead_end(self):
        rows = ["#########"] * 9
        rows[3] = "##....###"
        obs = self.observation(rows, (3, 3), (3, 5), (3, 4))
        result = prepare_turn("carrier", obs, [(3, 4), (3, 3)], {})
        self.assertEqual(result["allowed_actions"], ["E"])
        self.assertTrue(result["revisit_fallback"])

    def test_progress_ties_gate_change_and_measured_refusal(self):
        rows = ["#########"] * 9
        rows[3:5] = ["###...###", "###...###"]
        for height, refusals, expected in (
            (0.0, {}, ["N", "E"]),
            (0.8, {}, ["N"]),
            (0.0, {(4, 3): {"N"}}, ["E"]),
        ):
            with self.subTest(height=height, refusals=refusals):
                obs = self.observation(rows, (4, 3), (3, 5), (4, 4), height)
                result = prepare_turn("carrier", obs, [(4, 3)], refusals)
                self.assertEqual(result["allowed_actions"], expected)

    def test_unreachable_dispatch_keeps_local_exploration_available(self):
        rows = ["#########"] * 9
        rows[3] = "##...#.##"
        obs = self.observation(rows, (3, 3), (3, 6), (3, 2))
        result = prepare_turn("carrier", obs, [(3, 4), (3, 3)], {})
        self.assertEqual(result["allowed_actions"], ["W"])
