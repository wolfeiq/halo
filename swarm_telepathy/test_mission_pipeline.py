"""Tests for role-local mission data and paired scoring contracts."""

import json
import unittest

from .mission import Action, Mission, make_case
from .mission_data import EVAL_SEEDS, evaluation_cases, scripted_rows
from .mission_evaluate import paired_results, run_cases
from .mission_policy import action_messages, action_text, parse_action


class MissionPipelineTests(unittest.TestCase):
    def test_action_json_round_trip_and_rejects_malformed_output(self):
        action = Action("scan", "A", "TARGET:A")
        self.assertEqual(parse_action(action_text(action)), action)
        for raw in ("scan A", '{"kind":"scan","target":"A"}', '["scan"]'):
            self.assertEqual(parse_action(raw), Action("invalid"))

    def test_prompt_uses_only_observation_and_omits_case_identifier(self):
        case = make_case("train", 1559, 0)
        observation = Mission(case).observe("scout")
        rendered = action_messages("scout", observation)
        self.assertNotIn(case.id, rendered[1]["content"])
        self.assertEqual(json.loads(rendered[1]["content"])["role"], "scout")
        with self.assertRaises(ValueError):
            action_messages("explorer", observation)

    def test_train_and_fresh_namespaces_are_disjoint(self):
        train = make_case("train", 13, 0)
        fresh = next(evaluation_cases("fresh", 1))
        self.assertNotEqual(train.id, fresh.id)
        self.assertNotEqual(train.edges, fresh.edges)
        self.assertEqual(len(list(evaluation_cases("fresh", 1))), len(EVAL_SEEDS))

    def test_sft_rows_use_role_local_observations(self):
        case = make_case("train", 1559, 1, loss=0.0)
        rows = list(scripted_rows([case]))
        self.assertTrue(rows)
        self.assertEqual({row["id"].split(":")[-1] for row in rows}, {"scout", "explorer", "manipulator"})
        for row in rows:
            self.assertIn(
                parse_action(row["messages"][-1]["content"]).kind,
                {"move", "scan", "clear", "pickup", "drop", "hold"},
            )
            self.assertNotIn("case_id", json.loads(row["messages"][1]["content"]))

    def test_pairing_rejects_missing_or_duplicate_case(self):
        cases = [make_case("train", 1559, i) for i in range(2)]
        rows = run_cases(cases, "team")
        self.assertEqual(paired_results(rows, rows)["pairs"], 2)
        with self.assertRaises(ValueError):
            paired_results(rows, rows[:1])
        with self.assertRaises(ValueError):
            paired_results(rows, [rows[0], rows[0]])


if __name__ == "__main__":
    unittest.main()
