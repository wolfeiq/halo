"""Development-only checks. Never open a test roster or run a trained policy."""

import json
import unittest
from unittest.mock import patch

from .amendment import AMENDMENT, DEST, require_feasible
from .common import FRAMES, RULES
from .feasibility import PLAN, SITES, select, source
from .feasibility_report import audited, metric, timing
from .seal import materialize, require_seal, sha


@unittest.skip("Original population retired under Amendment 2")
class AmendmentChecks(unittest.TestCase):
    def test_strata(self):
        plan = json.loads(PLAN.read_bytes())
        self.assertEqual(plan["amendment"], AMENDMENT)
        self.assertEqual(sha(PLAN), "c7dae7db3afa1161c1f4b527154170f020ddaee2ddfe24d12cb45c38b79c0de7")
        for entry in plan["files"]:
            split, name = entry["split"], entry["site"]
            _, tasks = source(split, name, entry["source"])
            chosen = select(list(reversed(tasks)), SITES.index(name)) if split == "train" else tasks
            self.assertEqual([t["id"] for t in chosen], entry["ids"])
            for frame in FRAMES:
                self.assertEqual(sum(r["frame"] == frame for r in chosen), 25 if split == "train" else 40)
            for rule in RULES:
                self.assertIn(sum(r["rule"] == rule for r in chosen), {31, 32} if split == "train" else {50})

    def test_source_rejects_other_populations_before_io(self):
        with patch("swarm_telepathy.collapse.feasibility.address") as open_path:
            with self.assertRaises(ValueError):
                source("test-iid", "mine-0", "")
            with self.assertRaises(ValueError):
                source("validation", "cave-5", "")
            open_path.assert_not_called()

    def test_summary_from_evidence(self):
        report = json.loads((DEST / "feasibility-summary.json").read_bytes())
        for part, group in audited().items():
            for arm in ("B0", "B1"):
                m = metric(group, arm)
                self.assertEqual(
                    {"arm": arm, "split": part, "group": "all", "stratum": "all", **m},
                    report["overall"][f"{part}/{arm}"],
                )
                self.assertLessEqual(m["deadline_rescues"], m["expired"])
                for r in group:
                    original = r[arm]
                    simulated = original["at_battery_limit"]
                    self.assertEqual(simulated["actions"][: len(original["actions"])], original["actions"])
                    if original["deadline_rescue"]:
                        self.assertTrue(original["deadline"] < simulated["ticks"] <= 230)
            t = timing(group)
            self.assertEqual(t, report["timing"][part + "/all"])
            self.assertLessEqual(t["max_success"], t["optimistic_max"])
            self.assertLess(t["optimistic_max"], t["required"])
            self.assertIsNone(t["deadline_for_90pct_all"])

    def test_actual_stop(self):
        for op in (require_feasible, materialize, lambda: require_seal("0" * 64)):
            with self.assertRaisesRegex(RuntimeError, "Amendment 1 stop"):
                op()
