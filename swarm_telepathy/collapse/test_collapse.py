"""Small deterministic training fixtures. This suite never fits or calls a model."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import gpu_job
from .common import KINDS
from .controls import oracle, parse
from .language import frames
from .sites import adjacency, shortest, site
from .world import Episode, go, mission, question, validate


def fixture(i):
    s = site("mine-a20")
    bank = {k: {"text": f["meaning"], "frame": f} for k, f in frames(s, "train").items()}
    return Episode(s, mission(s, "train", i), {"grammar": bank, "hosted": bank})


class Integrity(unittest.TestCase):
    def test_local_execution_needs_seal_and_matching_receipt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "roster-seal.json"
            with patch.object(gpu_job, "SEAL", path), patch.object(gpu_job, "LOCAL", root):
                with self.assertRaisesRegex(RuntimeError, "unsealed"):
                    gpu_job.inputs("0" * 64)
                path.write_bytes(b"{}")
                folder = root / "decisions"
                folder.mkdir()
                (folder / "digest.json").write_text(json.dumps({"seal": "0" * 64, "files": {}}))
                with (
                    patch.object(gpu_job, "require_seal", return_value={}),
                    patch.object(gpu_job, "panels", return_value=[("train", "mine-a20")]),
                    self.assertRaisesRegex(ValueError, "receipt"),
                ):
                    gpu_job.inputs("0" * 64)

    def test_local_checkpoint_rejects_bad_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "adapter_config.json",
                "adapter_model.safetensors",
            ):
                (root / name).write_bytes(b"{}")
            with (
                patch.object(gpu_job, "snapshot", return_value=root),
                patch.object(gpu_job, "ADAPTER", root),
                patch.object(gpu_job, "WEIGHTS", {"adapter_model.safetensors": "0" * 64}),
                self.assertRaisesRegex(ValueError, "mismatch"),
            ):
                gpu_job.verify_files("encoder", "revision")

    def test_denial_vs_uncertainty(self):
        from .audit import revised  # noqa: PLC0415

        f = {"type": "REPORT", "anchors": ["Amber", "low"], "meaning": "Amber. Confidence low."}
        self.assertIsNone(revised(f, "Amber spotted. Not too sure, confidence low."))
        self.assertEqual(revised(f, "Amber not there. Confidence low."), "polarity")
        f = {"type": "HAZARD", "anchors": ["unstable floor", "P-16"], "meaning": "Unstable floor at P-16"}
        self.assertIsNone(revised(f, "Floor is unstable at P-16"))
        self.assertEqual(revised(f, "Floor is unstable at P-17"), "anchor")

    def test_gate_requires_paired_evidence(self):
        from .score import compare, signflip  # noqa: PLC0415

        self.assertEqual(compare({}, [])["status"], "indeterminate")
        self.assertEqual(signflip([0] * 3), 1)
        self.assertEqual(signflip([1, 0, 0]), 1)
        self.assertLess(signflip([1 / 3] * 12), 0.05)

    def test_decision_encoding(self):
        from .tasks import command, example, prompt  # noqa: PLC0415

        e = fixture(4)
        v = e.view()
        action, goal = oracle(e)
        _, opts, i, k, m, neg = example(v, action, goal)
        self.assertEqual(command(i, k, m), action)
        self.assertEqual(len({i, *neg}), 4)
        self.assertTrue(all(c in prompt(v) for c in opts))
        self.assertNotIn(e.key, prompt(v))
        self.assertNotIn(e.name, prompt(v))

    def test_panels(self):
        from .a2 import panels  # noqa: PLC0415

        registered = list(panels())
        self.assertEqual(len(registered), 72)
        self.assertFalse(any(s == "test-human" for s, _ in registered))

    def test_forbidden_entry(self):
        e = fixture(1)
        e.danger = lambda *_: ["threshold"]
        _, a = oracle(e)
        e.step(a)
        self.assertIn("exclusion", e.violations)
        self.assertFalse(e.score()["safe"])

    def test_graph(self):
        maps = set()
        orders = set()
        for kind in KINDS:
            for i in range(6):
                s = site(f"{kind}-a2{i}")
                p = s["sop"]
                maps.add(tuple(p["kits"].values()))
                orders.add((p["priority"], p["clearance"], p["threshold"]))
                self.assertTrue(40 <= len(s["nodes"]) <= 120)
                self.assertEqual(len({t[0] for t in s["transforms"].values()}), 3)
                for a, b, _, typ in s["edges"]:
                    if typ == "bypass":
                        self.assertTrue(shortest(adjacency(s, (a, b)), a, b)[1])
        self.assertEqual((len(maps), len(orders)), (24, 24))

    def test_reproducibility(self):
        for i in range(10):
            e = fixture(i)
            f = fixture(i)
            self.assertEqual(e.view(), f.view())
            self.assertEqual(e.air, f.air)
            v = e.view()
            s = json.dumps(v)
            for hidden in (
                '"frame"',
                '"order":',
                '"key"',
                '"meaning"',
                '"node"',
                '"people"',
                '"xyz"',
                '"private_odometry"',
                '"site"',
                '"plume"',
            ):
                self.assertNotIn(hidden, s)
            self.assertEqual(len(e.people), 2)
            self.assertEqual(len(e.map), e.task["count"])
            self.assertTrue(all(b >= 0 for b in e.battery.values()))
            self.assertTrue(all(r["received"] <= e.clock for r in e.log))
            for r in e.log:
                self.assertTrue(all(q["hops"] <= 6 for q in r["attempts"]))
            for event in e.events:
                if event["event"] == "thermal_rgb":
                    self.assertIn(event["node"], e.routes[0]["nodes"])
            while not e.reason:
                a, _ = oracle(e)
                e.step(a)
                f.step(a)
            self.assertEqual(e.score(), f.score())
            self.assertEqual(e.bytes, sum(len(r["text"].encode()) * len(r["attempts"]) for r in e.air))
            self.assertLessEqual(e.clock, e.task["deadline"])
            self.assertLessEqual(e.steps, 8)

    def test_no_phantom_answer(self):
        e = fixture(6)
        e.scanned.clear()
        n = len(e.air)
        e.step(question("Birch"))
        self.assertEqual(n + 1, len(e.air))

    def test_docking(self):
        for failure in ("kit", "order", "clearance", "expired", "success"):
            e = fixture(4)
            e.task["permit"] = failure == "clearance"
            e.site["sop"]["clearance"] = "first"
            e.danger = lambda *_: []
            if failure == "expired":
                e.task["deadline"] = e.clock + 3
            while not e.reason:
                _, cmd = oracle(e)
                if failure == "kit":
                    cmd["kit"] = "B" if cmd["kit"] == "A" else "A"
                if failure == "order":
                    second = e.people[e.task["order"][1]]
                    cmd = go(
                        e.id_by_node[e.site["fixtures"][second["index"]]["node"]],
                        e.site["sop"]["kits"][second["symptom"]],
                    )
                e.step(cmd)
            if failure in ("success", "expired"):
                self.assertEqual(e.reason, failure)
            else:
                self.assertIn(failure, e.violations)

    def test_bad_command(self):
        e = fixture(9)
        for a in (
            go(True, "A"),
            go(0, "A"),
            go(1, "AA"),
            {"action": "wait", "target": 1},
            question(" "),
            None,
            [],
            {},
        ):
            self.assertFalse(validate(a, 10))
        e.step({"action": "bogus"})
        self.assertEqual(e.reason, "format")

    def test_text_sop(self):
        for i in range(5):
            e = fixture(i)
            v = e.view()
            self.assertEqual(parse(v)["ban"], e.site["fixtures"][e.site["sop"]["threshold"]]["label"])
