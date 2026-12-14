import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import evaluate
from . import simulator as sim
from .data import EVAL_SEEDS, evaluation_scenes, read_rows, write_rows


class PairedScorerTests(unittest.TestCase):
    def test_grounding_shield_vetoes_unsupported_actions_without_rewriting_raw_output(self):
        branch = sim.Branch(
            "LEDGE", 1, 1,
            (sim.Reading(0, False, True, 3), sim.Reading(3, True, True, 2)),
            (1.0, 1.0), (0, 0), True,
        )
        scene = sim.Scene("fresh-case", "fresh", 0.0, 6, 3, (branch,))

        def policy(messages, seed):
            text = "1 V" if "scout" in messages[0][0]["content"] else "SEND LEDGE P3"
            return [text] * len(messages), [2] * len(messages)

        [unshielded] = list(evaluate.rollout([scene], "code", "model", 1, policy))
        [shielded] = list(evaluate.rollout([scene], "code", "model", 1, policy, grounding_shield=True))
        self.assertTrue(unshielded["incorrect_dispatch"])
        self.assertFalse(shielded["incorrect_dispatch"])
        self.assertEqual(shielded["scout_outputs"], ["1 V"])
        self.assertEqual(shielded["dispatch_output"], "SEND LEDGE P3")
        self.assertEqual(shielded["executed_dispatch"], "HOLD")
        self.assertEqual((shielded["shielded_scouts"], shielded["shielded_dispatch"]), (1, True))

    def test_comparison_reuses_frozen_scenes_and_seeds_with_adapter_disabled_for_base(self):
        class Policy:
            enabled = True

            def __init__(self, base, revision, adapter, *args):
                self.model = self

            @contextmanager
            def disable_adapter(self):
                self.enabled = False
                try:
                    yield
                finally:
                    self.enabled = True

            def provenance(self):
                return {"chat_template_kwargs": evaluate.TEMPLATE_KWARGS}

            def __call__(self, messages, seed):
                calls[self.enabled].append((messages, seed))
                return ["invalid output"] * len(messages), [2] * len(messages)

        calls = {False: [], True: []}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            scenes = root / "fresh.jsonl"
            write_rows(
                scenes, (scene for seed in EVAL_SEEDS for scene in evaluation_scenes("fresh", seed, 1, [(0.5, 6)]))
            )
            adapter = root / "checkpoint"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": evaluate.BASE_MODEL,
                        "peft_type": "LORA",
                        "bias": "none",
                    }
                ),
                encoding="utf-8",
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"mock adapter")
            output = root / "paired"
            command = [
                "evaluate",
                "--compare",
                "--adapter",
                str(adapter),
                "--scenes",
                str(scenes),
                "--protocols",
                "code",
                "--loss",
                "0.5",
                "--budget",
                "6",
                "--out",
                str(output),
            ]
            with patch.object(sys, "argv", command), patch.object(evaluate, "TransformerPolicy", Policy):
                evaluate.main()
            base = read_rows(output / "base/rollouts.jsonl")
            adapted = read_rows(output / "adapter/rollouts.jsonl")
            report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(report["provenance"]["scene_sha256"], evaluate.hash_file(scenes))
        self.assertEqual([row["id"] for row in base], [f"fresh-{seed}-0" for seed in EVAL_SEEDS])
        self.assertEqual(base, adapted)
        self.assertEqual(len(calls[False]), 2 * len(EVAL_SEEDS))
        self.assertEqual(calls[False], calls[True])
        self.assertEqual([row["seed"] for row in report["per_seed"]], list(EVAL_SEEDS))
        self.assertEqual(report["aggregate"][0]["pairs"], len(EVAL_SEEDS))

    def test_pairing_counts_repaired_and_broken_by_identity(self):
        condition = {
            "protocol": "code",
            "loss": 0.5,
            "budget": 6,
            "seed": 13,
            "rescue_available": True,
            "mission_score": 0,
            "bytes_sent": 0,
            "invalid_dispatch": False,
        }
        base = [
            dict(condition, id="first", successful_dispatch=True),
            dict(condition, id="second", successful_dispatch=False),
        ]
        adapted = [
            dict(base[1], successful_dispatch=True, bytes_sent=4),
            dict(base[0], successful_dispatch=False),
        ]
        [summary] = evaluate.paired_results(base, adapted)
        self.assertEqual((summary["repaired"], summary["broken"]), (1, 1))
        self.assertEqual(summary["rescue_rate_delta"], 0)
        self.assertEqual(summary["bytes_sent_per_scenario_delta"], 2)
        with self.assertRaises(ValueError):
            evaluate.paired_results(base, adapted[:1])


if __name__ == "__main__":
    unittest.main()
