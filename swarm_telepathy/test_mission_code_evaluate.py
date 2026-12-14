"""Checks for paired wire-view model scoring and frozen artifact provenance."""

import json
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .mission import Action, scripted_action
from .mission_code_data import calibration_cases, generate
from .mission_code_evaluate import load_dataset, score_dataset
from .mission_data import evaluation_cases, training_cases
from .mission_policy import action_text


class OraclePolicy:
    """Test stand-in: base holds; adapted policy uses the public codebook."""

    enabled = True

    def __init__(self, codec):
        self.codec = codec
        self.model = self

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def provenance(self):
        return {"model_commit": "pinned-test-revision", "mock": True}

    def __call__(self, messages, seed):
        outputs = []
        for prompt in messages:
            observation = json.loads(prompt[1]["content"])
            if not self.enabled:
                action = Action("hold")
            else:
                observation["inbox"] = [
                    {**report, "payload": self.codec.decode(self.codec.encode(report["payload"]))}
                    for report in observation["inbox"]
                ]
                action = scripted_action(observation["role"], observation)
                if action.message:
                    action = replace(action, message=self.codec.present(self.codec.encode(action.message)))
            outputs.append(action_text(action))
        return outputs, [1] * len(outputs)


class CodeEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        train = [replace(case, budget=3) for case in training_cases("central", 2)]
        fresh = list(evaluation_cases("fresh", 2, loss=0.0, budget=3, max_delay=0))
        generate(self.root / "dataset", train, fresh, calibration_cases(48))
        adapter = self.root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen3"}), encoding="utf-8"
        )
        (adapter / "adapter_model.safetensors").write_bytes(b"mock adapter")
        self.adapter = adapter

    def tearDown(self):
        self.temporary.cleanup()

    def test_paired_model_score_uses_same_fresh_traces_and_no_message_arm(self):
        cases, codec, hashes = load_dataset(self.root / "dataset", "learned")
        self.assertEqual(len(cases), 6)
        self.assertEqual(len(hashes["codebook_sha256"]), 64)
        result = score_dataset(
            self.root / "dataset",
            "learned",
            OraclePolicy(codec),
            self.root / "score",
            model="Qwen3",
            revision="pinned-test-revision",
            adapter=self.adapter,
        )
        self.assertEqual(result["protocol"], "learned")
        self.assertEqual(result["paired_base_to_adapter"]["repaired"], 6)
        self.assertEqual(result["paired_adapter_to_no_message"]["broken"], 6)
        self.assertEqual(result["adapter"]["aggregate"]["successes"], 6)
        self.assertEqual(result["base"]["aggregate"]["successes"], 0)
        self.assertEqual(result["no_message"]["aggregate"]["successes"], 0)
        self.assertEqual(result["radio_trace_pairing"]["paired_cases"], 6)
        self.assertEqual(len(result["artifact_hashes"]["adapter_weights_sha256"]), 64)
        self.assertTrue((self.root / "score" / "comparison.json").is_file())

    def test_frozen_fresh_manifest_rejects_case_mutation(self):
        path = self.root / "dataset" / "fresh_cases.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["trace_seed"] += 1
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_dataset(self.root / "dataset", "learned")

    def test_missing_adapter_weights_fails_before_scoring(self):
        (self.adapter / "adapter_model.safetensors").unlink()
        _, codec, _ = load_dataset(self.root / "dataset", "fixed")
        with self.assertRaises(ValueError):
            score_dataset(
                self.root / "dataset",
                "fixed",
                OraclePolicy(codec),
                self.root / "score",
                model="Qwen3",
                revision="pinned-test-revision",
                adapter=self.adapter,
            )


if __name__ == "__main__":
    unittest.main()
