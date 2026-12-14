"""Check adapter switching, compatibility and paired mission comparisons."""

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from .evaluate import BASE_MODEL, BASE_REVISION
from .mission import ROLES, Action, Mission, make_case, scripted_action
from .mission_mixed import RoleAdapterPolicy, adapter_provenance, pair_rows, paired_mixed_cases
from .mission_policy import action_messages, action_text


class FakeModel:
    def __init__(self):
        self.active = None
        self.disabled = False
        self.selected = []

    def set_adapter(self, name, inference_mode=False):
        if not inference_mode:
            raise AssertionError("Adapter inference must remain frozen")
        self.active = name
        self.selected.append(name)

    @contextmanager
    def disable_adapter(self):
        previous = self.disabled
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = previous


class FakeEngine:
    def __init__(self):
        self.model = FakeModel()

    def __call__(self, messages, seed):
        output = []
        for prompt in messages:
            observation = json.loads(prompt[-1]["content"])
            role = observation["role"]
            action = (
                Action("hold")
                if role == "scout" and self.model.active == "new" and not self.model.disabled
                else scripted_action(role, observation)
            )
            output.append(action_text(action))
        return output, [len(text) for text in output]


def write_adapter(path, values, config=None):
    path.mkdir()
    data = config or {
        "peft_type": "LORA",
        "bias": "none",
        "base_model_name_or_path": BASE_MODEL,
        "revision": BASE_REVISION,
        "r": 8,
    }
    (path / "adapter_config.json").write_text(json.dumps(data), encoding="utf-8")
    save_file({"model.layers.0.lora_A": torch.tensor(values, dtype=torch.float32)}, path / "adapter_model.safetensors")


class MixedMissionTests(unittest.TestCase):
    def test_role_switching_preserves_request_order_and_base_arm(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "new"
            engine = FakeEngine()
            policy = RoleAdapterPolicy(engine, {path.resolve(): "new"})
            policy.set_role_adapters({"scout": path, "explorer": None, "manipulator": None})
            mission = Mission(make_case("train", 13, 0, loss=0.0, max_delay=0))
            messages = [action_messages(role, mission.observe(role)) for role in ("manipulator", "scout", "explorer")]
            output, counts = policy(messages, 123)
            self.assertEqual(json.loads(output[1])["kind"], "hold")
            self.assertEqual(len(output), len(counts))
            self.assertEqual(engine.model.selected, ["new"])
            self.assertFalse(engine.model.disabled)
            self.assertEqual(json.loads(messages[0][-1]["content"])["role"], "manipulator")
            with self.assertRaisesRegex(ValueError, "not loaded"):
                policy.set_role_adapters({"scout": path, "explorer": path / "absent", "manipulator": None})

    def test_mixed_scout_replacement_breaks_scripted_case_on_same_trace(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "new"
            policy = RoleAdapterPolicy(FakeEngine(), {path.resolve(): "new"})
            case = make_case("train", 13, 0, loss=0.0, max_delay=0)
            reference = dict.fromkeys(ROLES)
            mixed = {"scout": path, "explorer": None, "manipulator": None}
            before, after, comparison = paired_mixed_cases([case], policy, reference, mixed)
            self.assertTrue(before[0]["success"])
            self.assertFalse(after[0]["success"])
            self.assertEqual(comparison["broken"], 1)
            self.assertEqual(before[0]["case_sha256"], after[0]["case_sha256"])
            self.assertEqual(before[0]["trace_identity"], after[0]["trace_identity"])
            compact = list(pair_rows(before, after))
            self.assertEqual(compact[0]["reference"]["success"], True)
            self.assertEqual(compact[0]["mixed"]["success"], False)

    def test_comparison_rejects_a_mismatched_radio_trace(self):
        case = make_case("train", 13, 0)
        reference = dict.fromkeys(ROLES)
        policy = RoleAdapterPolicy(FakeEngine(), {})
        before = [{"case_id": case.id, "case_sha256": "same", "trace_identity": "trace-a"}]
        after = [{"case_id": case.id, "case_sha256": "same", "trace_identity": "trace-b"}]
        with (
            patch("swarm_telepathy.mission_mixed.run_cases", side_effect=[before, after]),
            self.assertRaisesRegex(ValueError, "paired mission case or radio trace"),
        ):
            paired_mixed_cases([case], policy, reference, reference)

    def test_adapter_provenance_checks_pinned_layout_and_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            left, right = root / "left", root / "right"
            write_adapter(left, [1.0, 2.0])
            write_adapter(right, [3.0, 4.0])
            records = adapter_provenance([left, right, left])
            self.assertEqual(len(records), 2)
            self.assertEqual(records[str(left.resolve())]["tensor_count"], 1)
            self.assertEqual(len(records[str(right.resolve())]["adapter_model_sha256"]), 64)
            write_adapter(
                root / "bad_revision",
                [1.0, 2.0],
                {
                    "peft_type": "LORA",
                    "bias": "none",
                    "base_model_name_or_path": BASE_MODEL,
                    "revision": "wrong",
                    "r": 8,
                },
            )
            with self.assertRaisesRegex(ValueError, "pinned Qwen"):
                adapter_provenance([left, root / "bad_revision"])
            save_file({"model.layers.0.lora_A": torch.tensor([1.0])}, right / "adapter_model.safetensors")
            with self.assertRaisesRegex(ValueError, "shapes or dtypes"):
                adapter_provenance([left, right])
            save_file(
                {"model.layers.0.lora_A": torch.tensor([float("nan"), 1.0])}, right / "adapter_model.safetensors"
            )
            with self.assertRaisesRegex(ValueError, "non-finite"):
                adapter_provenance([left, right])


if __name__ == "__main__":
    unittest.main()
