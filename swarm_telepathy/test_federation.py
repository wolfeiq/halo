"""Behavioral checks for weighted adapter aggregation and site-local preservation."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .federation import SiteAdapter, aggregate_adapters, aggregate_delta_adapters, hash_file

CONFIG = {
    "peft_type": "LORA",
    "bias": "none",
    "base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "r": 8,
}


def write_adapter(path, shared, local, config=None):
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps(config or CONFIG), encoding="utf-8")
    save_file(
        {"shared.lora_A": torch.tensor(shared, dtype=torch.float32), **local}, path / "adapter_model.safetensors"
    )


class FederationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.left = self.root / "left"
        self.right = self.root / "right"

    def test_weighted_shared_tensor_and_local_tensors_survive_reload(self):
        write_adapter(self.left, [1.0, 3.0], {"local.scout": torch.tensor([7.0])})
        write_adapter(self.right, [5.0, 7.0], {"local.manipulator": torch.tensor([9.0])})
        manifest = aggregate_adapters(
            [SiteAdapter("left", self.left, 1), SiteAdapter("right", self.right, 3)],
            self.root / "out",
            local_key_prefixes=("local.",),
        )
        shared = load_file(self.root / "out/shared.safetensors")
        self.assertTrue(torch.equal(shared["shared.lora_A"], torch.tensor([4.0, 6.0])))
        for name, local_key, local_value in (("left", "local.scout", 7.0), ("right", "local.manipulator", 9.0)):
            hydrated = load_file(self.root / f"out/{name}/adapter_model.safetensors")
            self.assertTrue(torch.equal(hydrated["shared.lora_A"], shared["shared.lora_A"]))
            self.assertEqual(hydrated[local_key].item(), local_value)
            self.assertEqual(len(hydrated), 2)
        self.assertEqual(manifest["sites"][0]["normalized_weight"], 0.25)
        self.assertEqual(manifest["sites"][1]["normalized_weight"], 0.75)
        self.assertEqual(manifest["shared_sha256"], hash_file(self.root / "out/shared.safetensors"))
        self.assertEqual(
            manifest["sites"][0]["output_sha256"]["adapter_model.safetensors"],
            hash_file(self.root / "out/left/adapter_model.safetensors"),
        )
        self.assertEqual(json.loads((self.root / "out/aggregation.json").read_text()), manifest)

    def test_mismatched_base_revision_is_refused_before_output(self):
        write_adapter(self.left, [1.0], {})
        write_adapter(self.right, [2.0], {}, {**CONFIG, "revision": "different"})
        with self.assertRaisesRegex(ValueError, "configs differ"):
            aggregate_adapters(
                [SiteAdapter("left", self.left, 1), SiteAdapter("right", self.right, 1)], self.root / "out"
            )
        self.assertFalse((self.root / "out").exists())

    def test_mismatched_key_and_shape_are_refused(self):
        write_adapter(self.left, [1.0], {})
        write_adapter(self.right, [2.0, 3.0], {})
        sites = [SiteAdapter("left", self.left, 1), SiteAdapter("right", self.right, 1)]
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            aggregate_adapters(sites, self.root / "out")
        save_file({"other.lora_A": torch.tensor([2.0])}, self.right / "adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "shared tensor keys"):
            aggregate_adapters(sites, self.root / "out")

    def test_nonfinite_tensor_and_invalid_weights_are_refused(self):
        write_adapter(self.left, [float("nan")], {})
        write_adapter(self.right, [2.0], {})
        sites = [SiteAdapter("left", self.left, 1), SiteAdapter("right", self.right, 1)]
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate_adapters(sites, self.root / "out")
        write_adapter(self.root / "third", [3.0], {})
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            aggregate_adapters(
                [SiteAdapter("left", self.left, 0), SiteAdapter("third", self.root / "third", 1)], self.root / "out"
            )

    def test_expanded_rank_represents_mean_full_delta(self):
        config = {**CONFIG, "r": 1, "lora_alpha": 2}
        for path, a, b in ((self.left, [[1.0, 2.0]], [[3.0], [4.0]]),
                           (self.right, [[5.0, 6.0]], [[7.0], [8.0]])):
            path.mkdir()
            (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            save_file({"layer.lora_A.weight": torch.tensor(a), "layer.lora_B.weight": torch.tensor(b)},
                      path / "adapter_model.safetensors")
        sites = [SiteAdapter("left", self.left, 1), SiteAdapter("right", self.right, 3)]
        manifest = aggregate_delta_adapters(sites, self.root / "delta")
        output = load_file(self.root / "delta/adapter_model.safetensors")
        result = output["layer.lora_B.weight"] @ output["layer.lora_A.weight"]
        left = load_file(self.left / "adapter_model.safetensors")
        right = load_file(self.right / "adapter_model.safetensors")
        expected = 0.25 * (left["layer.lora_B.weight"] @ left["layer.lora_A.weight"])
        expected += 0.75 * (right["layer.lora_B.weight"] @ right["layer.lora_A.weight"])
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))
        expanded = json.loads((self.root / "delta/adapter_config.json").read_text())
        self.assertEqual((expanded["r"], expanded["lora_alpha"]), (2, 4))
        self.assertEqual(manifest["method"], "weighted_full_lora_delta_fedavg_rank_expanded")
        self.assertEqual(manifest["expanded_rank"], 2)


if __name__ == "__main__":
    unittest.main()
