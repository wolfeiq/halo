"""Checks for disjoint codebook calibration and wire-only SFT prompts."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .mission import make_case
from .mission_channel_eval import CLAIMS, ClaimCodec, build_codecs
from .mission_code_data import (
    FROZEN_FRESH_SEEDS,
    calibrate_codebook,
    calibration_cases,
    frozen_fresh_cases,
    generate,
    protocol_rows,
)
from .mission_data import evaluation_cases, read_jsonl, training_cases


class CodeDataTests(unittest.TestCase):
    def test_codebook_uses_disjoint_train_family_and_covers_claims(self):
        calibration = calibration_cases(48)
        mapping, counts = calibrate_codebook(calibration)
        self.assertEqual(set(mapping), set(CLAIMS))
        self.assertEqual(len(set(mapping.values())), len(CLAIMS))
        self.assertTrue(all(counts[claim] > 0 for claim in CLAIMS))
        self.assertEqual(mapping, calibrate_codebook(calibration)[0])
        self.assertTrue(all(case.split == "train" and case.budget == 3 for case in calibration))
        with self.assertRaises(ValueError):
            calibrate_codebook([make_case("fresh", 13, 0, budget=3)])
        self.assertEqual({int(case.id.split("-")[1]) for case in frozen_fresh_cases(1)}, set(FROZEN_FRESH_SEEDS))
        self.assertTrue({case.id for case in calibration}.isdisjoint({case.id for case in frozen_fresh_cases(1)}))

    def test_opaque_receiver_prompt_has_wire_token_but_no_claim_legend(self):
        mapping, _ = calibrate_codebook(calibration_cases(48))
        codec = ClaimCodec("learned", mapping, "train-only fixed codebook")
        case = make_case("train", 1559, 0, loss=0, budget=3, max_delay=0)
        rows = list(protocol_rows([case], codec))
        received = next(row for row in rows if '"inbox":[{' in row["messages"][1]["content"])
        system, user, assistant = received["messages"]
        inbox = json.loads(user["content"])["inbox"]
        self.assertTrue(all(report["payload"].startswith("CODE:") for report in inbox))
        self.assertNotIn("TARGET:", user["content"])
        self.assertNotIn("OPEN:", user["content"])
        self.assertNotIn("TARGET:", system["content"])
        self.assertNotIn("OPEN:", system["content"])
        self.assertIn("CODE:", system["content"])
        self.assertEqual(assistant["role"], "assistant")
        self.assertTrue(any("CODE:" in row["messages"][2]["content"] for row in rows))

    def test_three_protocol_views_share_cases_and_three_byte_budget(self):
        train = [replace(case, budget=3) for case in training_cases("central", 2)]
        fresh = list(evaluation_cases("fresh", 2, loss=0.5, budget=3, max_delay=1, outage_ticks=(3, 4)))
        calibration = calibration_cases(48)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = generate(root, train, fresh, calibration)
            self.assertEqual(manifest["wire_budget_bytes"], 3)
            self.assertEqual(len(set(manifest["sft_rows"].values())), 1)
            self.assertEqual(len(read_jsonl(root / "fresh_cases.jsonl")), len(fresh))
            self.assertEqual(len(read_jsonl(root / "train_cases.jsonl")), len(train))
            for name in ("fixed", "text", "learned"):
                self.assertEqual(len(read_jsonl(root / f"sft_{name}.jsonl")), manifest["sft_rows"][name])
            codebook = json.loads((root / "codebook.json").read_text(encoding="utf-8"))
            self.assertEqual(set(codebook["claim_to_hex"]), set(CLAIMS))
            self.assertIn("not a learned VQ encoder", codebook["type"])
            with self.assertRaises(ValueError):
                generate(root, train, [train[0]], calibration)

    def test_fixed_text_and_opaque_tokens_have_distinct_visible_forms(self):
        fixed, text, learned = build_codecs()
        claim = "TARGET:B"
        self.assertEqual(fixed.present(fixed.encode(claim)), "STRUCT:02")
        self.assertEqual(text.present(text.encode(claim)), "B")
        self.assertTrue(learned.present(learned.encode(claim)).startswith("CODE:"))
        self.assertEqual(fixed.decode(fixed.encode("STRUCT:02")), claim)
        self.assertEqual(text.decode(text.encode("B")), claim)


if __name__ == "__main__":
    unittest.main()
