"""Checks for paired mission codecs and behavior-changing packet edits."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .mission import make_case
from .mission_channel_eval import (
    CLAIMS,
    ClaimCodec,
    PacketEdit,
    build_codecs,
    compare_replay,
    evaluate,
    load_learned_codebook,
    run_case,
)


class MissionChannelTests(unittest.TestCase):
    def setUp(self):
        self.cases = [make_case("fresh", 13, index, loss=0, budget=3, max_delay=0) for index in range(6)]

    def test_equal_byte_codecs_share_sends_and_scripted_outcomes(self):
        result = evaluate(self.cases)
        self.assertEqual(result["evidence"], "CPU scripted")
        self.assertEqual(result["learned_channel_status"], "untrained token-table proxy")
        summaries = [row["conditions"]["original"] for row in result["summary"].values()]
        self.assertEqual([row["successes"] for row in summaries], [6, 6, 6])
        self.assertEqual(len({row["mean_bytes_sent"] for row in summaries}), 1)
        for row in result["rows"]:
            if row["condition"] == "original":
                self.assertEqual({event["wire_bytes"] for event in row["events"] if event["kind"] == "radio"}, {3})

    def test_zero_wrong_scene_and_edit_affect_receiver_under_same_trace(self):
        result = evaluate(self.cases)
        conditions = result["summary"]["fixed"]["conditions"]
        self.assertEqual(conditions["noop"]["successes"], conditions["original"]["successes"])
        self.assertEqual(conditions["noop"]["receiver_action_changes"], 0)
        self.assertLess(conditions["zero"]["successes"], conditions["original"]["successes"])
        self.assertGreater(conditions["edit"]["receiver_action_changes"], 0)
        self.assertGreater(conditions["wrong_scene"]["edited_radio_views"], 0)
        edited = next(row for row in result["rows"] if row["codec"] == "fixed" and row["condition"] == "edit")
        original = next(row for row in result["rows"] if row["codec"] == "fixed" and row["condition"] == "original")
        self.assertGreater(compare_replay(original, edited)["common_radio_attempts"], 0)
        self.assertTrue(
            any(
                event["payload_hex"] != event["delivered_payload_hex"]
                for event in edited["events"]
                if event["kind"] == "radio"
            )
        )
        self.assertNotEqual(edited["donor_case_id"], edited["id"])

    def test_edit_replay_rejects_different_case_or_trace(self):
        codec = build_codecs()[0]
        first, second = self.cases[:2]
        original = run_case(first, codec)
        edited = run_case(first, codec, PacketEdit("edit", first, codec))
        self.assertGreater(compare_replay(original, edited)["receiver_action_changes"], 0)
        with self.assertRaises(ValueError):
            compare_replay(original, run_case(second, codec))

    def test_learned_codebook_needs_unique_bytes_and_provenance(self):
        duplicate = dict.fromkeys(CLAIMS, b"A")
        with self.assertRaises(ValueError):
            ClaimCodec("learned", duplicate, "bad")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "codebook.json"
            path.write_text(json.dumps({"claim_to_hex": dict.fromkeys(CLAIMS, "41")}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_learned_codebook(path)
            path.write_text(
                json.dumps(
                    {
                        "source_model": "Qwen3",
                        "adapter_sha256": "a" * 64,
                        "claim_to_hex": {claim: f"{index + 1:02x}" for index, claim in enumerate(CLAIMS)},
                    }
                ),
                encoding="utf-8",
            )
            symbols, source = load_learned_codebook(path)
            self.assertEqual(len(symbols), len(CLAIMS))
            self.assertIn("Qwen3", source)
            learned = ClaimCodec("learned", symbols, source)
            self.assertEqual(learned.encode("CODE:01"), b"\x01")
            with self.assertRaises(ValueError):
                learned.encode("CODE:ff")


if __name__ == "__main__":
    unittest.main()
