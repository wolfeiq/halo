"""Checks for paired radio traces and exact wire accounting."""

import unittest

from .channel import (
    ChannelTrace,
    Packet,
    decode_payload,
    encode_payload,
    replace_payload,
    wrong_scene_payload,
    zero_payload,
)


class ChannelTests(unittest.TestCase):
    def test_real_wire_bytes_and_equal_budget_controls(self):
        fixed = Packet(1, 4, 2, 0, encode_payload("fixed", 3))
        text = Packet(1, 4, 2, 0, encode_payload("text", "3"))
        learned = Packet(1, 4, 2, 0, encode_payload("learned", 202))
        self.assertEqual(fixed.wire_bytes(), b"\x01\x04\x03")
        self.assertEqual((fixed.wire_size, text.wire_size, learned.wire_size), (3, 3, 3))
        self.assertEqual(decode_payload("fixed", fixed.payload), 3)
        self.assertEqual(decode_payload("text", text.payload), "3")
        self.assertEqual(decode_payload("learned", learned.payload), 202)
        self.assertEqual(Packet(1, 4, 2, 0, encode_payload("text", "é")).wire_size, 4)
        self.assertEqual(Packet(1, 4, 2, 0, b"3", broadcast=True).wire_bytes(), b"\x01\xff3")

    def test_payload_and_budget_do_not_change_impairment_trace(self):
        trace = ChannelTrace("heldout-37-4", 991)
        fixed = Packet(1, 4, 2, 0, encode_payload("fixed", 3))
        text = Packet(1, 4, 2, 0, encode_payload("text", "P3"))
        first = trace.transmit(fixed, 4, 0.5, 2, (5,), 8)
        second = trace.transmit(text, 4, 0.5, 2, (5,), 8)
        self.assertEqual(first.trace_hash, second.trace_hash)
        self.assertEqual(
            (first.loss_draw, first.delay_ticks, first.outage_draw),
            (second.loss_draw, second.delay_ticks, second.outage_draw),
        )
        self.assertEqual((first.arrival, first.reason), (second.arrival, second.reason))
        self.assertEqual((first.bytes_sent, second.bytes_sent), (3, 4))
        no_room = trace.transmit(text, 3, 0.5, 2, (5,), 8)
        self.assertEqual((no_room.arrival, no_room.bytes_sent, no_room.reason), (None, 0, "budget"))
        self.assertEqual(no_room.trace_hash, first.trace_hash)

    def test_outage_and_loss_precedence_and_deadline(self):
        trace = ChannelTrace("fresh-13-7", 123)
        packet = Packet(2, 4, 1, 0, b"A")
        self.assertEqual(trace.transmit(packet, 3, 0, 0, False, 2).arrival, 2)
        self.assertEqual(trace.transmit(packet, 3, 0, 0, False, 1).reason, "deadline")
        self.assertEqual(trace.transmit(packet, 3, 1, 0, False, 2).reason, "loss")
        self.assertEqual(trace.transmit(packet, 3, 0, 0, (1,), 2).reason, "outage")
        self.assertEqual(trace.transmit(packet, 3, 1, 0, True, 2).reason, "outage")
        other_slot = Packet(2, 4, 1, 1, b"A")
        a = trace.transmit(packet, 3, 0, 0, 0.5, 2)
        b = trace.transmit(other_slot, 3, 0, 0, 0.5, 2)
        self.assertEqual(a.outage_draw, b.outage_draw)
        self.assertEqual(a.reason, b.reason)
        self.assertNotEqual(a.loss_draw, b.loss_draw)

    def test_interventions_keep_airtime_and_trace_fixed(self):
        trace = ChannelTrace("fresh-71-9", 4)
        packet = Packet(1, 4, 1, 0, b"A", broadcast=True)
        donor = Packet(1, 4, 1, 0, b"B", broadcast=True)
        variants = (
            replace_payload(packet, packet.payload),
            replace_payload(packet, b"C"),
            zero_payload(packet),
            wrong_scene_payload(packet, donor, scene_id="fresh-71-9", donor_scene_id="fresh-71-10"),
        )
        baseline = trace.transmit(packet, 3, 0.3, 1, False, 5)
        for variant in variants:
            self.assertEqual(variant.wire_size, packet.wire_size)
            self.assertEqual(trace.transmit(variant, 3, 0.3, 1, False, 5), baseline)
        self.assertEqual(variants[2].payload, b"\x00")
        self.assertEqual(variants[3].payload, b"B")
        with self.assertRaises(ValueError):
            wrong_scene_payload(packet, donor, scene_id="same", donor_scene_id="same")
        with self.assertRaises(ValueError):
            replace_payload(packet, b"longer")


if __name__ == "__main__":
    unittest.main()
