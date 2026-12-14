"""Behavioral checks for the role-local multi-turn rescue mission."""

import unittest
from dataclasses import asdict

from .channel import zero_payload
from .mission import ROLES, Action, Case, Mission, case_from_dict, make_case, scripted_action


def small_case(**changes):
    values = {
        "id": "train-manual-v2",
        "split": "train",
        "edges": (("A", "H"), ("B", "H"), ("C", "H")),
        "target": "A",
        "blocked": ("A", "H"),
        "loss": 0.0,
        "budget": 16,
        "max_delay": 0,
        "outage_ticks": (),
        "deadline": 10,
        "trace_seed": 9,
    }
    return Case(**{**values, **changes})


class MissionTests(unittest.TestCase):
    def test_role_observations_hide_other_roles_private_information(self):
        mission = Mission(small_case())
        scout = mission.observe("scout")
        explorer = mission.observe("explorer")
        manipulator = mission.observe("manipulator")
        self.assertIn("signal_site", scout)
        self.assertNotIn("signal_site", explorer)
        self.assertNotIn("signal_site", manipulator)
        self.assertNotIn("item_here", scout)
        self.assertNotIn("known_target", manipulator)
        self.assertEqual(scout["known_target"], None)
        self.assertEqual(scout["valid_kinds"], ("move", "scan", "hold"))
        scout["graph"]["H"] = ()
        self.assertEqual(mission.observe("explorer")["graph"]["H"], ("A", "B", "C"))
        mission.step({"scout": Action("scan", "A")})
        self.assertEqual(mission.observe("scout")["known_target"], "A")
        self.assertNotIn("known_target", mission.observe("explorer"))
        self.assertEqual(mission.observe("explorer")["inbox"], ())

    def test_blocked_ground_route_and_scout_confirmation_are_both_required(self):
        mission = Mission(small_case())
        mission.step({"manipulator": Action("move", "A")})
        self.assertEqual(mission.positions["manipulator"], "H")
        self.assertTrue(any(event["kind"] == "blocked_move" for event in mission.events))
        mission.step({"explorer": Action("clear", "A"), "scout": Action("scan", "A")})
        mission.step({"manipulator": Action("move", "A")})
        mission.step({"manipulator": Action("pickup")})
        mission.step({"manipulator": Action("move", "H")})
        mission.step({"manipulator": Action("drop")})
        self.assertTrue(mission.success)
        self.assertTrue(mission.done)
        self.assertEqual(mission.result()["unsupported_actions"], 0)

        unconfirmed = Mission(small_case(), failed_roles=("scout",))
        unconfirmed.step({"explorer": Action("clear", "A")})
        unconfirmed.step({"manipulator": Action("move", "A")})
        unconfirmed.step({"manipulator": Action("pickup")})
        unconfirmed.step({"manipulator": Action("move", "H")})
        unconfirmed.step({"manipulator": Action("drop")})
        self.assertFalse(unconfirmed.success)
        self.assertTrue(unconfirmed.picked)

    def test_wrong_role_and_nonadjacent_actions_do_not_change_world(self):
        mission = Mission(small_case())
        mission.step({"explorer": Action("scan", "A"), "manipulator": Action("move", "B")})
        self.assertEqual(mission.positions["manipulator"], "B")
        self.assertEqual(mission.unsupported_actions, 1)
        mission.step({"manipulator": Action("move", "A")})
        self.assertEqual(mission.positions["manipulator"], "B")
        self.assertEqual(mission.unsupported_actions, 2)

    def test_broadcast_is_charged_once_and_inbox_is_bounded(self):
        mission = Mission(small_case())
        send = {"scout": Action("hold", message="TARGET:A")}
        mission.step({"scout": Action("scan", "A")})
        mission.step(send)
        self.assertEqual(mission.bytes_sent, 10)
        self.assertEqual(mission.packets_delivered, 2)
        self.assertEqual(mission.observe("explorer")["inbox"][0]["payload"], "TARGET:A")
        mission.step(send)
        self.assertEqual(len(mission.observe("explorer")["inbox"]), 1)
        self.assertEqual(mission.observe("explorer")["inbox"][0]["arrival"], 3)
        self.assertEqual(sum(event["kind"] == "receive" for event in mission.events), 4)

    def test_paired_outage_and_intervention_keep_radio_draws(self):
        case = small_case(outage_ticks=(1,))
        normal = Mission(case)
        edited = Mission(case, packet_intervention=zero_payload)
        send = {"scout": Action("hold", message="TARGET:A")}
        normal.step({"scout": Action("scan", "A")})
        edited.step({"scout": Action("scan", "A")})
        normal.step(send)
        edited.step(send)
        left = [event for event in normal.events if event["kind"] == "radio"]
        right = [event for event in edited.events if event["kind"] == "radio"]
        self.assertEqual([event["trace_hash"] for event in left], [event["trace_hash"] for event in right])
        self.assertEqual([event["reason"] for event in left], ["outage", "outage"])
        self.assertEqual(normal.bytes_sent, edited.bytes_sent)
        self.assertEqual(edited.observe("explorer")["inbox"], ())

        clear_link = Mission(small_case(), packet_intervention=zero_payload)
        clear_link.step({"scout": Action("scan", "A")})
        clear_link.step(send)
        self.assertEqual(clear_link.observe("explorer")["inbox"][0]["payload_hex"], "00" * 8)
        self.assertNotEqual(clear_link.observe("explorer")["inbox"][0]["payload"], "TARGET:A")

    def test_unconfirmed_message_is_logged_and_not_delivered(self):
        mission = Mission(small_case())
        mission.step({"scout": Action("scan", "A", "TARGET:A")})
        self.assertEqual(mission.known_target, "A")
        self.assertEqual(mission.unsupported_claims, 1)
        self.assertEqual(mission.bytes_sent, 0)
        self.assertEqual(mission.observe("explorer")["inbox"], ())
        self.assertTrue(any(event["kind"] == "unsupported_claim" for event in mission.events))
        mission.step({"scout": Action("hold", message="TARGET:A")})
        self.assertEqual(mission.unsupported_claims, 1)
        self.assertEqual(mission.observe("explorer")["inbox"][0]["payload"], "TARGET:A")

    def test_verified_open_route_and_codec_selected_claim_are_supported(self):
        class Codebook:
            def encode(self, message):
                return {"CODE:11": b"\x11"}[message]

            def decode(self, payload):
                return {b"\x11": "TARGET:A"}[payload]

        mission = Mission(small_case())
        mission.step({"explorer": Action("clear", "B")})
        mission.step({"explorer": Action("hold", message="OPEN:B")})
        self.assertEqual(mission.unsupported_claims, 0)
        self.assertEqual(mission.observe("manipulator")["inbox"][0]["payload"], "OPEN:B")

        coded = Mission(small_case(), message_codec=Codebook())
        coded.step({"scout": Action("scan", "A")})
        coded.step({"scout": Action("hold", message="CODE:11")})
        self.assertEqual(coded.unsupported_claims, 0)
        self.assertEqual(coded.bytes_sent, 3)
        self.assertEqual(coded.observe("explorer")["inbox"][0]["payload"], "TARGET:A")
        self.assertEqual(coded.observe("explorer")["inbox"][0]["payload_hex"], "11")

    def test_case_round_trip_and_train_only_scripted_controls(self):
        case = make_case("train", 13, 0, loss=0.0, max_delay=0)
        self.assertEqual(case_from_dict(asdict(case)), case)
        wins = dict.fromkeys(("team", "no_message", "independent"), 0)
        for index in range(20):
            case = make_case("train", 13, index, loss=0.0, max_delay=0)
            for mode in wins:
                mission = Mission(case)
                while not mission.done:
                    actions = {role: scripted_action(role, mission.observe(role), mode=mode) for role in ROLES}
                    mission.step(actions)
                wins[mode] += mission.success
        self.assertEqual(wins["no_message"], 0)
        self.assertGreater(wins["team"], wins["independent"])


if __name__ == "__main__":
    unittest.main()
