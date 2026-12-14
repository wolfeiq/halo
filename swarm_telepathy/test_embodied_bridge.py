"""Mock controller checks for the optional mission action bridge."""

import unittest

from .embodied_bridge import EmbodiedMissionBridge, PhysicalOutcome
from .mission import Action, Case, Mission


def small_case():
    return Case(
        "train-bridge-v2", "train", (("A", "H"), ("B", "H"), ("C", "H")),
        "A", ("A", "H"), 0.0, 16, 0, (), 10, 7,
    )


class StubBackend:
    def __init__(self, *, fail_kind=None, wrong_scan=False):
        self.fail_kind = fail_kind
        self.wrong_scan = wrong_scan
        self.batches = []

    def run_many(self, commands):
        self.batches.append(commands)
        results = {}
        for command in commands:
            if command.kind == self.fail_kind:
                results[command.role] = PhysicalOutcome(False)
            elif command.kind == "move":
                results[command.role] = PhysicalOutcome(True, node=command.target)
            else:
                effect = not (self.wrong_scan and command.kind == "scan")
                results[command.role] = PhysicalOutcome(True, effect=effect)
        return results


class EmbodiedBridgeTests(unittest.TestCase):
    def setUp(self):
        self.poses = {node: (float(index), 0.0, 0.0) for index, node in enumerate(("H", "A", "B", "C"))}

    def test_confirmed_controller_actions_advance_same_mission_interface(self):
        mission = Mission(small_case())
        backend = StubBackend()
        bridge = EmbodiedMissionBridge(mission, backend, self.poses)
        bridge.step({"scout": Action("scan", "A"), "explorer": Action("clear", "A")})
        bridge.step({"manipulator": Action("move", "A")})
        bridge.step({"manipulator": Action("pickup")})
        bridge.step({"manipulator": Action("move", "H")})
        bridge.step({"manipulator": Action("drop")})
        self.assertTrue(mission.success)
        self.assertEqual(mission.unsupported_actions, 0)
        self.assertEqual(backend.batches[1][0].waypoint, self.poses["A"])
        self.assertEqual(len(bridge.events), 6)

    def test_failed_physical_move_does_not_teleport_symbolic_robot(self):
        mission = Mission(small_case())
        backend = StubBackend(fail_kind="move")
        bridge = EmbodiedMissionBridge(mission, backend, self.poses)
        bridge.step({"explorer": Action("clear", "A")})
        bridge.step({"manipulator": Action("move", "A")})
        self.assertEqual(mission.positions["manipulator"], "H")
        self.assertFalse(bridge.events[-1]["completed"])

    def test_sensor_mismatch_fails_before_symbolic_step(self):
        mission = Mission(small_case())
        bridge = EmbodiedMissionBridge(mission, StubBackend(wrong_scan=True), self.poses)
        with self.assertRaisesRegex(ValueError, "effect disagrees"):
            bridge.step({"scout": Action("scan", "A")})
        self.assertEqual(mission.tick, 0)
        self.assertIsNone(mission.known_target)

    def test_invalid_action_is_not_sent_to_controller(self):
        mission = Mission(small_case())
        backend = StubBackend()
        bridge = EmbodiedMissionBridge(mission, backend, self.poses)
        bridge.step({"explorer": Action("scan", "A")})
        self.assertEqual(backend.batches, [])
        self.assertEqual(mission.unsupported_actions, 1)

    def test_missing_node_pose_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing mission nodes"):
            EmbodiedMissionBridge(Mission(small_case()), StubBackend(), {"H": (0.0, 0.0, 0.0)})


if __name__ == "__main__":
    unittest.main()
