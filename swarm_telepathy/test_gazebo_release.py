from types import SimpleNamespace
import unittest

from swarm_telepathy.gazebo_release import (
    JOINT, LINK, MODEL, NAME, PARENT, confirmed_release, inspect_pair
)


def entity(components):
    return SimpleNamespace(remove=False, components={
        kind: SimpleNamespace(component=value, remove=False) for kind, value in components.items()
    })


class ReleaseEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.entities = {
            1: entity({NAME: b"carrier", MODEL: b""}),
            2: entity({NAME: b"payload", MODEL: b""}),
            3: entity({NAME: b"body", LINK: b"", PARENT: b"1"}),
            4: entity({NAME: b"crate", LINK: b"", PARENT: b"2"}),
            5: entity({JOINT: b"3 4 fixed"}),
        }
        self.message = SimpleNamespace(state=SimpleNamespace(entities=self.entities))

    def observe(self, tick):
        return dict(world="mission", carrier="carrier", payload="payload",
                    source="gazebo_full_world_state", sim_ns=tick, iterations=tick,
                    **inspect_pair(self.message, "carrier", "payload"))

    def test_removed_joint_between_same_live_links(self):
        before = self.observe(10)
        del self.entities[5]
        after = self.observe(12)
        self.assertTrue(confirmed_release(before, after, 10, 30))
        self.assertFalse(confirmed_release(before, after, 12, 30))
        self.assertFalse(confirmed_release(before, after, 10, 11))
        self.assertFalse(confirmed_release(before, {**after, "links": [4, 3]}, 10, 30))
        self.assertFalse(confirmed_release(after, after, 12, 30))

    def test_still_attached(self):
        self.assertFalse(confirmed_release(self.observe(10), self.observe(12), 10, 30))

    def test_missing_endpoint(self):
        del self.entities[4]
        with self.assertRaises(ValueError):
            self.observe(12)

    def test_unexpected_parent_joint(self):
        self.entities[5] = entity({JOINT: b"13 4 fixed"})
        with self.assertRaises(ValueError):
            self.observe(12)

    def test_same_link_name_on_a_different_model(self):
        self.entities[12] = entity({NAME: b"other_payload", MODEL: b""})
        self.entities[14] = entity({NAME: b"crate", LINK: b"", PARENT: b"12"})
        self.entities[15] = entity({JOINT: b"13 14 fixed"})
        self.assertEqual(self.observe(10)["joint_entities"], [5])

