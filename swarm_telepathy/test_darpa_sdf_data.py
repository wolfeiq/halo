"""Checks for source SDF parsing and world-level split containment."""

import unittest
from hashlib import sha256
from unittest.mock import patch

from .darpa_sdf_data import assign_sdf_splits, has_fuel_model_version, parse_scene


class DarpaSdfDataTests(unittest.TestCase):
    def test_comment_recovery_keeps_raw_model_references_auditable(self):
        source = b"""<sdf version="1.6"><world name="final_prelim_01">
          <!-- launch with --reqtype and --timeout -->
          <include><name>survivor_1</name><pose>1 2 3 0 0 0</pose>
            <uri>https://fuel.ignitionrobotics.org/1.0/OpenRobotics/models/Rescue Randy Sitting</uri>
          </include>
        </world></sdf>"""
        with patch("swarm_telepathy.darpa_sdf_data.KNOWN_MALFORMED_SDF_SHA256", sha256(source).hexdigest()):
            record = parse_scene(source, "final_prelim_01")
            with self.assertRaisesRegex(ValueError, "Unexpected malformed SDF"):
                parse_scene(source.replace(b"1 2 3", b"1 2 4"), "final_prelim_01")
            with self.assertRaisesRegex(ValueError, "Unexpected malformed SDF"):
                parse_scene(source, "different_world")
        self.assertFalse(record["source_xml_well_formed"])
        self.assertEqual(record["include_count"], 1)
        self.assertEqual(record["includes"][0]["pose"], "1 2 3 0 0 0")
        self.assertEqual(record["fuel_uri_unversioned_count"], 1)
        self.assertIn(b"--reqtype", source)

    def test_other_malformed_source_fails_without_recovery(self):
        source = b'<sdf version="1.6"><world name="simple_cave_01"><include></world></sdf>'
        with self.assertRaisesRegex(ValueError, "Unexpected malformed SDF for simple_cave_01"):
            parse_scene(source, "simple_cave_01")

    def test_wrong_world_identity_refuses_source_pair(self):
        source = b'<sdf version="1.6"><world name="other_world"/></sdf>'
        with self.assertRaisesRegex(ValueError, "named world cave_01"):
            parse_scene(source, "cave_01")

    def test_fuel_api_version_is_not_a_model_version(self):
        latest = "https://fuel.ignitionrobotics.org/1.0/OpenRobotics/models/X1 Config 1"
        pinned = latest + "/8"
        self.assertFalse(has_fuel_model_version(latest))
        self.assertTrue(has_fuel_model_version(pinned))

    def test_identical_scene_bytes_cannot_cross_splits(self):
        rows = [
            {"world_id": "practice", "sdf_sha256": "same", "topology_effective_split": "validation"},
            {"world_id": "final", "sdf_sha256": "same", "topology_effective_split": "test_holdout"},
            {"world_id": "train", "sdf_sha256": "different", "topology_effective_split": "train_candidate"},
        ]
        groups = assign_sdf_splits(rows)
        self.assertEqual([row["effective_split"] for row in rows], ["test_holdout", "test_holdout", "train_candidate"])
        self.assertEqual(groups, [{"world_ids": ["final", "practice"], "effective_split": "test_holdout"}])


if __name__ == "__main__":
    unittest.main()
