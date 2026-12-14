"""Checks for topology leakage and source semantics in the scenario export."""

import unittest

from .source_scenarios import (
    build_leakage_groups,
    build_radio_probe,
    build_topology,
    near_topology,
    topology_fingerprint,
)


class SourceScenarioTests(unittest.TestCase):
    def test_node_renaming_cannot_cross_world_splits(self):
        first, _ = build_topology({0: "base_station", 1: "a", 2: "b", 3: "c"}, [(0, 1, 1), (1, 2, 3), (2, 3, 6)])
        renamed, _ = build_topology(
            {10: "base_station", 20: "a", 30: "b", 40: "c"}, [(10, 20, 6), (20, 30, 1), (30, 40, 3)]
        )
        self.assertEqual(topology_fingerprint(first), topology_fingerprint(renamed))
        worlds = [
            {
                "source_path": "train.dot",
                "source_sha256": "first",
                "topology_wl_sha256": topology_fingerprint(first),
                "candidate_split": "train_candidate",
                "vertex_count": 4,
                "edge_count": 3,
                "degree_counts": {1: 2, 2: 2},
            },
            {
                "source_path": "final.dot",
                "source_sha256": "second",
                "topology_wl_sha256": topology_fingerprint(renamed),
                "candidate_split": "test_holdout",
                "vertex_count": 4,
                "edge_count": 3,
                "degree_counts": {1: 2, 2: 2},
            },
        ]
        groups, relationships = build_leakage_groups(worlds)
        self.assertEqual([world["effective_split"] for world in worlds], ["test_holdout", "test_holdout"])
        self.assertEqual(groups[0]["candidate_splits"], ["test_holdout", "train_candidate"])
        self.assertEqual(relationships[0]["rule"], "same_wl_fingerprint")

    def test_visibility_probe_does_not_assert_traversal(self):
        vertices = {0: "0::base_station::BaseStation", 1: "1::room", 2: "2::room", 3: "3::island"}
        graph, edges = build_topology(vertices, [(0, 1, 6), (1, 2, 1)])
        self.assertEqual(edges[0]["radio_visibility_cost"], 6)
        probe = build_radio_probe(vertices, graph)
        self.assertEqual(probe["destination_vertex"], 2)
        self.assertEqual(probe["visibility_hops"], 2)
        self.assertEqual(probe["unreachable_vertices"], 1)
        self.assertTrue(probe["not_a_traversal_or_rescue_label"])

    def test_one_edge_difference_is_quarantined_as_near_duplicate(self):
        train = {
            "source_path": "train.dot",
            "source_sha256": "first",
            "topology_wl_sha256": "first",
            "candidate_split": "train_candidate",
            "vertex_count": 4,
            "edge_count": 3,
            "degree_counts": {1: 2, 2: 2},
        }
        validation = {
            "source_path": "practice.dot",
            "source_sha256": "second",
            "topology_wl_sha256": "second",
            "candidate_split": "validation",
            "vertex_count": 4,
            "edge_count": 4,
            "degree_counts": {1: 1, 2: 2, 3: 1},
        }
        self.assertTrue(near_topology(train, validation))
        _, relationships = build_leakage_groups([train, validation])
        self.assertEqual(relationships[0]["rule"], "near_degree_signature")
        self.assertEqual(train["effective_split"], "validation")


if __name__ == "__main__":
    unittest.main()
