"""Export pinned DARPA SubT visibility graphs with conservative world splits."""

import argparse
import json
from collections import Counter, deque
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from .source_audit import DARPA_COMMIT, load_pins, read_dot, verify_source_file, write_jsonl

OUTPUT_FILES = frozenset(
    {"manifest.json", "worlds.jsonl", "license_darpa_subt.txt", "license_apache_2.0_full.txt", "checksums.sha256"}
)
SPLIT_PRIORITY = {"train_candidate": 0, "validation": 1, "test_holdout": 2}


def build_topology(vertices, edges):
    graph = {vertex: set() for vertex in vertices}
    visibility_edges = []
    for left, right, cost in edges:
        if left == right or right in graph[left]:
            raise ValueError("Visibility graph has a loop or duplicate edge")
        graph[left].add(right)
        graph[right].add(left)
        visibility_edges.append({"a": min(left, right), "b": max(left, right), "radio_visibility_cost": cost})
    return graph, sorted(visibility_edges, key=lambda edge: (edge["a"], edge["b"]))


def topology_fingerprint(graph):
    """Return a node-name-independent WL proxy, not a proof of graph isomorphism."""
    colors = {vertex: str(len(neighbors)) for vertex, neighbors in graph.items()}
    for _ in range(5):
        colors = {
            vertex: sha256(
                (colors[vertex] + "|" + ",".join(sorted(colors[neighbor] for neighbor in neighbors))).encode()
            ).hexdigest()
            for vertex, neighbors in graph.items()
        }
    return sha256("|".join(sorted(colors.values())).encode()).hexdigest()


def build_radio_probe(vertices, graph):
    staging = [vertex for vertex, label in vertices.items() if "base_station" in label.lower()]
    if not staging:
        staging = [vertex for vertex, label in vertices.items() if "staging" in label.lower()]
    if len(staging) != 1:
        raise ValueError("Expected one explicit base station or staging vertex")
    start = staging[0]
    distance = {start: 0}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor in sorted(graph[current]):
            if neighbor not in distance:
                distance[neighbor] = distance[current] + 1
                queue.append(neighbor)
    target = min(distance, key=lambda vertex: (-distance[vertex], vertex))
    return {
        "label_origin": "synthetic",
        "kind": "radio_visibility_reachability",
        "start_vertex": start,
        "destination_vertex": target,
        "visibility_hops": distance[target],
        "unreachable_vertices": len(graph) - len(distance),
        "selection_rule": "farthest reachable vertex by visibility hops; smallest ID breaks ties",
        "not_a_traversal_or_rescue_label": True,
    }


def near_topology(first, second):
    """Flag one-vertex/edge perturbations using degree counts; false positives are held out."""
    if abs(first["vertex_count"] - second["vertex_count"]) > 1:
        return False
    if abs(first["edge_count"] - second["edge_count"]) > 1:
        return False
    degrees = set(first["degree_counts"]) | set(second["degree_counts"])
    return sum(abs(first["degree_counts"].get(k, 0) - second["degree_counts"].get(k, 0)) for k in degrees) <= 2


def build_leakage_groups(worlds):
    parent = list(range(len(worlds)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    relationships = []
    for left, right in combinations(range(len(worlds)), 2):
        first, second = worlds[left], worlds[right]
        if first["source_sha256"] == second["source_sha256"]:
            relation = "same_source_sha256"
        elif first["topology_wl_sha256"] == second["topology_wl_sha256"]:
            relation = "same_wl_fingerprint"
        elif near_topology(first, second):
            relation = "near_degree_signature"
        else:
            continue
        parent[find(left)] = find(right)
        relationships.append({"first": first["source_path"], "second": second["source_path"], "rule": relation})

    groups = {}
    for index, world in enumerate(worlds):
        groups.setdefault(find(index), []).append(world)
    split_groups = []
    for members in groups.values():
        split = max((world["candidate_split"] for world in members), key=SPLIT_PRIORITY.__getitem__)
        for world in members:
            world["effective_split"] = split
        if len(members) > 1:
            split_groups.append(
                {
                    "members": sorted(world["source_path"] for world in members),
                    "candidate_splits": sorted({world["candidate_split"] for world in members}),
                    "effective_split": split,
                }
            )
    by_path = {world["source_path"]: world for world in worlds}
    if any(by_path[row["first"]]["effective_split"] != by_path[row["second"]]["effective_split"] for row in relationships):
        raise ValueError("Similar visibility topologies cross effective world splits")
    return sorted(split_groups, key=lambda group: group["members"]), relationships


def build_worlds(root, pins):
    worlds = []
    for path in sorted(root.glob("subt_ign/worlds/**/*.dot")):
        source_path = path.relative_to(root).as_posix()
        source_hash = verify_source_file(path, root, pins)
        vertices, edges = read_dot(path)
        graph, visibility_edges = build_topology(vertices, edges)
        name = path.stem
        candidate_split = (
            "test_holdout" if "final" in source_path else "validation" if "practice" in name else "train_candidate"
        )
        worlds.append(
            {
                "source": "osrf/subt",
                "source_commit": DARPA_COMMIT,
                "source_path": source_path,
                "source_sha256": source_hash,
                "world_id": name,
                "license": "Apache-2.0 repository license; DOT file has no separate notice",
                "candidate_split": candidate_split,
                "vertex_ids": sorted(vertices),
                "vertex_count": len(vertices),
                "visibility_edges": visibility_edges,
                "edge_count": len(visibility_edges),
                "edge_semantics": "heuristic radio visibility cost; not traversability or travel time",
                "traversal_edges_observed": False,
                "topology_wl_sha256": topology_fingerprint(graph),
                "degree_counts": dict(sorted(Counter(map(len, graph.values())).items())),
                "synthetic_radio_probe": build_radio_probe(vertices, graph),
                "training_eligible": False,
            }
        )
    if len(worlds) != 68 or {world["source_path"] for world in worlds} != set(pins) - {"LICENSE", "COPYING"}:
        raise ValueError("DARPA visibility worlds differ from the pinned 68-file source set")
    if len({world["world_id"] for world in worlds}) != len(worlds):
        raise ValueError("DARPA visibility world IDs are not unique")
    return worlds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darpa-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.darpa_dir.resolve()):
        parser.error("--out must be outside --darpa-dir")
    pins = load_pins()["darpa_subt"]
    for name in ("LICENSE", "COPYING"):
        verify_source_file(args.darpa_dir / name, args.darpa_dir, pins)
    worlds = build_worlds(args.darpa_dir, pins)
    groups, relationships = build_leakage_groups(worlds)
    args.out.mkdir(parents=True, exist_ok=True)
    unexpected = {path.name for path in args.out.iterdir()} - OUTPUT_FILES
    if unexpected:
        raise ValueError(f"Unexpected files in scenario output directory: {sorted(unexpected)}")
    manifest = {
        "schema": 1,
        "status": "topology_source_only; no rescue labels, simulator rollouts, SFT, GRPO or training",
        "source": "https://github.com/osrf/subt",
        "source_commit": DARPA_COMMIT,
        "source_license": "Apache-2.0 repository license; DOT files have no separate notice",
        "license_evidence_copies": ["license_darpa_subt.txt", "license_apache_2.0_full.txt"],
        "source_file_count": len(worlds),
        "candidate_split_counts": dict(Counter(world["candidate_split"] for world in worlds)),
        "effective_split_counts": dict(Counter(world["effective_split"] for world in worlds)),
        "split_policy": "whole worlds; connected components of same WL topology or near degree signature take the most restrictive candidate split",
        "similarity_rule": "same five-round Weisfeiler-Lehman proxy, or <=1 vertex, <=1 edge and degree-multiset L1 <=2; conservative proxy, not a proof of independence",
        "similarity_relationships": relationships,
        "similarity_groups": groups,
        "graph_semantics": "DOT edges are heuristic radio visibility links, not traversable paths",
        "synthetic_labels": "only a staging-to-farthest-reachable visibility probe; no survivor, blockage or observed action labels",
        "training_eligible": False,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_jsonl(args.out / "worlds.jsonl", worlds)
    for source_name, output_name in (("LICENSE", "license_darpa_subt.txt"), ("COPYING", "license_apache_2.0_full.txt")):
        (args.out / output_name).write_bytes((args.darpa_dir / source_name).read_bytes())
    (args.out / "checksums.sha256").write_text(
        "".join(
            f"{sha256((args.out / name).read_bytes()).hexdigest()}  {name}\n"
            for name in sorted(OUTPUT_FILES - {"checksums.sha256"})
        ),
        encoding="utf-8",
    )
    print(  # noqa: T201
        json.dumps({"worlds": len(worlds), "effective_splits": manifest["effective_split_counts"]}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
