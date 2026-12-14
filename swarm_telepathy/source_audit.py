"""Build a pinned, training-free inventory of underground source data."""

import argparse
import json
import pickletools
import re
import struct
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path

SUBTGRAPH_COMMIT = "21a1bcabf37c8f2f6f236ba40b916094d9903b5b"
DARPA_COMMIT = "083c6a8acb0c25aa1a35e34517e628cd3b52ae77"
PIN_SHA256 = "529161beecdc55d942b3acdc5e39569fb28ecc00c2dddfd7983aca875fb6fb7a"
MARBLE_PAGE = "https://arpg.colorado.edu/marble/"
DOT_VERTEX = re.compile(r'^\s*(\d+)\s+\[label="([^"]+)"\];')
DOT_EDGE = re.compile(r"^\s*(\d+)\s*--\s*(\d+)\s+\[label=(\d+)\];")
MARBLE_ARTIFACTS = (
    ("BS", "screen_capture_10x", 0.1, "00:06:08"),
    ("BS", "data_rosbag", 20.9, "01:08:48"),
    ("D02", "fpv_video_bundle_5x", 0.1, "00:14:04"),
    ("D02", "output_rosbag", 12.3, "01:18:03"),
    ("D02", "fpv_rosbag", 11.6, "01:18:40"),
    ("D01", "fpv_video_bundle_5x", 0.1, "00:14:04"),
    ("D01", "output_rosbag", 8.3, "01:07:28"),
    ("D01", "fpv_rosbag", 6.7, "00:45:35"),
    ("H02", "fpv_video_5x", 0.1, "00:07:07"),
    ("H02", "output_rosbag", 6.5, "00:40:00"),
    ("H02", "fpv_rosbag", 2.0, "00:39:44"),
    ("H01", "fpv_video_5x", 0.1, "00:13:51"),
    ("H01", "output_rosbag", 10.2, "01:17:45"),
    ("H01", "fpv_rosbag", 3.8, "01:17:27"),
)
OUTPUT_FILES = frozenset(
    {
        "manifest.json",
        "subtgraph_worlds.jsonl",
        "darpa_worlds.jsonl",
        "marble_inventory.jsonl",
        "sample_sft.jsonl",
        "sample_offline_grpo.jsonl",
        "sample_provenance.jsonl",
        "sample_source.dot",
        "license_subtgraph.txt",
        "license_darpa_subt.txt",
        "license_apache_2.0_full.txt",
        "checksums.sha256",
    }
)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def load_pins():
    path = Path(__file__).with_name("source_pins.json")
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != PIN_SHA256:
        raise ValueError("Source pin list differs from the reviewed version")
    pins = json.loads(contents)
    if set(pins) != {"subtgraph", "darpa_subt"} or len(pins["subtgraph"]) != 76 or len(pins["darpa_subt"]) != 70:
        raise ValueError("Source pin list has an unexpected shape")
    return pins


def verify_source_file(path, root, expected):
    relative = path.relative_to(root).as_posix()
    actual = sha256(path.read_bytes()).hexdigest()
    if expected.get(relative) != actual:
        raise ValueError(f"Source file differs from pinned Git content: {relative}")
    return actual


def read_topology(path):
    """Statically decode the pinned NumPy pickle's float64 buffer, without unpickling."""
    data = path.read_bytes()
    operations = list(pickletools.genops(data))
    names = [operation.name for operation, _, _ in operations]
    if names[0] != "PROTO" or names[-1] != "STOP" or names.count("BINBYTES") != 1:
        raise ValueError(f"Unexpected pickle structure: {path}")
    if any(name in {"PERSID", "BINPERSID", "EXT1", "EXT2", "EXT4"} for name in names):
        raise ValueError(f"Unsupported pickle opcode: {path}")
    strings = [value for operation, value, _ in operations if operation.name.endswith("BINUNICODE")]
    if not {"numpy.core.multiarray", "_reconstruct", "numpy", "ndarray", "dtype", "f8", "<"}.issubset(strings):
        raise ValueError(f"Unexpected pickle dtype: {path}")
    first_mark = names.index("MARK")
    shape_end = names.index("TUPLE3", first_mark)
    shape_values = [
        value for operation, value, _ in operations[first_mark + 1 : shape_end] if operation.name.startswith("BININT")
    ]
    if len(shape_values) != 4 or shape_values[0] != 1:
        raise ValueError(f"Unexpected pickle shape: {path}")
    levels, height, width = shape_values[1:]
    payload = next(value for operation, value, _ in operations if operation.name == "BINBYTES")
    if min(levels, height, width) < 1 or len(payload) != levels * height * width * 8:
        raise ValueError(f"Invalid topology dimensions: {path}")
    values = tuple(value for (value,) in struct.iter_unpack("<d", payload))
    counts = Counter(values)
    if set(counts) - {0.0, 1.0, 10.0}:
        raise ValueError(f"Unexpected topology cell value: {path}")
    edge_count = 0
    for level in range(levels):
        for y in range(height):
            for x in range(width):
                index = (level * height + y) * width + x
                if values[index] == 0:
                    continue
                if x + 1 < width and values[index + 1] != 0:
                    edge_count += 1
                if y + 1 < height and values[index + width] != 0:
                    edge_count += 1
    return [levels, height, width], {str(int(k)): v for k, v in sorted(counts.items())}, edge_count


def read_dot(path):
    vertices = {}
    edges = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := DOT_VERTEX.match(line):
            vertices[int(match[1])] = match[2]
        elif match := DOT_EDGE.match(line):
            edges.append((int(match[1]), int(match[2]), int(match[3])))
    if not vertices or not edges or any(a not in vertices or b not in vertices for a, b, _ in edges):
        raise ValueError(f"Unexpected DOT graph: {path}")
    return vertices, edges


def distances_to(graph, target):
    steps = {target: 0}
    queue = deque([target])
    while queue:
        current = queue.popleft()
        for neighbor in graph[current]:
            if neighbor not in steps:
                steps[neighbor] = steps[current] + 1
                queue.append(neighbor)
    return steps


def sample_rows(path, source_hash):
    _, edges = read_dot(path)
    pairs = sorted((min(a, b), max(a, b)) for a, b, _ in edges)
    graph = {}
    for a, b in pairs:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    sft = []
    grpo = []
    provenance = []
    for current, target in ((2, 17), (24, 0), (4, 17)):
        steps = distances_to(graph, target)
        neighbors = sorted(graph[current])
        best = min(steps[node] for node in neighbors)
        rewards = [float(steps[node] == best and best < steps[current]) for node in neighbors]
        if len(set(rewards)) != 2 or sum(rewards) != 1:
            raise ValueError("Sample does not have one unique progress action")
        prompt = [
            {
                "role": "system",
                "content": "You are the explorer in a symbolic tunnel map. Choose one adjacent tile on a shortest unweighted route to the assigned target. Output exactly one JSON object with string keys kind, target, message. Set message to an empty string.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"current_tile": current, "target_tile": target, "neighbors": neighbors, "edges": pairs},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            },
        ]
        completions = [
            [
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"kind": "move", "target": str(node), "message": ""}, sort_keys=True, separators=(",", ":")
                    ),
                }
            ]
            for node in neighbors
        ]
        row_id = f"darpa-simple_urban_02-{current}-to-{target}"
        sft.append({"id": row_id, "messages": prompt + completions[rewards.index(1.0)]})
        grpo.append({"id": row_id, "prompt": prompt, "completions": completions, "rewards": rewards})
        provenance.append(
            {
                "id": row_id,
                "source": "osrf/subt",
                "source_commit": DARPA_COMMIT,
                "source_path": "subt_ign/worlds/simple_urban_02.dot",
                "source_sha256": source_hash,
                "target_origin": "synthetic assignment to a real graph tile",
                "reward_rule": "1 iff the move is the unique shortest-hop progress action; 0 otherwise",
                "reward_is_mission_outcome": False,
                "audit_only": True,
            }
        )
    return sft, grpo, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subtgraph-dir", type=Path, required=True)
    parser.add_argument("--darpa-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pins = load_pins()
    args.out.mkdir(parents=True, exist_ok=True)
    unexpected = {path.name for path in args.out.iterdir()} - OUTPUT_FILES
    if unexpected:
        raise ValueError(f"Unexpected files in audit output directory: {sorted(unexpected)}")
    worlds = []
    for path in sorted(args.subtgraph_dir.glob("benchmark/*/*/.metadata/subtgraph.topological.pkl")):
        relative = path.relative_to(args.subtgraph_dir).as_posix()
        family, number = relative.split("/")[1:3]
        source_hash = verify_source_file(path, args.subtgraph_dir, pins["subtgraph"])
        shape, counts, graph_edges = read_topology(path)
        worlds.append(
            {
                "source": "subtgraph",
                "source_path": relative,
                "sha256": source_hash,
                "bytes": path.stat().st_size,
                "world_id": f"{family}/{number}",
                "candidate_split": "train" if int(number) <= 15 else "validation" if int(number) <= 20 else "test",
                "training_eligible": False,
                "shape_levels_y_x": shape,
                "cell_counts": counts,
                "four_neighbor_edges": graph_edges,
            }
        )
    if len(worlds) != 75 or Counter(row["world_id"].split("/")[0] for row in worlds) != {
        "lavatube": 25,
        "natural": 25,
        "operational": 25,
    }:
        raise ValueError("Expected 25 SubTGraph worlds in each of three families")
    if {row["source_path"] for row in worlds} != set(pins["subtgraph"]) - {"LICENSE"}:
        raise ValueError("SubTGraph inventory differs from pinned source paths")
    graphs = []
    for path in sorted(args.darpa_dir.glob("subt_ign/worlds/**/*.dot")):
        relative = path.relative_to(args.darpa_dir).as_posix()
        source_hash = verify_source_file(path, args.darpa_dir, pins["darpa_subt"])
        vertices, edges = read_dot(path)
        name = path.stem
        split = "test_holdout" if "final" in relative else "validation" if "practice" in name else "train_candidate"
        graphs.append(
            {
                "source": "darpa_subt",
                "source_path": relative,
                "sha256": source_hash,
                "bytes": path.stat().st_size,
                "world_id": name,
                "candidate_split": split,
                "training_eligible": False,
                "vertex_count": len(vertices),
                "edge_count": len(edges),
                "edge_weight_semantics": "heuristic radio visibility cost, not travel time",
            }
        )
    if len(graphs) != 68 or len({row["world_id"] for row in graphs}) != len(graphs):
        raise ValueError("Expected 68 distinct DARPA DOT worlds")
    if {row["source_path"] for row in graphs} != set(pins["darpa_subt"]) - {"LICENSE", "COPYING"}:
        raise ValueError("DARPA inventory differs from pinned source paths")
    splits_by_hash = {}
    for row in graphs:
        splits_by_hash.setdefault(row["sha256"], set()).add(row["candidate_split"])
    if any(len(splits) > 1 for splits in splits_by_hash.values()):
        raise ValueError("Identical DARPA graphs cross candidate splits")
    sample_path = args.darpa_dir / "subt_ign/worlds/simple_urban_02.dot"
    sample_hash = verify_source_file(sample_path, args.darpa_dir, pins["darpa_subt"])
    (args.out / "sample_source.dot").write_bytes(sample_path.read_bytes())
    for source_dir, source_pins, input_name, output_name in (
        (args.subtgraph_dir, pins["subtgraph"], "LICENSE", "license_subtgraph.txt"),
        (args.darpa_dir, pins["darpa_subt"], "LICENSE", "license_darpa_subt.txt"),
        (args.darpa_dir, pins["darpa_subt"], "COPYING", "license_apache_2.0_full.txt"),
    ):
        source_path = source_dir / input_name
        verify_source_file(source_path, source_dir, source_pins)
        contents = source_path.read_bytes()
        if input_name == "COPYING":
            contents = contents.rstrip(b"\n") + b"\n"
        (args.out / output_name).write_bytes(contents)
    sft, grpo, provenance = sample_rows(sample_path, sample_hash)
    marble = [
        {
            "source": "marble_subt_finals",
            "source_url": MARBLE_PAGE,
            "agent": agent,
            "artifact": artifact,
            "publisher_size_gb": size,
            "publisher_duration": duration,
            "raw_inspected": False,
            "sha256": None,
            "candidate_split": "field_holdout_unavailable",
            "training_eligible": False,
        }
        for agent, artifact, size, duration in MARBLE_ARTIFACTS
    ]
    manifest = {
        "schema": 1,
        "package_status": "audit_only; no training authorized or run",
        "captured_on": "2026-12-06",
        "builder_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_pinlist_sha256": PIN_SHA256,
        "sources": {
            "subtgraph": {
                "repository": "https://github.com/LTU-RAI/SubTGraph",
                "benchmark_commit": SUBTGRAPH_COMMIT,
                "generator_commit": "1fd287906210cfded87545d600513646de364b10",
                "license": "MIT repository LICENSE; benchmark/Zenodo data rights unverified",
                "raw_format": "NumPy pickle topology matrices",
                "worlds": len(worlds),
                "candidate_split_counts": dict(Counter(row["candidate_split"] for row in worlds)),
                "training_eligible": False,
            },
            "darpa_subt": {
                "repository": "https://github.com/osrf/subt",
                "commit": DARPA_COMMIT,
                "license": "Apache-2.0 repository LICENSE; DOT files have no per-file notice",
                "raw_format": "DOT visibility graphs",
                "worlds": len(graphs),
                "candidate_split_counts": dict(Counter(row["candidate_split"] for row in graphs)),
                "training_eligible": False,
            },
            "marble_subt_finals": {
                "publisher": "CU Boulder ARPG / Team MARBLE",
                "url": MARBLE_PAGE,
                "version": "unversioned webpage accessed 2026-12-06",
                "license": "Apache-2.0 claimed on publisher page; archive notices not inspected",
                "raw_format": "ROS bags and videos on Google Drive",
                "artifacts_listed": len(marble),
                "candidate_split_counts": {"field_holdout_unavailable": len(marble)},
                "raw_artifacts_inspected": 0,
                "training_eligible": False,
            },
        },
        "labels": "Only route-example targets and rewards are synthetic; no source provides rescue decision labels",
        "split_policy": "No world occurs in multiple candidate splits; MARBLE is reserved for field holdout; all sources remain training-ineligible pending audit",
        "sample_format": "Halo SFT messages and Offline GRPO prompt/completions/rewards; examples only",
        "sample_source_copy": "sample_source.dot",
        "license_evidence_copies": ["license_subtgraph.txt", "license_darpa_subt.txt", "license_apache_2.0_full.txt"],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, rows in (
        ("subtgraph_worlds.jsonl", worlds),
        ("darpa_worlds.jsonl", graphs),
        ("marble_inventory.jsonl", marble),
        ("sample_sft.jsonl", sft),
        ("sample_offline_grpo.jsonl", grpo),
        ("sample_provenance.jsonl", provenance),
    ):
        write_jsonl(args.out / name, rows)
    files = sorted(args.out / name for name in OUTPUT_FILES if name != "checksums.sha256")
    (args.out / "checksums.sha256").write_text(
        "".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
