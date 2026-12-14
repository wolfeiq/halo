"""Export pinned SubT SDF worlds paired with audited visibility graphs."""

import argparse
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .source_audit import DARPA_COMMIT, load_pins, verify_source_file, write_jsonl
from .source_scenarios import SPLIT_PRIORITY, build_leakage_groups, build_worlds

WORLD_ROOT = "subt_ign/worlds/"
KNOWN_MALFORMED_SDF_SHA256 = "1c67c6b0d17064dee0205e86b4d9ed39ee5876b25f0a4a8c6c9b67ad70aa922a"


def git_bytes(repo, path):
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{DARPA_COMMIT}:{path}"],
        capture_output=True,
        check=True,
    )
    return result.stdout


def git_paths(repo):
    result = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", DARPA_COMMIT, WORLD_ROOT],
        capture_output=True,
        check=True,
        text=True,
    )
    return set(result.stdout.splitlines())


def parse_scene(source_bytes, world_id):
    """Return source SDF structure and resource references without running a simulator."""
    try:
        root = ET.fromstring(source_bytes)
        xml_well_formed = True
    except ET.ParseError as exc:
        if world_id != "final_prelim_01" or sha256(source_bytes).hexdigest() != KNOWN_MALFORMED_SDF_SHA256:
            raise ValueError(f"Unexpected malformed SDF for {world_id}") from exc
        # This pinned file has --reqtype inside a comment, which XML forbids.
        root = ET.fromstring(re.sub(rb"<!--.*?-->", b"", source_bytes, flags=re.DOTALL))
        xml_well_formed = False
    worlds = root.findall("world")
    if root.tag != "sdf" or len(worlds) != 1 or worlds[0].get("name") != world_id:
        raise ValueError(f"SDF must contain exactly the named world {world_id}")
    world = worlds[0]
    includes = [
        {"name": item.findtext("name"), "uri": item.findtext("uri"), "pose": item.findtext("pose")}
        for item in world.findall("include")
    ]
    uris = [item.text.strip() for item in root.iter("uri") if item.text and item.text.strip()]
    fuel = [uri for uri in uris if "fuel.ignitionrobotics.org" in uri or "fuel.gazebosim.org" in uri]
    return {
        "sdf_version": root.get("version"),
        "source_xml_well_formed": xml_well_formed,
        "world_name": world.get("name"),
        "include_count": len(includes),
        "includes": includes,
        "uri_reference_count": len(uris),
        "uri_references": uris,
        "fuel_uri_reference_count": len(fuel),
        "fuel_uri_unversioned_count": sum(not has_fuel_model_version(uri) for uri in fuel),
    }


def has_fuel_model_version(uri):
    """Recognize a numbered Fuel model version after the model name."""
    parts = uri.rstrip("/").split("/models/", 1)
    if len(parts) != 2:
        return False
    model_parts = parts[1].split("/")
    return len(model_parts) >= 2 and model_parts[1].isdigit()


def assign_sdf_splits(rows):
    """Promote identical SDF bytes to their most restrictive topology split."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["sdf_sha256"]].append(row)
    identical = []
    for members in groups.values():
        split = max((row["topology_effective_split"] for row in members), key=SPLIT_PRIORITY.__getitem__)
        for row in members:
            row["effective_split"] = split
        if len(members) > 1:
            identical.append({"world_ids": sorted(row["world_id"] for row in members), "effective_split": split})
    return sorted(identical, key=lambda group: group["world_ids"])


def build_package(repo, output):
    pins = load_pins()["darpa_subt"]
    dot_paths = sorted(path for path in pins if path.endswith(".dot"))
    sdf_paths = {path[:-4] + ".sdf" for path in dot_paths}
    available = git_paths(repo)
    if len(dot_paths) != 68 or not sdf_paths <= available:
        raise ValueError("Pinned DOT worlds do not have exactly 68 paired SDF worlds")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty")

    with tempfile.TemporaryDirectory(prefix="darpa-sdf-source-") as stage_name:
        stage = Path(stage_name)
        for path in ("LICENSE", "COPYING", *dot_paths):
            destination = stage / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(git_bytes(repo, path))
            verify_source_file(destination, stage, pins)
        worlds = build_worlds(stage, pins)
        topology_groups, _ = build_leakage_groups(worlds)

    package_license = git_bytes(repo, "subt_ign/package.xml")
    if ET.fromstring(package_license).findtext("license") != "Apache 2.0":
        raise ValueError("SubT package license differs from Apache 2.0")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    fuel_uses = defaultdict(lambda: {"references": 0, "world_ids": set()})
    for world in worlds:
        source_dot = world["source_path"]
        source_sdf = source_dot[:-4] + ".sdf"
        data = git_bytes(repo, source_sdf)
        metadata = parse_scene(data, world["world_id"])
        destination = output / "sdf" / source_sdf
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        for uri in metadata["uri_references"]:
            if "fuel.ignitionrobotics.org" in uri or "fuel.gazebosim.org" in uri:
                fuel_uses[uri]["references"] += 1
                fuel_uses[uri]["world_ids"].add(world["world_id"])
        records.append(
            {
                "world_id": world["world_id"],
                "source": "https://github.com/osrf/subt",
                "source_commit": DARPA_COMMIT,
                "source_dot_path": source_dot,
                "source_dot_sha256": world["source_sha256"],
                "source_sdf_path": source_sdf,
                "sdf_sha256": sha256(data).hexdigest(),
                "package_sdf_path": destination.relative_to(output).as_posix(),
                "candidate_split": world["candidate_split"],
                "topology_effective_split": world["effective_split"],
                "topology_wl_sha256": world["topology_wl_sha256"],
                "source_type": "SDF world scene description",
                "simulator_observations": False,
                "simulator_actions": False,
                "training_eligible": False,
                **metadata,
            }
        )
    identical_sdf = assign_sdf_splits(records)
    fuel_inventory = [
        {
            "uri": uri,
            "references": usage["references"],
            "world_ids": sorted(usage["world_ids"]),
            "explicit_model_version": has_fuel_model_version(uri),
            "asset_license_verified": False,
            "asset_bytes_in_package": False,
        }
        for uri, usage in sorted(fuel_uses.items())
    ]
    manifest = {
        "schema": 1,
        "status": "SDF source scenes only; no Gazebo or Isaac simulator rollouts",
        "source": "https://github.com/osrf/subt",
        "source_commit": DARPA_COMMIT,
        "source_license": "Apache-2.0 repository and subt_ign package; individual Fuel models require separate review",
        "license_evidence": ["license_darpa_subt.txt", "license_apache_2.0_full.txt", "subt_ign_package.xml"],
        "paired_world_count": len(records),
        "repository_sdf_count": sum(path.endswith(".sdf") for path in available),
        "unpaired_sdf_excluded_count": sum(path.endswith(".sdf") for path in available) - len(records),
        "source_xml_not_well_formed": sorted(
            row["source_sdf_path"] for row in records if not row["source_xml_well_formed"]
        ),
        "effective_split_counts": dict(Counter(row["effective_split"] for row in records)),
        "split_policy": "same whole-world DOT topology leakage groups as source_scenarios; identical SDFs share the most restrictive split",
        "topology_similarity_groups": topology_groups,
        "identical_sdf_groups": identical_sdf,
        "fuel_uri_reference_count": sum(item["references"] for item in fuel_inventory),
        "unique_fuel_uri_count": len(fuel_inventory),
        "unversioned_fuel_uri_count": sum(not item["explicit_model_version"] for item in fuel_inventory),
        "external_model_bytes_in_package": False,
        "external_model_licenses_verified": False,
        "simulator_observations": False,
        "simulator_actions": False,
        "robot_trajectory_count": 0,
        "sft_row_count": 0,
        "offline_grpo_group_count": 0,
        "training_eligible": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_jsonl(output / "scenes.jsonl", records)
    write_jsonl(output / "fuel_uris.jsonl", fuel_inventory)
    for source_name, target_name in (
        ("LICENSE", "license_darpa_subt.txt"),
        ("COPYING", "license_apache_2.0_full.txt"),
        ("subt_ign/package.xml", "subt_ign_package.xml"),
    ):
        (output / target_name).write_bytes(git_bytes(repo, source_name))
    (output / "checksums.sha256").write_text(
        "".join(
            f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output).as_posix()}\n"
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "checksums.sha256"
        ),
        encoding="utf-8",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darpa-git", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.darpa_git.resolve()):
        parser.error("--out must be outside --darpa-git")
    manifest = build_package(args.darpa_git, args.out)
    print(  # noqa: T201
        json.dumps(
            {"worlds": manifest["paired_world_count"], "splits": manifest["effective_split_counts"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
