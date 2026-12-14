"""Publish checksummed width-one mission results and resume an interrupted fixed-roster score."""

import json
import os
import time
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .delivery_missions import summarize_missions
from .delivery_route_policy import summarize_routes


def score_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def publish_score(path, value):
    """Replace a result only after its complete JSON representation has been flushed."""
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def score_resumable(cases, mode, output, identity, score, *, route_plan=False, durability_dir=None):
    """Restore verified episodes, score missing cases once, and pool them in the original order."""
    directory = output / "case-receipts" / mode
    directory.mkdir(parents=True, exist_ok=True)
    by_id = {c["case_id"]: c for c in cases}
    if len(cases) != len(by_id):
        raise ValueError("A resumable score requires unique case IDs")
    expected = {score_digest(key) + ".json": key for key in by_id}
    episodes = {}
    for path in directory.glob("*.json"):
        key = expected.get(path.name)
        wrapper = json.loads(path.read_bytes())
        payload = wrapper["payload"]
        episode = payload["episode"]
        if (
            key is None
            or wrapper["sha256"] != score_digest(payload)
            or payload["identity_sha256"] != identity
            or payload["mode"] != mode
            or episode["case_id"] != key
            or episode["geometry_sha256"] != by_id[key]["geometry_sha256"]
            or episode["split"] != by_id[key]["split"]
        ):
            raise ValueError(f"Score receipt conflicts with the registered case, controller or digest in {path}")
        episodes[key] = episode
    if (output / f"{mode}.json").exists() and len(episodes) != len(cases):
        raise ValueError(f"Completed {mode} score lacks complete mission receipts")
    for case in cases:
        key = case["case_id"]
        if key in episodes:
            continue
        (episode,) = score([case])["episodes"]
        if episode["case_id"] != key or episode["geometry_sha256"] != case["geometry_sha256"]:
            raise ValueError("Live episode does not match the requested case")
        payload = {"identity_sha256": identity, "mode": mode, "episode": episode}
        digest = score_digest(payload)
        publish_score(directory / (score_digest(key) + ".json"), {"payload": payload, "sha256": digest})
        if durability_dir is not None:
            durability_dir.mkdir(exist_ok=True, parents=True)
            marker = durability_dir / f"case-{digest}"
            marker.with_suffix(".waiting").touch()
            until = time.monotonic() + 300
            while not marker.with_suffix(".ack").is_file():
                if time.monotonic() >= until:
                    raise TimeoutError(f"Mission receipt {digest} has no durable-volume acknowledgement")
                time.sleep(0.25)
        episodes[key] = episode
    result = summarize_missions([episodes[c["case_id"]] for c in cases])
    if route_plan:
        result["summary"]["route_metrics"] = summarize_routes(result["episodes"])
    return result
