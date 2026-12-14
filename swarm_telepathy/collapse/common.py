"""Protocol-locked inputs, content addresses and durable outputs."""

import gzip
import json
import random
from hashlib import sha256
from pathlib import Path


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return data


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing registration differs for {path.name}")
        return
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_bytes(data)
    temp.replace(path)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "swarm_telepathy/results/collapse-v1"
LOCAL = ROOT / ".cache/collapse-v1"
CACHE = LOCAL / "rtx-hf"


def snapshot(repo, revision):
    return CACHE / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


PROTOCOL = "54c730d41c38332972fc914b63df18fac045393e22d8acef16828d6e3f4765ce"
P = json.loads(checked(OUT / "protocol-collapse-v1.json", PROTOCOL))
KINDS = tuple(P["sites"])
FRAMES = P["language"]["strata"]
RULES = P["language"]["rule_strata"]
SPLITS = [part for part in P["rosters"] if part not in ("test-human", "isolation")]


def digest(*args):
    return sha256(encoded(args)).hexdigest()


def rng(group, *args):
    return random.Random(digest(P["seeds"][group], *args))


def write(path, data):
    write_once(path, encoded(data))


def save_rows(path, data):
    write_once(path, gzip.compress(b"".join(encoded(row) for row in data), mtime=0))


def rows(path):
    with gzip.open(path) as file:
        yield from map(json.loads, file)


def panels():
    raise RuntimeError("Retired population. Use collapse.a2.panels for Amendment 2.")
