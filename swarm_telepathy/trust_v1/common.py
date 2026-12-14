"""Protocol-checked inputs and study evidence."""

import gzip
import json
import random
from hashlib import sha256
from pathlib import Path

from swarm_telepathy.unaided_registration import checked, encoded, write_once

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "swarm_telepathy/results/trust-v1"
LOCAL = ROOT / ".cache/trust-v1"
V3 = OUT.parent / "interaction-v3"
P = json.loads(
    checked(OUT / "protocol-trust-v1.json", "11786654c89acecef568dfaf131b4a8a2557bdf46ef34466bdda11725d76aebf")
)
CLUSTERS = "ABCD"
TYPES = ("structured", "train", "held", "hosted")


def key(*parts):
    return sha256(encoded(parts)).hexdigest()


def rng(*parts):
    return random.Random(key(*parts))


def write(path, obj):
    write_once(path, encoded(obj))


def lines(path, records):
    write_once(path, gzip.compress(b"".join(encoded(row) for row in records), mtime=0))


def readrows(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def shard(c, split):
    return LOCAL / "clients" / c / (split + ".jsonl.gz")
