"""Inputs and immutable evidence for the frozen interaction study."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

from swarm_telepathy.unaided_registration import checked, encoded, write_once

REPO = Path(__file__).resolve().parents[2]
RESULT = REPO / "swarm_telepathy/results/interaction-v3"
CACHE = REPO / ".cache/interaction-v3"
CACHE.mkdir(parents=True, exist_ok=True)
PROTOCOL = json.loads(
    checked(
        RESULT / "protocol-interaction-v3.json", "5eff97b4cedd9910e35e44b34b1daa0dfb1bb670249c97451b69bf6d1c6b05bf"
    )
)
KINDS = ("ordinary", "stale", "conflict")


def key(*parts):
    return sha256(encoded(parts)).hexdigest()


def save(name, value):
    write_once(RESULT / name, encoded(value))


def save_rows(name, rows):
    write_once(RESULT / name, gzip.compress(b"".join(encoded(row) for row in rows), mtime=0))


def rows(name):
    with gzip.open(RESULT / name, "rt", encoding="utf-8") as file:
        yield from map(json.loads, file)
