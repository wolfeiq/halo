"""Fresh population only. No consumer of the retired mission or language files."""

import json

from ..common import KINDS, PROTOCOL, SPLITS, checked
from ..common import LOCAL as CACHE
from ..common import OUT as ROOT
from ..common import P as P
from ..common import write as write

REG = "74c056be0645d452926663d688de2288881879e0414de82caf011cc8919e6793"
A = json.loads(checked(ROOT / "protocol-collapse-v1-amendment-2.json", REG))
if A["parent_protocol_sha256"] != PROTOCOL:
    raise ValueError("Wrong registration")
checked(ROOT / "protocol-collapse-v1-amendment-1.json", A["amendment_1_sha256"])
OUT = ROOT / "a2"
LOCAL = CACHE / "a2"


def panels():
    for split in SPLITS:
        for kind in KINDS:
            for i in range(4, 6) if split == "test-new-site" else range(4):
                yield split, f"{kind}-a2{i}"


def bankpath(split, name):
    return LOCAL / "banks" / split / (name + ".json")


def address(split, name):
    return OUT / "rosters" / name.split("-")[0] / name / (split + ".jsonl.gz")


def fresh(split, name):
    if (split, name) not in set(panels()):
        raise ValueError("Unknown or retired panel")
