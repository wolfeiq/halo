"""Amendment 3. Preserve the full A2 evidence, with a single reconstructed panel."""

import json

from ..a2 import LOCAL as OLD_CACHE
from ..a2 import REG as PARENT
from ..a2 import ROOT
from ..common import checked

REG = "7cc1d0f9a7cd8c1e7476d05c027cb2eca9cff0397558b338602aa5157f5d235b"
A = json.loads(checked(ROOT / "protocol-collapse-v1-amendment-3.json", REG))
if A["amendment_2_sha256"] != PARENT:
    raise ValueError("Incorrect parent")
PRIOR = ROOT / "a2"
OUT = ROOT / "a3"
LOCAL = OLD_CACHE.parent / "a3"
SPLIT, NAME, MODEL, KEY = "test-iid", "mine-a20", "gen_a", "REPORT15"
NEW = OUT / "mine-a20-test-iid.jsonl.gz"
SEAL = OUT / "roster-seal.json"
