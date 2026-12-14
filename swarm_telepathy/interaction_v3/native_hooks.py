"""Lightweight deterministic marker overlay shared by grid and native sensors."""

import hashlib
import json


def marker_flip(cid, dock, ordinal, kind):
    raw = (
        json.dumps(["interaction-v3/fault", cid, dock, ordinal, kind], sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    return int(hashlib.sha256(raw).hexdigest()[:13], 16) / 16**13 < 0.02


def observe_marker(state, cid, dock, detected):
    visits = state.setdefault("marker_visits", {})
    visits[dock] = visits.get(dock, 0) + 1
    kind = "absent" if detected else "present"
    flip = marker_flip(cid, dock, visits[dock], kind)
    return bool(detected) ^ flip, {
        "layout_id": cid,
        "dock": dock,
        "ordinal": visits[dock],
        "measured": detected,
        "flip": flip,
        "kind": kind,
    }
