"""Evaluate the frozen v3 movement/marker clock after a delayed pre-departure reply."""

import json
from hashlib import sha256

import numpy as np

from swarm_telepathy.interaction_v3.policies import Mission
from swarm_telepathy.recovery_pair.controller import wire

from .common import CLUSTERS, OUT, P, lines, readrows, shard
from .features import Dataset, phrases, probs, render
from .scoring import params
from .world import datapath


def outcomes(case, r, reference):
    cfg = case["settings"]
    pk = r["packets"]
    delay = pk[2]["delay"]
    deadline = cfg["deadline_step"]
    assert 51 + delay < deadline
    # The source v3 post-exchange clock starts at 51. Translating its deadline by the
    # actual delay preserves every remaining-time and move-budget comparison.
    effective = {**case, "settings": {**cfg, "deadline_step": deadline - delay}}
    check = {"tick": 48, "bearing": pk[2]["bearing"], "rule": None}
    obs = {
        "case": r["case"],
        "kind": r["stratum"],
        "packets": [(p["acq"], p["bearing"]) for p in pk[:2]],
        "first": reference["initial"],
        "dispatch_prompt_hash": reference["initial_prompt"],
        "dispatch": [reference["initial_probs"]],
        "checks": {"departure": check},
    }
    m = Mission(effective, obs)
    result = []
    for dock in r["chart"]:
        check["rule"] = dock
        sim = m.trial("always_departure", "combined")
        transport = {}
        for p in pk[:2]:
            wire(transport, p["arr"], "bearing", p["bearing"], p["acq"])
        wire(transport, 47, "dispatch", reference["initial"])
        wire(transport, 48, "recheck", reference["initial"])
        wire(transport, pk[2]["arr"], "bearing", pk[2]["bearing"], pk[2]["acq"])
        wire(transport, pk[2]["arr"] + 1, "reply", dock)
        assert [p["value"] for p in transport["wire"]] == [p["value"] for p in sim["wire"]]
        result.append(
            {
                "dock": dock,
                "delivered": bool(sim["delivered"]),
                "reason": sim["reason"],
                "tick": sim["tick"] + delay,
                "control_bytes": sum(p["bytes"] for p in transport["wire"]),
                "moves": sim["moves"],
                "visits": [dict(v, tick=v["tick"] + delay) for v in sim["visits"]],
            }
        )
    return result


def run():
    routing = json.loads((OUT / "transport-decision.json").read_bytes())
    assert routing["mode"] == "separate_evidence"
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    host = phrases()
    reference = {r["case"]: r for r in readrows(OUT / "frozen-v3-grid-radio.jsonl.gz")}
    details = []
    matrix = []
    lag = []
    bayes_rows = []
    for c in CLUSTERS:
        rec = list(readrows(datapath(c, "delivery")))
        ds = Dataset(rec, "mixed", host, local_fallback=True)
        cases = list(readrows(shard(c, "delivery")))
        bycase = [outcomes(case, r, reference[r["case"]]) for case, r in zip(cases, rec, strict=True)]
        edbytes = []
        receipts = []
        for r in rec:
            packets = []
            for source in range(3):
                value, surface, _ = render(r, source, "mixed", host, local_fallback=True)
                body = (
                    value
                    if isinstance(value, str)
                    else json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                ).encode("utf-8")
                # The public condition envelope remains available when the prose parser fails.
                packet = f"{r['cell']:02d}|".encode("ascii") + body
                packets.append(
                    {
                        "surface": surface,
                        "body_bytes": len(body),
                        "envelope_bytes": len(packet) - len(body),
                        "bytes": len(packet),
                        "sha256": sha256(packet).hexdigest(),
                    }
                )
            edbytes.append(sum(p["bytes"] for p in packets))
            receipts.append(packets)

        def direction(r):
            return r["chart"].index(reference[r["case"]]["reply"])

        old = np.array([vals[direction(r)]["delivered"] for r, vals in zip(rec, bycase, strict=True)])

        def tally(choices, bycase=bycase, old=old, edbytes=edbytes):
            picked = [vals[i] for vals, i in zip(bycase, choices, strict=True)]
            now = np.array([r["delivered"] for r in picked])
            return {
                "n": len(now),
                "delivered": int(now.sum()),
                "broken": int((old & ~now).sum()),
                "rescued": int((~old & now).sum()),
                "ticks": sum(v["tick"] for v in picked),
                "mission_radio_bytes": sum(v["control_bytes"] for v in picked),
                "evidence_utf8_bytes": sum(edbytes),
                "total_bytes": sum(v["control_bytes"] for v in picked) + sum(edbytes),
            }

        for r, e, packets, opts in zip(rec, edbytes, receipts, bycase, strict=True):
            details.append(
                {
                    "case": r["case"],
                    "cluster": c,
                    "stratum": r["stratum"],
                    "deadline": r["deadline"],
                    "wait": r["packets"][2]["delay"],
                    "evidence_bytes": e,
                    "evidence_packet_receipts": packets,
                    "reference": reference[r["case"]]["reply"],
                    "options": opts,
                }
            )
        for m, choices in (
            ("frozen_v3", [direction(r) for r in rec]),
            ("bayes", [np.argmax(r["bayes"]) for r in rec]),
        ):
            bayes_rows.append(dict(cluster=c, method=m, **tally(choices)))
        for arm in lock["arms"]:
            for seed in P["seeds"]["classifiers"]:
                w, b = params(arm, seed, c)
                choice = probs(ds.x, w, b).argmax(1)
                matrix.append(dict(cluster=c, seed=seed, family=arm["family"], method=arm["method"], **tally(choice)))
                if arm == lock["selected"]:
                    for behind in (0, 1, 2, 4):
                        ii = max(arm["index"] - behind, 0)
                        a, z = params(arm, seed, c, ii)
                        lag.append(
                            dict(cluster=c, seed=seed, lag=behind, version=ii, **tally(probs(ds.x, a, z).argmax(1)))
                        )
    for n, rs in (
        ("grid-outcomes", details),
        ("grid-arms", matrix),
        ("grid-lag", lag),
        ("grid-references", bayes_rows),
    ):
        lines(OUT / (n + ".jsonl.gz"), rs)


if __name__ == "__main__":
    run()
