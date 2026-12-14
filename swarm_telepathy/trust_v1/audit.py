"""Audit the virtual clock, weight receipts and raw-data boundary."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from .clock import schedule
from .common import OUT, readrows, write
from .fit import paths


def run():
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    runs = list(readrows(OUT / "validation-trajectories.jsonl.gz"))
    all_uploads = list(readrows(OUT / "upload-ledger.jsonl.gz"))
    groups = {}
    for u in all_uploads:
        groups.setdefault((u["family"], u["seed"], u["tag"]), []).append(u)
    private = []
    shared = {}
    seen = set()
    sizes = Counter()
    for r in runs:
        conf = r["conf"]
        remote = conf[0] not in ("local", "pooled")
        k = conf[2]
        clk = schedule(k)
        assert r["steps"] == 640 and len(r["curve"]) > 1 and r["curve"][-1]["time"] <= 320
        events = [e for e in clk if e[0] == "upload"]
        uu = groups.get((r["family"], r["seed"], r["tag"]), [])
        assert len(uu) == (len(events) if remote else 0)
        if remote:
            for e, u in zip(events, uu, strict=True):
                _, c, i, start, end, pull, ver = e
                assert (u["cluster"], u["job"], u["start"], u["upload"], u["pull"], u["upload_version"], u["tau"]) == (
                    c,
                    i,
                    start,
                    end,
                    pull,
                    ver,
                    ver - pull,
                )
                assert u["bytes"] == (31712 if conf[0] == "scaffold" else 15856) and len(u["sha256"]) == 64
            assert not r["raw_pooled_bytes"]
        assert sum(u["bytes"] for u in uu) == r["total_upload"]
        assert (r["raw_pooled_bytes"] > 0) == (conf[0] == "pooled")
        folder, client = paths(r["family"], r["seed"], r["tag"])
        assert sha256((folder / "shared.npz").read_bytes()).hexdigest() == r["shared_sha256"]
        arms = [a for a in lock["arms"] if a["family"] == r["family"] and a["tag"] == r["tag"]]
        for a in arms:
            i = a["index"]
            ident = f"{a['family']}_{a['method']}_{r['seed']}"
            assert ident not in seen
            seen.add(ident)
            if conf[0] != "local":
                with np.load(folder / "shared.npz") as file:
                    w = file["weights"]
                    shared[ident] = w[i]
                    if a == lock["selected"]:
                        for lag in (1, 2, 4):
                            shared[ident + f"_lag{lag}"] = w[max(0, i - lag)]
            if conf[0] == "local" or conf[1]:
                for c, p in client.items():
                    with np.load(p) as file:
                        b = file["weights"][i]
                    private.append(
                        {
                            "cluster": c,
                            "model": ident,
                            "sha256": sha256(b.astype("<f4").tobytes()).hexdigest(),
                            "shape": list(b.shape),
                        }
                    )
        sizes[conf[0]] += len(uu)
    assert len(runs) == 240 and len(seen) == 120
    with (OUT / "shared-checkpoints.npz").open("wb") as file:
        np.savez_compressed(file, **shared)
    write(
        OUT / "systems-audit.json",
        {
            "fits": len(runs),
            "selected_checkpoints": len(seen),
            "registered_uploads": len(all_uploads),
            "uploads_by_algorithm": dict(sizes),
            "per_upload_fp32_bytes": 15856,
            "scaffold_bytes": 31712,
            "client_updates_per_fit": 128,
            "minibatch_steps_per_fit": 640,
            "private_commitments": private,
            "raw_training_uploads_in_federated_arms": 0,
        },
    )


if __name__ == "__main__":
    run()
