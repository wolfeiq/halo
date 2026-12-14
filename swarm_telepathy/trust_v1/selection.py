"""Choose candidates and checkpoints exclusively on the cluster validation shards."""

import json
from collections import defaultdict

from .common import CLUSTERS, OUT, P, lines, readrows, write
from .fit import configurations, name, paths


def run():
    grouped = defaultdict(list)
    combined = []
    uploads = []
    for f in ("logistic", "boosted"):
        for conf in configurations():
            tag = name(conf)
            docs = []
            for seed in P["seeds"]["classifiers"]:
                folder, _ = paths(f, seed, tag)
                d = json.loads((folder / "receipt.json").read_bytes())
                docs.append(d)
                combined.append(d)
                for r in readrows(folder / "uploads.jsonl.gz"):
                    uploads.append(dict(family=f, tag=tag, seed=seed, **r))
            ts = docs[0]["curve"]
            for i, t in enumerate(ts):
                assert all(d["curve"][i]["version"] == t["version"] for d in docs)
                # Four clusters per seed, 64 of each validation stratum.
                scores = [
                    sum(d["curve"][i]["validation"][c][j] for d in docs for c in CLUSTERS) / (64 * 4 * len(docs))
                    for j in (0, 1)
                ]
                group = conf[0] + ("_personal" if conf[1] else "")
                grouped[f, group].append(
                    {
                        "family": f,
                        "method": group,
                        "tag": tag,
                        "conf": conf,
                        "index": i,
                        "version": t["version"],
                        "time": t["time"],
                        "other": scores[1],
                        "all": sum(scores) / 2,
                    }
                )

    def rank(x):
        return (-x["other"], -x["all"], x["time"], x["tag"], x["family"])

    winners = [min(g, key=rank) for g in grouped.values()]
    eligible = [r for r in winners if r["conf"][0] not in ("avg", "local", "pooled")]
    winner = min(eligible, key=rank)
    lines(OUT / "validation-trajectories.jsonl.gz", combined)
    lines(OUT / "upload-ledger.jsonl.gz", uploads)
    write(
        OUT / "validation-lock.json",
        {
            "selected": winner,
            "arms": winners,
            "validation_layouts": 512,
            "training_seeds": P["seeds"]["classifiers"],
            "test_scores_read": 0,
        },
    )
    print("Selected solely on validation", winner, flush=True)  # noqa: T201


if __name__ == "__main__":
    run()
