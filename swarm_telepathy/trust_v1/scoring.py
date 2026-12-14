"""Evaluate already selected classifier snapshots on held-out client data."""

import itertools
import json

import numpy as np
from scipy.stats import rankdata

from swarm_telepathy.delivery_env import STATIONS

from .common import CLUSTERS, OUT, P, key, lines, readrows, write
from .deployment import public_panel, score_at_owner
from .features import Dataset, phrases, probs
from .fit import paths
from .world import datapath


def params(arm, seed, client, i=None):
    if i is None:
        i = arm["index"]
    folder, private = paths(arm["family"], seed, arm["tag"])
    if arm["conf"][0] == "local":
        with np.load(private[client]) as blob:
            return blob["weights"][i], np.zeros(4, np.float32)
    with np.load(folder / "shared.npz") as blob:
        w = blob["weights"][i]
    b = np.zeros(4, np.float32)
    if arm["conf"][1]:
        with np.load(private[client]) as blob:
            b = blob["weights"][i]
    return w, b


def metrics(p, t, posterior):
    n = len(p)
    if not n:
        return {"n": 0}
    act = p.argmax(1)
    ok = act == t
    conf = p.max(1)
    i = np.arange(n)
    oracle = posterior.argmax(1)
    bins = np.minimum(9, (10 * conf).astype(int))
    quantities = [[int((bins == k).sum()), float(conf[bins == k].sum()), int(ok[bins == k].sum())] for k in range(10)]
    a = int(ok.sum())
    b = n - a
    auc = float((rankdata(conf)[ok].sum() - a * (a + 1) / 2) / (a * b)) if a * b else None
    return {
        "n": n,
        "correct": a,
        "bayes_correct": int((oracle == t).sum()),
        "bayes_expected": float(posterior.max(1).mean()),
        "oracle_gap": float(((oracle == t).sum() - a) / n),
        "ece": sum(abs(s - v) for _, s, v in quantities) / n,
        "brier": float(np.square(p - np.eye(4)[t]).sum(1).mean()),
        "auc": auc,
        "posterior_squared_distance": float(np.square(p - posterior).sum(1).mean()),
        "confidence": float(conf.mean()),
        "bayes_probability_of_choice": float(posterior[i, act].mean()),
        "bins": quantities,
    }


def chart_orders(records, p):
    # Rebuild the public compass -> station lookup from each permuted relative chart.
    h = np.array([r["heading"] for r in records])
    chart = np.array([[STATIONS.index(x) for x in r["chart"]] for r in records])
    n = len(records)
    ii = np.arange(n)[:, None]
    dirs = np.tile(np.arange(4), (n, 1))
    permutation = []
    for perm in itertools.permutations(range(4)):
        rel = dirs[:, perm]
        absolute = (rel + h[:, None]) % 4
        entries = chart[ii, absolute]
        reconstructed = np.empty_like(chart)
        reconstructed[ii, absolute] = entries
        permutation.append(reconstructed[np.arange(n), p.argmax(1)])
    votes = np.array(permutation).T
    always = np.all(votes == votes[:, :1], axis=1)
    plurality = np.stack([(votes == j).sum(1) for j in range(4)], 1).argmax(1)
    truth = chart[np.arange(n), [r["truth"] for r in records]]
    return {
        "n": n,
        "permutations": 24,
        "unanimous": int(always.sum()),
        "plurality_correct": int((plurality == truth).sum()),
    }


def run():
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    host = phrases()
    assert (OUT / "hosted-summary.json").exists()
    table = []
    order = []
    mat = []
    parse = []
    detail = []
    bayes = []
    lag = []
    primary = {}
    for c in CLUSTERS:
        rec = list(readrows(datapath(c, "test")))
        post = np.array([r["bayes"] for r in rec])
        ds = {
            style: Dataset(rec, style, host, local_fallback=(style == "mixed"))
            for style in ("mixed", "structured", "train", "held", "hosted")
        }
        ds["mixed_complete"] = Dataset(rec, "mixed", host, local_fallback=False)
        x = ds["mixed"]
        valid = x.strata == "other"
        shadow = public_panel(c)
        assert np.array_equal(shadow.truth, x.truth) and (shadow.x != x.x).nnz == 0
        for st, d in ds.items():
            parse.append(
                {
                    "cluster": c,
                    "split": "test",
                    "style": st,
                    "reports": d.surface_counts,
                    "parse_failures": d.failures,
                    "missing_hosted": d.missing_hosted,
                    "complete": int(d.available.sum()),
                }
            )
        for group in ("all", "seen", "other", "unseen"):
            z = np.ones(len(rec), bool) if group == "all" else x.strata == group
            bayes.append(dict(cluster=c, stratum=group, **metrics(post[z], x.truth[z], post[z])))
        oi = np.array(
            sorted(
                [
                    i
                    for s in ("seen", "other", "unseen")
                    for i in sorted(np.where(x.strata == s)[0], key=lambda j: key("order", c, rec[j]["case"]))[:64]
                ]
            )
        )
        assert len(oi) == 192
        for arm in lock["arms"]:
            for seed in P["seeds"]["classifiers"]:
                w, b = params(arm, seed, c)
                pred = probs(x.x, w, b)
                tag = {"family": arm["family"], "method": arm["method"], "seed": seed, "cluster": c}
                for style, d in ds.items():
                    pp = probs(d.x, w, b)
                    for group in ("all", "seen", "other", "unseen"):
                        mask = d.available & (True if group == "all" else d.strata == group)
                        table.append(
                            dict(**tag, style=style, stratum=group, **metrics(pp[mask], d.truth[mask], post[mask]))
                        )
                order.append(dict(**tag, **chart_orders([rec[i] for i in oi], pred[oi])))
                for src in CLUSTERS:
                    counts = score_at_owner(arm, seed, src, c, params)
                    mat.append(dict(**tag, source=src, **counts))
                if arm["family"] == lock["selected"]["family"] and arm["method"] in (
                    lock["selected"]["method"],
                    "local",
                    "pooled",
                ):
                    primary[arm["method"], seed, c] = float((pred[valid].argmax(1) == x.truth[valid]).mean())
                    detail.extend(
                        dict(
                            case=r["case"],
                            **tag,
                            stratum=r["stratum"],
                            direction=int(x.truth[j]),
                            probabilities=pred[j].tolist(),
                        )
                        for j, r in enumerate(rec)
                    )
                if arm == lock["selected"]:
                    for behind in (0, 1, 2, 4):
                        ii = max(0, arm["index"] - behind)
                        pp = probs(x.x, *params(arm, seed, c, ii))[valid]
                        lag.append(dict(**tag, lag=behind, version=ii, **metrics(pp, x.truth[valid], post[valid])))
    selected = lock["selected"]
    means = {
        n: float(np.mean([v for (k, _, _), v in primary.items() if k == n]))
        for n in (selected["method"], "local", "pooled")
    }
    local_diff = means[selected["method"]] - means["local"]
    pooled_gap = means["pooled"] - means[selected["method"]]
    result = {
        "selected": selected,
        "arms": means,
        "local_gain": local_diff,
        "pooled_minus_candidate": pooled_gap,
        "passes_local": local_diff >= 0.10 - 1e-12,
        "passes_pooled": pooled_gap <= 0.05 + 1e-12,
        "passed": (local_diff >= 0.10 - 1e-12 and pooled_gap <= 0.05 + 1e-12),
        "unit": "352 distinct other-cell layouts, 4 clusters x 88 layouts x 5 training seeds, paired equally by cluster and seed",
    }
    for name, value in (
        ("classifier-metrics", table),
        ("cross-deployment", mat),
        ("classifier-order", order),
        ("gate-predictions", detail),
        ("bayes", bayes),
        ("parser", parse),
        ("classifier-version-lag", lag),
    ):
        lines(OUT / (name + ".jsonl.gz"), value)
    write(OUT / "stage2-gate.json", result)
    print(result, flush=True)  # noqa: T201


if __name__ == "__main__":
    run()
