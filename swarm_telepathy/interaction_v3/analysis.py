"""Audit held-out calibration, display-order sensitivity and the three registered gates."""

import numpy as np

from swarm_telepathy.delivery_env import STATIONS

from .common import KINDS, RESULT, rows, save, save_rows
from .regimes import REGIMES


def radio_metrics(records):
    votes = []
    bins = [[] for _ in range(10)]
    correct = []
    briers = []
    cs = []
    for cid, target, probs in records:
        a = np.array(probs)
        assert a.shape == (24, 4) and np.allclose(a.sum(1), 1, atol=2e-6)
        decisions = a.argmax(1)
        histogram = np.bincount(decisions, minlength=4)
        majority = int(histogram.argmax())
        stored = int(decisions[0])
        confidence = float(a[0, stored])
        ok = int(stored == target)
        b = min(9, int(confidence * 10))
        bins[b].append((confidence, ok))
        correct.append(ok)
        cs.append(confidence)
        briers.append(float(((a[0] - np.eye(4)[target]) ** 2).sum()))
        votes.append(
            {
                "case": cid,
                "target": STATIONS[target],
                "stored": STATIONS[stored],
                "votes": histogram.tolist(),
                "unanimous": max(histogram) == 24,
                "different": stored != majority,
                "majority_ok": majority == target,
                "probability": confidence,
            }
        )
    bins_summary = [
        {
            "bin": i,
            "n": len(v),
            "mean_probability": sum(x for x, _ in v) / len(v),
            "accuracy": sum(y for _, y in v) / len(v),
        }
        for i, v in enumerate(bins)
        if v
    ]
    n = len(records)
    yes = np.array(cs)[np.array(correct, dtype=bool)]
    no = np.array(cs)[~np.array(correct, dtype=bool)]
    auc = (
        float(((yes[:, None] > no).sum() + 0.5 * (yes[:, None] == no).sum()) / (len(yes) * len(no)))
        if len(yes) * len(no)
        else None
    )
    return {
        "n": n,
        "correct": sum(correct),
        "ece": sum(v["n"] * abs(v["accuracy"] - v["mean_probability"]) for v in bins_summary) / n if n else None,
        "brier": sum(briers) / n if n else None,
        "auc": auc,
        "bins": bins_summary,
        "unanimous": int(sum(v["unanimous"] for v in votes)),
        "stored_differs": int(sum(v["different"] for v in votes)),
        "majority_correct": int(sum(v["majority_ok"] for v in votes)),
    }, votes


def confidence():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    table = []
    votes = []
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    colors = {"adapted": "#065a83", "original": "#bc5016", "timestamp": "#30713b"}
    for m in colors:
        records = list(rows("stage1-" + m + ".jsonl.gz"))
        for j, k in enumerate(KINDS):
            group = [r for r in records if r["kind"] == k]
            for i, phase in enumerate(("dispatch", "recheck")):
                rec = []
                for r in group:
                    if phase == "recheck" and "dock" not in r["checks"]:
                        continue
                    p = r["dispatch"] if phase == "dispatch" else r["checks"]["dock"]["response"]
                    rec.append((r["case"], STATIONS.index(r["target"]), p))
                result, detail = radio_metrics(rec)
                if phase == "dispatch":
                    assert result["n"] == (384 if k == "ordinary" else 192)
                if m == "timestamp" and result["n"]:
                    error = 1 - result["correct"] / result["n"]
                    assert abs(result["ece"] - error) < 1e-8 and abs(result["brier"] - 2 * error) < 1e-8
                    assert result["unanimous"] == result["n"] and result["stored_differs"] == 0
                votes.extend(
                    dict(
                        model=m,
                        kind=k,
                        phase=phase,
                        **{a: (v.item() if isinstance(v, np.generic) else v) for a, v in d.items()},
                    )
                    for d in detail
                )
                table.append(dict(model=m, kind=k, phase=phase, **result))
                b = result["bins"]
                ax = axes[i, j]
                ax.plot(
                    [x["mean_probability"] for x in b],
                    [x["accuracy"] for x in b],
                    "o-",
                    ms=4,
                    color=colors[m],
                    label=m,
                    alpha=0.84,
                )
                ax.set_title(k.capitalize() + " · " + phase)
                if i == 1:
                    ax.set_xlabel("Predicted confidence")
                if j == 0:
                    ax.set_ylabel("Fraction correct")
    for ax in axes.flat:
        ax.plot([0, 1], [0, 1], ":", color="0.5")
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(RESULT / "reliability.png", dpi=155)
    plt.close(fig)
    save("stage1-summary.json", table)
    save_rows("stage1-order-votes.jsonl.gz", votes)


def decision():
    cpu = list(rows("stage3-cpu-predictions.jsonl.gz"))
    for m in ("adapted", "original"):
        for t, r in zip(cpu, rows("stage3-" + m + ".jsonl.gz"), strict=True):
            assert t["case"] == r["case"]
            t["prediction"][m] = next(
                i for i, d in enumerate(("NORTH", "EAST", "SOUTH", "WEST")) if t["chart"][d] == r["answer"]
            )
    agg = []
    for g in (*REGIMES, "all"):
        for text_only in (False, True):
            subset = [t for t in cpu if (g == "all" or t["cluster"] == g) and (not text_only or t["visible_text"])]
            for arm in cpu[0]["prediction"]:
                n_ok = sum(t["prediction"][arm] == t["truth"] for t in subset)
                delivered = sum(t["prediction"][arm] == t["truth"] and t["feasible"] for t in subset)
                agg.append(
                    {
                        "cluster": g,
                        "text_only": text_only,
                        "arm": arm,
                        "n": len(subset),
                        "correct": n_ok,
                        "delivered": delivered,
                    }
                )

    def arm(name, text=False):
        return next(v for v in agg if v["cluster"] == "all" and v["arm"] == name and v["text_only"] == text)

    best = max((arm(a) for a in ("majority", "newest")), key=lambda x: x["delivered"])
    gates = []
    for i, compare, text, op, threshold in (
        (1, best, False, ">=", 0.05),
        (2, arm("adapted"), False, ">=", 0.05),
        (3, arm("fedavg", True), True, ">", 0.02),
    ):
        ref = arm("oracle", text)
        diff = (ref["delivered"] - compare["delivered"]) / ref["n"]
        gates.append(
            {
                "gate": i,
                "oracle": ref["delivered"],
                "comparator": compare["arm"],
                "delivered": compare["delivered"],
                "n": ref["n"],
                "difference": diff,
                "threshold": threshold,
                "comparison": op,
                "passed": diff >= threshold if op == ">=" else diff > threshold,
            }
        )
    save("decision.json", {"arms": agg, "gates": gates, "recommend": all(v["passed"] for v in gates)})


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:]:
        {"confidence": confidence, "decision": decision}[part]()
