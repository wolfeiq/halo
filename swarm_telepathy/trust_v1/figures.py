"""Plot held-out learning curves and test calibration from stored scoring evidence."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import CLUSTERS, OUT, readrows

LABELS = {
    "buff": "FedBuff",
    "buff_personal": "Personalized FedBuff",
    "prox": "FedProx",
    "adam": "FedAdam",
    "scaffold": "SCAFFOLD",
    "avg": "FedAvg",
    "local": "Local",
    "pooled": "Pooled",
    "Bayes": "Bayes",
}


def run():
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    runs = list(readrows(OUT / "test-trajectories.jsonl.gz"))
    selected = lock["selected"]
    palette = {"buff": "#085e90", "prox": "#008453", "adam": "#b95d10", "scaffold": "#7c3d91", "avg": "#555d60"}
    fig, axes = plt.subplots(4, 3, figsize=(14, 11), sharey=True)
    slow, slowaxes = plt.subplots(2, 2, figsize=(10, 6.6), sharey=True, sharex=True)
    for fi, fam in enumerate(("logistic", "boosted")):
        for pi, personal in enumerate((False, True)):
            axrow = axes[fi * 2 + pi]
            slave = slowaxes[fi, pi]
            for arm in lock["arms"]:
                meth, pers, *_ = arm["conf"]
                if arm["family"] != fam or pers != personal or meth not in palette:
                    continue
                group = [r for r in runs if r["family"] == fam and r["tag"] == arm["tag"]]
                curves = [r["curve"] for r in group]
                counts = np.array([[[q["test"][c][1] / 88 for c in CLUSTERS] for q in rows] for rows in curves])
                y = counts.mean(axis=(0, 2))
                y_d = counts[:, :, 3].mean(axis=0)
                color = palette[meth]
                for j, axis in enumerate(("time", "steps", "bytes")):
                    xs = np.array([x[axis] for x in curves[0]], dtype=float)
                    if axis == "bytes":
                        xs /= 1e6
                    xx = np.r_[xs, 320] if axis == "time" else xs
                    yy = np.r_[y, y[-1]] if axis == "time" else y
                    axrow[j].step(xx, yy, where="post", lw=1.5, color=color, label=LABELS[meth])
                t = [q["time"] for q in curves[0]]
                slave.step([*t, 320], [*y_d, y_d[-1]], where="post", color=color, lw=1.5, label=LABELS[meth])
            title = f"{fam.capitalize()} · " + ("local bias" if personal else "shared")
            axrow[0].set_ylabel(title + "\nMean accuracy")
            slave.set_title(title)
            slave.grid(alpha=0.18)
            for x in axrow:
                x.grid(alpha=0.18)
    for ax, t in zip(axes[-1], ("Simulated time", "Client steps", "Uploaded MB"), strict=True):
        ax.set_xlabel(t)
    for ax in slowaxes[-1]:
        ax.set_xlabel("Simulated time")
    for ax in slowaxes[:, 0]:
        ax.set_ylabel("Cluster D accuracy")
    for f, a, name, title in [
        (fig, axes, "federation-dynamics", "Held-out accuracy on cells seen only by other clients"),
        (slow, slowaxes, "slow-client", "Slow client D · test cells seen by other clients"),
    ]:
        f.suptitle(title, fontsize=15)
        handles, labels = a.flat[0].get_legend_handles_labels()
        f.legend(handles, labels, ncol=5, loc="lower center")
        f.tight_layout(rect=(0, 0.06, 1, 0.96))
        f.savefig(OUT / (name + ".png"), dpi=135)
        plt.close(f)
    table = list(readrows(OUT / "classifier-metrics.jsonl.gz"))
    oracle = list(readrows(OUT / "bayes.jsonl.gz"))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, st in zip(axs, ("seen", "other", "unseen"), strict=True):
        ax.plot([0, 1], [0, 1], ":", color=".55")
        for method, color in [
            (selected["method"], "#086593"),
            ("local", "#ad541b"),
            ("pooled", "#497448"),
            ("Bayes", "#663e78"),
        ]:
            rows = [
                r
                for r in (oracle if method == "Bayes" else table)
                if r["stratum"] == st
                and (
                    method == "Bayes"
                    or (r["style"] == "mixed" and r["family"] == selected["family"] and r["method"] == method)
                )
            ]
            bins = np.sum([r["bins"] for r in rows], axis=0)
            bins = bins[bins[:, 0] > 0]
            ax.plot(
                bins[:, 1] / bins[:, 0],
                bins[:, 2] / bins[:, 0],
                "o-",
                ms=3,
                color=color,
                label=LABELS.get(method, method),
            )
        ax.set_title({"seen": "Locally seen", "other": "Seen by other clients", "unseen": "Unseen by all"}[st])
        ax.grid(alpha=0.18)
        ax.set_xlabel("Predicted confidence")
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02))
    axs[0].set_ylabel("Fraction correct")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "reliability.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    run()
