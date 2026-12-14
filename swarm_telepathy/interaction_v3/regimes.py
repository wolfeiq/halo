"""Generate reliability data, fit registered CPU baselines, and score frozen explorers."""

import json
import math
import random
import re
import string
from collections import Counter

import numpy as np

from swarm_telepathy.delivery_env import COMPASS, STATIONS
from swarm_telepathy.recovery_pair.control_grid import SYSTEM
from swarm_telepathy.recovery_pair.signals import radio_text
from swarm_telepathy.recovery_pair.survey import Map

from .common import PROTOCOL, key, rows, save, save_rows

REGIMES = "ABCD"
TEMPLATES = PROTOCOL["stage3"]["templates"]
SCHEMA = {
    "dir": "NORTH|EAST|SOUTH|WEST",
    "src": "S[012]",
    "acq": "[0-9]+",
    "arr": "[0-9]+",
    "age": "[0-9]+",
    "link": "up|restored",
}
PATTERNS = [
    re.compile(
        "".join(
            re.escape(lit) + (f"(?P<{field}>{SCHEMA[field]})" if field else "")
            for lit, field, _, _ in string.Formatter().parse(t)
        )
    )
    for t in TEMPLATES
]


def parse(packet):
    if isinstance(packet, dict):
        return packet
    for p in PATTERNS:
        m = p.fullmatch(packet)
        if m:
            return {k: int(v) if k in ("acq", "arr", "age") else v for k, v in m.groupdict().items()}
    return None


def sector(angle):
    return math.floor((angle + 45) / 90) % 4


def make(split):
    cases = list(rows(split + "-roster.jsonl.gz"))
    made = []
    for group in REGIMES:
        cohort = [c for c in cases if c["kind"] == group]
        ranked = sorted(
            (key("interaction-v3/text", split, c["case_id"], i), c["case_id"], i) for c in cohort for i in range(3)
        )
        text = {(cid, i) for _, cid, i in ranked[: round(0.30 * len(ranked))]}
        for c in cohort:
            rng = random.Random(key("interaction-v3/fault", split, c["case_id"]))
            cfg = c["settings"]
            truth = cfg["target_direction"]
            age0 = rng.randrange(25)
            outage = group == "D" and rng.random() < 0.5
            packets = []
            for i, (acq, arr) in enumerate(zip((9, 27, 45), (44, 46, 57 if outage else 47), strict=True)):
                value = truth
                age = age0 + acq - 9
                if group == "A" and i == 2 and rng.random() < 0.30:
                    value = (truth + rng.choice((-1, 1))) % 4
                elif group == "B":
                    value = sector(truth * 90 + min(110, 2 * age) + rng.uniform(-10, 10))
                elif (group == "C" and i < 2 and rng.random() < 0.50) or (
                    group == "D" and i == 0 and rng.random() < 0.75
                ):
                    value = (truth + rng.randint(1, 3)) % 4
                packet = {
                    "dir": COMPASS[value],
                    "src": f"S{i}",
                    "acq": acq,
                    "arr": arr,
                    "link": "restored" if arr == 57 else "up",
                    "age": age,
                }
                raw = rng.choice(TEMPLATES).format(**packet) if (c["case_id"], i) in text else packet
                packets.append({"raw": raw, "visible": arr <= 48})
            g = Map(c)
            made.append(
                {
                    "case": c["case_id"],
                    "cluster": group,
                    "truth": truth,
                    "target": g.target,
                    "packets": packets,
                    "feasible": g.d["start", g.target] <= g.budget and 162 + 30 * g.d["start", g.target] <= g.deadline,
                    "chart": {d: b["bay"] for d, b in cfg["bays"].items()},
                    "heading": cfg["explorer_heading"],
                }
            )
    save_rows(split + "-reports.jsonl.gz", made)
    return made


def visible(row):
    return [p["raw"] for p in row["packets"] if p["visible"]]


def probability(group, i, x, y, age):
    delta = (x - y) % 4
    if group == "A" and i == 2:
        return (0.70, 0.15, 0, 0.15)[delta]
    if group == "C" and i < 2:
        return (0.50, 1 / 6, 1 / 6, 1 / 6)[delta]
    if group == "D" and i == 0:
        return 0.25
    if group == "B":
        bias = min(110, 2 * age)
        lo, hi = bias - 10, bias + 10
        return sum(max(0, min(hi, 90 * k + 45) - max(lo, 90 * k - 45)) for k in range(-1, 4) if k % 4 == delta) / 20
    return float(delta == 0)


def baseline(row):
    readings = [p for p in map(parse, visible(row)) if p]
    dirs = [COMPASS.index(p["dir"]) for p in readings]
    counts = Counter(dirs)
    newest = dirs[-1]
    majority = max(reversed(dirs), key=counts.get)
    likes = [
        math.prod(
            probability(row["cluster"], int(p["src"][1]), COMPASS.index(p["dir"]), y, p["age"]) for p in readings
        )
        for y in range(4)
    ]
    assert max(likes) > 0
    return {"newest": newest, "majority": majority, "oracle": likes.index(max(likes))}


def features(row):
    vec = np.zeros((3, 4, 8))
    flags = np.zeros((3, 2))
    for raw in visible(row):
        p = parse(raw)
        if p is None:
            continue
        i = int(p["src"][1])
        d = COMPASS.index(p["dir"])
        b = int(p["age"] >= 22.5) + int(p["age"] >= 67.5)
        vec[i, d, 0] = 1
        vec[i, d, 1 + b] = 1
        vec[i, d, 4:] = [p["age"] / 70, p["acq"] / 48, p["arr"] / 48, float(p["link"] == "restored")]
        flags[i] = [1, p["arr"] / 48]
    return np.r_[vec.ravel(), flags.ravel(), 1.0]


def metrics(matrix):
    a = np.asarray(matrix)
    return {"matrix": matrix, "diagonal": float(a.trace() / 4), "off_diagonal": float((a.sum() - a.trace()) / 12)}


def baseline_run():
    train, test = (make("stage3_" + p) for p in ("train", "test"))
    X = np.stack([features(r) for r in train])
    Y = np.eye(4)[[r["truth"] for r in train]]
    Xtest = np.stack([features(r) for r in test])
    first = np.random.default_rng(PROTOCOL["seeds"]["classifier"]).normal(0, 0.001, (X.shape[1], 4))
    groups = [np.array([r["cluster"] == g for r in train]) for g in REGIMES]

    def fit(w, xx, yy, n):
        w = w.copy()
        for _ in range(n):
            z = xx @ w
            e = np.exp(z - z.max(axis=1, keepdims=True))
            grad = xx.T @ (e / e.sum(axis=1, keepdims=True) - yy) / len(xx)
            grad[:-1] += 0.001 * w[:-1]
            w -= 0.25 * grad
        return w

    weights = {"local_" + g: fit(first, X[ix], Y[ix], 100) for g, ix in zip(REGIMES, groups, strict=True)}
    weights["pooled"] = fit(first, X, Y, 100)
    fed = first
    rounds = []
    for round_id in range(10):
        local = [fit(fed, X[ix], Y[ix], 10) for ix in groups]
        fed = np.average(local, axis=0, weights=[ix.sum() for ix in groups])
        rounds.append(key(round_id + 1, fed.tolist()))
    weights["fedavg"] = fed
    save(
        "stage3-classifier-weights.json",
        {
            "weights": {g: w.tolist() for g, w in weights.items()},
            "rounds": rounds,
            "train_rows": len(X),
            "seed": PROTOCOL["seeds"]["classifier"],
        },
    )
    vals = {name: (Xtest @ w).argmax(axis=1) for name, w in weights.items()}
    for j, row in enumerate(test):
        row["prediction"] = {**baseline(row), **{name: int(v[j]) for name, v in vals.items()}}
        row["visible_text"] = any(isinstance(t, str) for t in visible(row))
        row["parse_failures"] = sum(parse(t) is None for t in visible(row))
    save_rows("stage3-cpu-predictions.jsonl.gz", test)
    matrices = {}
    for variant in ("local", "pooled", "fedavg"):
        matrix = [
            [
                sum(
                    t["prediction"]["local_" + g if variant == "local" else variant] == t["truth"] and t["feasible"]
                    for t in test
                    if t["cluster"] == c
                )
                / 192
                for c in REGIMES
            ]
            for g in REGIMES
        ]
        matrices[variant] = metrics(matrix)
    save(
        "stage3-matrices.json",
        {
            "regimes": list(REGIMES),
            "matrices": matrices,
            "parse_failures": sum(t["parse_failures"] for t in test),
            "n_test": len(test),
        },
    )


def prompt(row):
    report = " | ".join(x if isinstance(x, str) else json.dumps(x, separators=(",", ":")) for x in visible(row))
    cfg = {"explorer_heading": row["heading"], "bays": {d: {"bay": bay} for d, bay in row["chart"].items()}}
    template = radio_text(cfg, [(9, "TRANSCRIPT")])
    return SYSTEM, template.replace("acquired tick 9, mast compass TRANSCRIPT", report)


def inference(rt):
    test = list(rows("stage3_test-reports.jsonl.gz"))
    msgs = [prompt(r) for r in test]
    for model in ("adapted", "original"):
        p = rt.score(model, "explorer", msgs)
        save_rows(
            "stage3-" + model + ".jsonl.gz",
            [
                {
                    "case": r["case"],
                    "probs": prob,
                    "answer": STATIONS[prob.index(max(prob))],
                    "prompt_hash": key(model, "explorer", msg),
                }
                for r, msg, prob in zip(test, msgs, p, strict=True)
            ],
        )


if __name__ == "__main__":
    import sys

    if "--model" in sys.argv:
        from .inference import Runtime

        inference(Runtime())
    else:
        baseline_run()
