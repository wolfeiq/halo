"""Generate the three role-visible reports and compute the registered Bayes benchmark."""

import itertools
import re
from collections import Counter

import numpy as np

from swarm_telepathy.delivery_env import COMPASS

from .common import CLUSTERS, LOCAL, OUT, P, key, lines, readrows, rng, shard, write

LEVELS = P["cells"]["levels"]
CELLS = list(itertools.product(*LEVELS))
WORLD = P["world"]
FIELDS = ("src", "bearing", "link", "age", "path", "acq", "arr", "delay")
TOKENS = {"src": ["S0", "S1", "S2"], "bearing": list(COMPASS), "link": LEVELS[0], "age": LEVELS[2], "path": LEVELS[3]}
CLOCKS = {
    "acq": r"(?:acq(?:uisition|uired)?|sampled|measured|captured|observed|taken|recorded|sample time)",
    "arr": r"(?:arr(?:ival|ived)?|received|reached|receipt|delivered|reception)",
    "delay": r"(?:delay(?:ed)?|latency|lag|transit(?: time)?)",
}


def extract(text):
    if isinstance(text, dict):
        return text
    parts = {}
    for k, options in TOKENS.items():
        found = [w for w in options if re.search(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", text, re.I)]
        if len(found) != 1:
            return None
        parts[k] = found[0]
    for k, pattern in CLOCKS.items():
        vals = set(
            re.findall(pattern + r"\s*(?:(?:at|on|was|of|is|after|tick|time|by)\s+|[:=]\s*){0,3}(-?\d+)\b", text, re.I)
        )
        if len(vals) != 1:
            return None
        parts[k] = int(vals.pop())
    if parts["arr"] - parts["acq"] != parts["delay"]:
        return None
    return parts


def verified(raw, text):
    if (
        not isinstance(text, str)
        or len(text) > 520
        or re.search(r"\b(?:not|never|instead|incorrect|uncertain|either)\b", text, re.I)
    ):
        return False
    # More permissive time expressions than the deployed parser, with field-aware checks.
    for k, opts in TOKENS.items():
        if {s for s in opts if re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", text, re.I)} != {raw[k]}:
            return False
    stripped = re.sub(r"\bS[012]\b", "SRC", text, flags=re.I)
    if Counter(map(int, re.findall(r"(?<!\w)-?\d+\b", stripped))) != Counter(raw[k] for k in CLOCKS):
        return False
    for k, pat in CLOCKS.items():
        target = str(raw[k])
        num = r"(?<![\w\d-])" + re.escape(target) + r"(?!\d)"
        if not (
            re.search(pat + r"[^\d;,.\-]{0,30}" + num, text, re.I)
            or re.search(num + r"\s*(?:ticks?\s*)?(?:of\s+|for\s+)?" + pat, text, re.I)
        ):
            return False
    return True


def textform(raw, which, seed):
    rr = rng("trust-v1/style", seed, which)
    forms = P["language"]["train_forms" if which == "train" else "held_forms"]
    pieces = [
        f"link {raw['link']}",
        f"calibration {raw['age']}",
        f"path {raw['path']}",
        f"acquired {raw['acq']}",
        f"arrived {raw['arr']}",
        f"delay {raw['delay']}",
    ]
    rr.shuffle(pieces)
    return rr.choice(forms).format(s=raw["src"], d=raw["bearing"], f=", ".join(pieces))


def evidence(c):
    inds = [v.index(x) for v, x in zip(LEVELS, CELLS[c["cell"]], strict=True)]
    link_idx, b, a, p = inds
    rr = rng("trust-v1/report", c["case_id"])
    lo, hi = ((0, 20), (21, 80), (81, 120))[b]
    rows = []
    lik = np.ones(4)
    cfg = c["settings"]
    truth = cfg["target_direction"]
    for s in range(3):
        q = float(
            np.clip(
                WORLD["base"][s]
                + sum(WORLD[k][v][s] for k, v in zip(("link", "delay", "age", "path"), inds, strict=True)),
                0.30,
                0.94,
            )
        )
        drift = WORLD["drift"][a][s]
        lat = rr.randint(lo, hi)
        arr = (42, 46, 49 + lat)[s]
        ideal = (truth + drift) % 4
        obs = ideal if rr.random() < q else rr.choice([v for v in range(4) if v != ideal])
        lik *= np.where((np.arange(4) + drift) % 4 == obs, q, (1 - q) / 3)
        rows.append(
            {
                "src": f"S{s}",
                "bearing": COMPASS[obs],
                "link": LEVELS[0][link_idx],
                "age": LEVELS[2][a],
                "path": LEVELS[3][p],
                "acq": arr - lat,
                "arr": arr,
                "delay": lat,
            }
        )
    return {
        "case": c["case_id"],
        "cluster": c["cluster"],
        "stratum": c["stratum"],
        "slot": c["slot"],
        "cell": c["cell"],
        "truth": truth,
        "chart": [cfg["bays"][d]["bay"] for d in COMPASS],
        "heading": cfg["explorer_heading"],
        "deadline": cfg["deadline_step"],
        "closed": cfg["changed"],
        "packets": rows,
        "bayes": (lik / lik.sum()).tolist(),
    }


def datapath(who, split):
    return LOCAL / "clients" / who / (split + "-reports.jsonl.gz")


def generate():
    brief = []
    for who, split in [(c, s) for c in CLUSTERS for s in ("train", "val", "test", "delivery")] + [
        (e, "native") for e in ("gazebo", "isaac")
    ]:
        cases = [evidence(c) for c in readrows(shard(who, split))]
        ranked = sorted(
            (key("trust-v1/style", who, split, r["case"], s), i, s) for i, r in enumerate(cases) for s in range(3)
        )
        n = len(ranked)
        kinds = (
            ["train"] * round(0.30 * n)
            if split in ("train", "val")
            else list(
                itertools.chain.from_iterable([style] * round(0.10 * n) for style in ("train", "held", "hosted"))
            )
        )
        for j, (_, i, s) in enumerate(ranked):
            r = cases[i]
            r.setdefault("style", ["structured"] * 3)[s] = kinds[j] if j < len(kinds) else "structured"
        lines(datapath(who, split), cases)
        brief.append(
            {
                "cluster": who,
                "split": split,
                "n": len(cases),
                "styles": dict(Counter(k for r in cases for k in r["style"])),
            }
        )
    write(OUT / "language-allocation.json", brief)


if __name__ == "__main__":
    generate()
