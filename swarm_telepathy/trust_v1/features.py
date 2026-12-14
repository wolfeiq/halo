"""Local parsing and a fixed coordinate system for linear and boosted classifiers."""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from swarm_telepathy.delivery_env import COMPASS

from .common import OUT, key, readrows
from .world import CELLS, LEVELS, extract, textform

STRIDE = 1 + sum(map(len, LEVELS)) + len(CELLS)
TREES = 3 * STRIDE
DIM = TREES * 5 + 1


@lru_cache(maxsize=60000)
def parse_text(text):
    return extract(text)


def phrases():
    path = OUT / "heldout-paraphrases.jsonl.gz"
    return {r["fact_hash"]: r["text"] for r in readrows(path)} if path.exists() else {}


def render(r, j, style, cache, local_fallback=False):
    p = r["packets"][j]
    kind = r["style"][j] if style == "mixed" else style
    if kind == "structured":
        return p, kind, True
    if kind == "hosted":
        surface = cache.get(key("heldout-fact", p))
        if surface is not None:
            return surface, kind, True
        if not local_fallback:
            return None, kind, False
        kind = "held"
    return textform(p, kind, (r["case"], j)), kind, True


class Dataset:
    def __init__(self, records, style="mixed", cache=None, local_fallback=False):
        self.rows = records
        self.truth = np.array([r["truth"] for r in records])
        self.labels = np.eye(4, dtype=np.float32)[self.truth]
        self.strata = np.array([r["stratum"] for r in records])
        self.available = []
        self.failures = {}
        self.surface_counts = {}
        self.missing_hosted = 0
        data = []
        ptr = [0]
        for r in records:
            factors = CELLS[r["cell"]]
            target_available = True
            for j in range(3):
                surface, kind, ok = render(r, j, style, cache or {}, local_fallback)
                if kind == "hosted" and not ok:
                    self.missing_hosted += 1
                target_available &= ok
                p = surface if isinstance(surface, dict) else parse_text(surface) if surface is not None else None
                if ok:
                    self.surface_counts[kind] = self.surface_counts.get(kind, 0) + 1
                    self.failures[kind] = self.failures.get(kind, 0) + int(p is None)
                bearing = 4 if p is None else COMPASS.index(p["bearing"])
                base = j * STRIDE
                indices = [base]
                off = 1
                for levels, value in zip(LEVELS, factors, strict=True):
                    indices.append(base + off + levels.index(value))
                    off += len(levels)
                indices.append(base + off + r["cell"])
                data.extend(i * 5 + bearing for i in indices)
            data.append(DIM - 1)
            ptr.append(len(data))
            self.available.append(target_available)
        self.available = np.array(self.available, dtype=bool)
        self.x = csr_matrix(
            (np.ones(len(data), dtype=np.float32), np.array(data), np.array(ptr)), shape=(len(records), DIM)
        )


def probs(x, w, bias):
    z = x @ w + bias
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def step(family, x, labels, w, bias, personal, correction, anchor, mu):
    rate = 0.35
    residual = labels - probs(x, w, bias)
    grad = np.asarray(x.T @ residual)
    if family == "logistic":
        direction = grad / len(labels)
        direction[:-1] -= 0.0001 * w[:-1]
    else:
        sums = grad[:-1].reshape(TREES, 5, 4)
        counts = np.asarray(x[:, :-1].sum(axis=0)).reshape(TREES, 5, 1)
        means = sums / np.maximum(counts, 1)
        winner = np.argmax((sums * means).sum(axis=(1, 2)))
        direction = np.zeros_like(w)
        direction[5 * winner : 5 * winner + 5] = means[winner]
    if correction is not None:
        direction += correction
    if mu:
        direction -= mu * (w - anchor)
    w += rate * direction
    if personal:
        bias += rate * residual.mean(axis=0)
