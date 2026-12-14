"""Train the registered classifier arms on each client's own shard."""

import argparse
import concurrent.futures
import gzip
import itertools
import json
from hashlib import sha256

import numpy as np

from .clock import schedule
from .common import CLUSTERS, LOCAL, P, key, lines, readrows, write
from .features import DIM, Dataset, probs, step
from .world import datapath


def configurations():
    yield ("local", False, 0, 0.0)
    yield ("pooled", False, 0, 0.0)
    for personal in (False, True):
        for k, eta in itertools.product((2, 3), (0.5, 1.0)):
            yield ("buff", personal, k, eta)
        for mu in (0.01, 0.1, 1.0):
            yield ("prox", personal, 0, mu)
        for eta in (0.01, 0.1):
            yield ("adam", personal, 0, eta)
        yield ("scaffold", personal, 0, 0.0)
        yield ("avg", personal, 0, 0.0)


def name(conf):
    method, personal, k, value = conf
    return f"{method}{'_personal' if personal else ''}-k{k}-v{value:g}"


def paths(family, seed, tag):
    folder = LOCAL / "fits" / family / str(seed) / tag
    return folder, {c: LOCAL / "clients" / c / "weights" / family / str(seed) / (tag + ".npz") for c in CLUSTERS}


class Client:
    def __init__(self, c, seed):
        self.cluster = c
        self.training = Dataset(list(readrows(datapath(c, "train"))))
        self.validation = Dataset(list(readrows(datapath(c, "val"))))
        random = np.random.default_rng(int(key("trust-v1/batch", c, seed)[:16], 16))
        ix = np.concatenate([random.permutation(512) for _ in range(10)]).reshape(32, 5, 32)
        self.batches = [[(self.training.x[i], self.training.labels[i]) for i in job] for job in ix]

    def reset(self):
        self.control = np.zeros((DIM, 4), np.float32)
        self.bias = np.zeros(4, np.float32)
        self.saved = []

    def compute(self, family, job, w, personal, correction, mu):
        local = w.copy()
        for x, y in self.batches[job]:
            step(family, x, y, local, self.bias, personal, correction, w, mu)
        return local

    def upload(self, family, job, w, personal, control, mu):
        corr = None if control is None else self.control - control
        local = self.compute(family, job, w, personal, corr, mu)
        delta = local - w
        parts = [delta]
        if control is not None:
            dc = -control - delta / (5 * 0.35)
            self.control += dc
            parts.append(dc)
        return np.asarray(parts, dtype="<f4").tobytes()

    def remember(self, w, local):
        self.saved.append(w.copy() if local else self.bias.copy())

    def validation_score(self, w, bias):
        pred = probs(self.validation.x, w, bias).argmax(1) == self.validation.truth
        return [int(pred[self.validation.strata == s].sum()) for s in ("seen", "other")]


def save_weights(path, weights):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, weights=np.asarray(weights))
    path.with_suffix(".tmp").replace(path)


def train(family, seed, conf, clients):
    method, personal, k, value = conf
    tag = name(conf)
    folder, private = paths(family, seed, tag)
    if (folder / "receipt.json").exists():
        return
    initial = (
        np.zeros((DIM, 4), np.float32)
        if family == "boosted"
        else np.random.default_rng(seed).normal(0, 0.001, (DIM, 4)).astype(np.float32)
    )
    for client in clients.values():
        client.reset()
    quota = P["clock"]["classifier_local_jobs_each"]
    events = schedule(k, quota, P["clock"]["classifier_wall_budget"])
    local = {c: initial.copy() for c in CLUSTERS} if method == "local" else {}
    versions = [initial]
    server = initial.copy()
    control = np.zeros_like(server)
    velocity = np.zeros_like(server)
    variance = np.zeros_like(server)
    # Pooled is the one explicit raw-data transfer. Replay the exact same per-client shuffled examples centrally.
    pooled_jobs = {}
    rawbytes = 0
    if method == "pooled":
        for c in CLUSTERS:
            raw = (datapath(c, "train")).read_bytes()
            rawbytes += len(raw)
            received = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
            # Fit fields exclude posterior, truth is the realized label. The centralized data is confined to this arm.
            central = Dataset(received)
            rr = np.random.default_rng(int(key("trust-v1/batch", c, seed)[:16], 16))
            ii = np.concatenate([rr.permutation(512) for _ in range(10)]).reshape(32, 5, 32)
            pooled_jobs[c] = [[(central.x[i], central.labels[i]) for i in job] for job in ii]
    joblog = []
    curve = []
    buf = []
    bytes_total = 0
    steps = 0
    zero = np.zeros(4, np.float32)
    snapshots = []

    def checkpoint(ver, t):
        vals = {
            c: clients[c].validation_score(
                local[c] if method == "local" else server, clients[c].bias if personal else zero
            )
            for c in CLUSTERS
        }
        curve.append({"version": ver, "time": t, "steps": steps, "bytes": bytes_total, "validation": vals})
        snapshots.append(server.copy() if method != "local" else initial)
        if personal or method == "local":
            for c in CLUSTERS:
                clients[c].remember(local.get(c), method == "local")

    checkpoint(0, 0.0)
    for e in events:
        if e[0] == "upload":
            _, c, job, start, end, pull, at = e
            tau = at - pull
            steps += 5
            if method == "local":
                local[c] = clients[c].compute(family, job, local[c], False, None, 0)
            elif method == "pooled":
                for x, y in pooled_jobs[c][job]:
                    step(family, x, y, server, zero, False, None, server, 0)
            else:
                payload = clients[c].upload(
                    family,
                    job,
                    versions[pull],
                    personal,
                    control if method == "scaffold" else None,
                    value if method == "prox" else 0,
                )
                data = np.frombuffer(payload, "<f4").reshape(-1, DIM, 4)
                buf.append((1 / (1 + tau) ** 0.5 if k else 1.0, data))
                bytes_total += len(payload)
                joblog.append(
                    {
                        "cluster": c,
                        "job": job,
                        "pull": pull,
                        "upload_version": at,
                        "tau": tau,
                        "start": start,
                        "upload": end,
                        "bytes": len(payload),
                        "sha256": sha256(payload).hexdigest(),
                    }
                )
        else:
            _, ver, t = e
            if method not in ("local", "pooled"):
                total = sum(a for a, _ in buf)
                update = sum((a / total) * d[0] for a, d in buf)
                if method == "adam":
                    velocity = 0.9 * velocity + 0.1 * update
                    variance = 0.99 * variance + 0.01 * update**2
                    server = server + value * (velocity / (1 - 0.9**ver)) / (
                        np.sqrt(variance / (1 - 0.99**ver)) + 1e-8
                    )
                else:
                    server = server + (value if k else 1.0) * update
                if method == "scaffold":
                    control += sum(d[1] for _, d in buf) / len(CLUSTERS)
                buf = []
            versions.append(server.copy())
            if method not in ("pooled", "local") or ver % (quota // 4) == 0:
                checkpoint(ver, t)
    assert steps == 640 and len(curve) > 1
    save_weights(folder / "shared.npz", snapshots)
    if personal or method == "local":
        for c in CLUSTERS:
            save_weights(private[c], clients[c].saved)
    lines(folder / "uploads.jsonl.gz", joblog)
    write(
        folder / "receipt.json",
        {
            "tag": tag,
            "conf": conf,
            "family": family,
            "seed": seed,
            "curve": curve,
            "raw_pooled_bytes": rawbytes,
            "total_upload": bytes_total,
            "steps": steps,
            "shared_sha256": sha256((folder / "shared.npz").read_bytes()).hexdigest(),
        },
    )


def suite(args):
    family, seed = args
    clients = {c: Client(c, seed) for c in CLUSTERS}
    for conf in configurations():
        train(family, seed, conf, clients)
    return family, seed


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--workers", type=int, default=4)
    opts = arg.parse_args()
    with concurrent.futures.ProcessPoolExecutor(max_workers=opts.workers) as pool:
        for v in pool.map(suite, itertools.product(("logistic", "boosted"), P["seeds"]["classifiers"])):
            print("Completed suite", v, flush=True)  # noqa: T201
