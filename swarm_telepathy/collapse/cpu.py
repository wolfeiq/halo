"""Oracle trajectories, no-language control and supervised parser baseline."""

import argparse
import concurrent.futures
import gzip

import numpy as np

from .a2 import panels
from .a2.planner import target as service_target
from .a3 import LOCAL, OUT
from .a3.seal import load, records, require_seal
from .common import P, save_rows, write, write_once
from .controls import decide, features, ignore, oracle, parse
from .seal import episode, sha
from .tasks import archive, example, row, tests

MODEL = OUT / "B2.txt.gz"


def cache(split, name):
    return LOCAL / "decisions" / split / (name + ".jsonl.gz")


def rank_path(name):
    return LOCAL / "features" / (name + ".npz")


def collect(item):
    seal, split, name = item
    header, tasks = records(split, name, seal)
    states = []
    entries = []
    x = []
    y = []
    groups = []
    routine = []
    for item in tasks:
        t = item["task"]
        e = episode(header, t)
        trace = []
        for a in item["plan"]["actions"]:
            _, target = service_target(e, len(e.served))
            if split in ("train", "validation"):
                v = e.view()
                states.append(example(v, a, target))
                if split == "train":
                    values = features(v, parse(v))
                    groups.append(len(values))
                    x.extend(values)
                    y.extend(int(c["id"] == target["candidate"]) for c in v["candidates"])
            trace.append(a)
            e.step(a)
        assert e.reason == "success" and e.clock == item["plan"]["tick"] and e.steps == item["plan"]["decisions"]
        entries.append(row(e, trace))
        if split.startswith("test-"):
            control = episode(header, t)
            moves = []
            while not control.reason:
                action, _ = oracle(control)
                moves.append(action)
                control.step(action)
            routine.append(row(control, moves))
    if split == "train":
        path = rank_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, x=np.asarray(x, dtype="f"), y=np.asarray(y, dtype="i"), g=np.asarray(groups, dtype="i")
        )
    if states:
        save_rows(cache(split, name), states)
    archive("B0", split, name, entries)
    if routine:
        archive("B0-routine", split, name, routine)
    return split, name, len(states)


def train(seal_sha):
    import lightgbm as lgb  # noqa: PLC0415

    require_seal(seal_sha)
    data = [np.load(rank_path(n)) for s, n in panels() if s == "train"]
    x, y, g = [np.concatenate([d[k] for d in data]) for k in ("x", "y", "g")]
    assert len(g) == sum(y.tolist()) and sum(g.tolist()) == len(x)
    model = lgb.train(
        {
            "objective": "lambdarank",
            "seed": P["seeds"]["ranker"],
            "learning_rate": 0.07,
            "num_leaves": 15,
            "num_threads": 10,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        },
        lgb.Dataset(x, label=y, group=g),
        num_boost_round=120,
    )
    write_once(MODEL, gzip.compress(model.model_to_string().encode(), mtime=0))
    write(
        OUT / "B2.json",
        {"version": lgb.__version__, "states": len(g), "candidates": len(y), "model": sha(MODEL), "seal": seal_sha},
    )


def assess(item):
    import lightgbm as lgb  # noqa: PLC0415

    seal, split, name = item
    model = lgb.Booster(model_str=gzip.decompress(MODEL.read_bytes()).decode())
    header, tasks = load(split, name, seal)
    for arm in ("B1", "B2"):
        episodes = [episode(header, t) for t in tasks]
        traces = [[] for _ in tasks]
        for _ in range(max(t["decision_limit"] for t in tasks)):
            active = [i for i, e in enumerate(episodes) if not e.reason]
            if not active:
                break
            views = [episodes[i].view() for i in active]
            if arm == "B1":
                moves = list(map(ignore, views))
            else:
                parsed = list(map(parse, views))
                parts = list(map(features, views, parsed))
                lengths = list(map(len, parts))
                scores = model.predict(np.concatenate(parts).astype("f"), num_threads=1)
                moves = list(map(decide, views, parsed, np.split(scores, np.cumsum(lengths)[:-1])))
            for i, a in zip(active, moves, strict=True):
                episodes[i].step(a)
                traces[i].append(a)
        assert all(e.reason for e in episodes)
        archive(arm, split, name, list(map(row, episodes, traces)))
    return split, name, "B1/B2"


def run():
    arg = argparse.ArgumentParser()
    arg.add_argument("seal")
    arg.add_argument("--workers", type=int, default=10)
    spec = arg.parse_args()
    seal = require_seal(spec.seal)
    with concurrent.futures.ProcessPoolExecutor(max_workers=spec.workers) as pool:
        first = list(panels())[:32]
        for result in pool.map(collect, [(seal, s, n) for s, n in first]):
            print(*result, flush=True)  # noqa: T201
        write(
            LOCAL / "decisions" / "digest.json",
            {"seal": spec.seal, "files": {f"{s}/{n}": sha(cache(s, n)) for s, n in first}},
        )
        jobs = [pool.submit(collect, (seal, s, n)) for s, n in tests()]
        train(spec.seal)
        jobs.extend([pool.submit(assess, (seal, s, n)) for s, n in tests()])
        for future in concurrent.futures.as_completed(jobs):
            print(*future.result(), flush=True)  # noqa: T201


if __name__ == "__main__":
    run()
