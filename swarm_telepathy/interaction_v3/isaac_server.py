"""Serve native Isaac turns with the prior mixed CPU/GPU placement and CUDA timing."""

import importlib.util
import json
from http.server import HTTPServer

import torch

from swarm_telepathy.unaided_registration import write_once

from .common import CACHE, REPO


def run():
    old = REPO / ".cache/recovery-controls-v2/policy"
    folder = CACHE / "isaac-policy"
    folder.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location("frozen_native_service", old / "serve.py")
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    service.ROOT = folder
    rt = service.Runtime(16)
    events = []

    def before(module, inputs):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append([e, None])

    def after(module, inputs, output):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events[-1][1] = e

    base = rt.model.get_base_model()
    parts = [base.model.embed_tokens, *base.model.layers[:16], base.model.norm, base.lm_head]
    for part in parts:
        part.register_forward_pre_hook(before)
        part.register_forward_hook(after)
    original = rt.choose

    def choose(request, smoke=False):
        events.clear()
        record = original(request, smoke=smoke)
        torch.cuda.synchronize()
        with (folder / "gpu.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "role": record["role"],
                        "cached": record["cache_hit"],
                        "seconds": sum(s.elapsed_time(e) for s, e in events) / 1000,
                    }
                )
                + "\n"
            )
        return record

    rt.choose = choose
    for row in json.loads((old / "regression-turns.json").read_bytes()):
        assert rt.choose(row, smoke=True)["action"] == row["expected"]
    write_once(folder / "runtime.json", (json.dumps(rt.meta, indent=2) + "\n").encode())
    with HTTPServer(("127.0.0.1", 18637), service.Handler) as server:
        server.runtime = rt
        server.timeout = 0.5
        print("Frozen native model verified; Isaac policy server ready", flush=True)  # noqa: T201
        while not (CACHE / "isaac-complete.json").exists():
            server.handle_request()


if __name__ == "__main__":
    run()
