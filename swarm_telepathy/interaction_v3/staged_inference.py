"""Verify identical CUDA scores before staging frozen layers on an 8 GB device."""

import json
import sqlite3
import time

import torch

from .common import RESULT, key, save
from .inference import Runtime
from .panel import panel


def stage(layer):
    # Keep one immutable host copy. Only the storage location between calls changes.
    params = [(p, p.detach().to("cpu").pin_memory()) for p in layer.parameters()]

    def restore(*_):
        for param, host in params:
            param.data = host

    def dispatch(*_):
        for param, host in params:
            param.data = host.to("cuda", non_blocking=True)

    restore()
    return layer.register_forward_pre_hook(dispatch), layer.register_forward_hook(restore, always_call=True)


def probe(rt, groups):
    db, cache = rt.db, rt.cache
    with sqlite3.connect(":memory:") as temp:
        for (ddl,) in db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name IN ('calls','timing')"):
            temp.execute(ddl)
        rt.db, rt.cache = temp, {}
        try:
            results = [rt.score(model, role, texts) for model, role, texts in groups]
            seconds = temp.execute("SELECT sum(seconds) FROM timing").fetchone()[0]
        finally:
            rt.db, rt.cache = db, cache
    return results, seconds


def choose_placement(rt):
    prior = RESULT / "cuda-placement-check.json"
    if prior.exists():
        decision = json.loads(prior.read_bytes())
        if decision["selected_staging"]:
            for layer in rt.decoder.layers[: decision["staged_layers"]]:
                stage(layer)
            torch.cuda.empty_cache()
        return
    groups = []
    for model, role in (("adapted", "explorer"), ("original", "explorer"), ("adapted", "scout")):
        for order in ("ASC", "DESC"):
            query = (
                "SELECT system,prompt FROM calls WHERE model=? AND role=? ORDER BY length(prompt) "
                + order
                + ",id LIMIT 8"
            )
            groups.append((model, role, list(rt.db.execute(query, (model, role)))))
    reference, reference_secs = probe(rt, groups)
    layers = rt.decoder.layers[:5]
    hooks = [handle for layer in layers for handle in stage(layer)]
    torch.cuda.empty_cache()
    staged, staged_secs = probe(rt, groups)
    identical = reference == staged
    use_staging = identical and staged_secs < reference_secs
    comparison = {
        "prompts": [key(m, r, text) for m, r, texts in groups for text in texts],
        "short_and_long_prompts_per_model_role": 8,
        "all_probabilities_bit_identical": identical,
        "all_resident_cuda_seconds": reference_secs,
        "staged_cuda_seconds": staged_secs,
        "staged_layers": len(layers),
        "selected_staging": use_staging,
        "unix_time": time.time(),
    }
    if not use_staging:
        for handle in hooks:
            handle.remove()
        layers.to("cuda")
    save("cuda-placement-check.json", comparison)
    print(  # noqa: T201
        "Frozen CUDA equivalence",
        identical,
        "seconds",
        round(reference_secs, 2),
        round(staged_secs, 2),
        "staging",
        use_staging,
        flush=True,
    )


if __name__ == "__main__":
    runtime = Runtime()
    choose_placement(runtime)
    panel(runtime, "stage1")
