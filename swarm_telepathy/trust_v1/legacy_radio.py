"""Run the unchanged v3 mission radio for the common departure packet and grid reference."""

import time

from swarm_telepathy.delivery_env import STATIONS
from swarm_telepathy.interaction_v3 import inference
from swarm_telepathy.interaction_v3.staged_inference import stage
from swarm_telepathy.recovery_pair.control_grid import SYSTEM
from swarm_telepathy.recovery_pair.signals import radio_text

from .common import CLUSTERS, LOCAL, OUT, P, lines, readrows, shard, write
from .world import datapath


def run():
    start = time.monotonic()
    folder = LOCAL / "frozen-v3-radio"
    folder.mkdir(parents=True, exist_ok=True)
    inference.CACHE = folder
    rt = inference.Runtime()
    for layer in rt.decoder.layers[:5]:
        stage(layer)
    inference.torch.cuda.empty_cache()
    all_rows = []
    for c in CLUSTERS:
        cases = list(readrows(shard(c, "delivery")))
        obs = list(readrows(datapath(c, "delivery")))
        assert [x["case_id"] for x in cases] == [r["case"] for r in obs]
        draws = []
        for n in (2, 3):
            prompts = [
                (SYSTEM, radio_text(case["settings"], [(p["acq"], p["bearing"]) for p in r["packets"][:n]]))
                for case, r in zip(cases, obs, strict=True)
            ]
            vals = rt.score("adapted", "explorer", prompts)
            draws.append(
                [
                    (STATIONS[q.index(max(q))], q, inference.key("adapted", "explorer", pr))
                    for pr, q in zip(prompts, vals, strict=True)
                ]
            )
        all_rows.extend(
            {
                "case": r["case"],
                "cluster": c,
                "initial": a[0],
                "reply": b[0],
                "initial_probs": a[1],
                "reply_probs": b[1],
                "initial_prompt": a[2],
                "reply_prompt": b[2],
            }
            for r, a, b in zip(obs, *draws, strict=True)
        )
    lines(OUT / "frozen-v3-grid-radio.jsonl.gz", all_rows)
    cost = rt.db.execute("SELECT SUM(seconds),SUM(n) FROM timing").fetchone()
    write(
        OUT / "frozen-v3-grid-runtime.json",
        {
            "cases": len(all_rows),
            "unique_forwards": cost[1],
            "cuda_seconds": cost[0],
            "wall_seconds": time.monotonic() - start,
            "gpu": rt.device,
            "adapter": P["freeze"]["adapter"],
            "prompt": "unchanged timestamp-directed v3 receipt using measured compass and acquisition ticks; v4 training and zero-shot arms are a separate gated stage",
        },
    )


if __name__ == "__main__":
    run()
