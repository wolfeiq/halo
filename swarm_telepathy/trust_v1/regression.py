"""Check the unchanged mission radio on its archived legal-action panels."""

import json
import time

from swarm_telepathy.interaction_v3 import inference
from swarm_telepathy.interaction_v3.policies import load_missions
from swarm_telepathy.interaction_v3.staged_inference import stage
from swarm_telepathy.unaided_registration import checked

from .common import LOCAL, OUT, ROOT, lines, write


def run():
    path = ROOT / ".cache/native-dev/joint-preparation-f01273d7/dev_decisions.jsonl"
    digest = "fbaf2205adfde6236a1f046104e105902ed858087a1d755ca1cd1e4874589bfb"
    cases = [json.loads(line) for line in checked(path, digest).splitlines()]
    inference.CACHE = LOCAL / "frozen-v3-radio"
    start = time.monotonic()
    rt = inference.Runtime()

    def spent():
        return float(rt.db.execute("SELECT SUM(seconds) FROM timing").fetchone()[0])

    before = spent()
    for layer in rt.decoder.layers[:5]:
        stage(layer)
    inference.torch.cuda.empty_cache()
    results = []
    counts = {}
    for role, threshold in (("scout", 32), ("explorer", 124)):
        group = [r for r in cases if r["role"] == role]
        texts = [tuple(m["content"] for m in r["messages"] if m["role"] in ("system", "user")) for r in group]
        p = rt.score("adapted", role, texts)
        good = 0
        for r, q in zip(group, p, strict=True):
            menu = inference.MENUS[role]
            action = max(r["allowed_actions"], key=lambda a, probs=q, opts=menu: probs[opts.index(a)])
            ok = action in r["accepted_actions"]
            good += ok
            results.append(
                {
                    "decision": r["decision_id"],
                    "role": role,
                    "prompt_sha256": r["prompt_sha256"],
                    "action": action,
                    "accepted": ok,
                }
            )
        counts[role] = {"n": len(group), "accepted": good, "threshold": threshold, "pass": good >= threshold}
    missions = [m for m in load_missions("stage2") if m.c["kind"] == "ordinary"]
    delivery = sum(m.trial("always_departure", "combined")["delivered"] for m in missions)
    lines(OUT / "unchanged-radio-regression.jsonl.gz", results)
    write(
        OUT / "regression.json",
        {
            "validation_sha256": digest,
            "roles": counts,
            "ordinary_delivery": {
                "delivered": delivery,
                "n": len(missions),
                "reference": 378,
                "source": "replayed v3 frozen inference ledger through original combined-noise grid scorer",
            },
            "additional_cuda_seconds": spent() - before,
            "wall_seconds": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    run()
