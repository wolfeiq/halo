# DARPA SubT visibility scenario export

`swarm_telepathy.source_scenarios` converts the 68 pinned `osrf/subt` DOT files into a separate, checksum-verified topology package. It does **not** export SFT rows, GRPO groups, robot trajectories, survivor labels, blocked passages, or simulator results. The DOT edges describe heuristic **radio visibility**, not traversable movement or travel time.

Use the staged source directory from the [source data audit](swarm-telepathy-data-audit.md), then run:

```bash
python -m swarm_telepathy.source_scenarios \
  --darpa-dir /sources/darpa \
  --out /scratch/darpa-visibility-scenarios
cd /scratch/darpa-visibility-scenarios
sha256sum -c checksums.sha256
```

The exporter verifies every file and repository license against `source_pins.json` before writing, and includes the verified repository license and full Apache-2.0 text in the output. `worlds.jsonl` records each graph's source SHA-256, commit, world ID, candidate and effective splits, vertex IDs, visibility edges with their original cost labels, and a synthetic staging-to-vertex reachability probe. The probe selects the farthest vertex reachable by *visibility hops* and is explicitly marked as synthetic; it says nothing about a route a robot can drive or a survivor location.

`manifest.json` records the split counts and each exact or near topology relationship. The split unit is the whole world. A five-round Weisfeiler-Lehman fingerprint groups graphs with matching structure under vertex renaming; a conservative degree-signature rule groups worlds within one vertex and one edge. All members take the most restrictive original split (`test_holdout` before `validation` before `train_candidate`). These hashes and signatures are leakage screens, not proof that the remaining worlds are independent. Every record remains `training_eligible: false` until source-derived scenarios have defensible movement and sensing semantics and a further near-duplicate review.
