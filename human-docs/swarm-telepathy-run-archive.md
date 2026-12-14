# Swarm Telepathy data and trial archive

[Open the archive](../swarm_telepathy/archive/). The packages preserve the data as reviewed, including unsuccessful missions, frozen-model decisions, scripted controls, earlier training trials and the later balanced-SFT and carrier-GRPO pilot. The HTML, video and mesh files provide visual review alongside the observations and action traces.

| Experiment | Package in the archive's packages directory |
| --- | --- |
| Source inventories, licenses, split decisions, graph examples and initial sensor captures | `swarm-telepathy-data-review.tar.gz` |
| Native simulator captures and rescue missions | `isaac-gazebo-data.tar.gz`, `swarm-rescue-missions.tar.gz` |
| Frozen Qwen rerouting and 12-mission coordination baseline | `qwen-reroute.tar.gz`, `qwen-coordination-12.tar.gz` |
| Delivery handoff and progressively harder mission sets | `handoff-training-candidates.tar.gz`, `broader-delivery-v2.tar.gz`, `hard-delivery-v3.tar.gz`, `hard-delivery-v4.tar.gz` |
| Earlier post-training, RL-only and feedback RL experiments | `halo-posttraining-results.tar.gz`, `halo-rl-only-results.tar.gz`, `halo-feedback-rl-results.tar.gz` and the matching scorecards |
| Balanced SFT and the two correct-dispatch carrier GRPO trials | `swarm-telepathy-online-kit.tar.gz`, including Arrow data, frozen splits, scored predictions, raw rollout evidence and checkpoint receipts |

The [mission history](swarm-telepathy-mission-history.md) describes changes in the task and rewards. The [pilot report](swarm-telepathy-balanced-sft.md) identifies the selected adapter and separates development grid results from native simulator evaluations.

The latest resumable checkpoints live on the private Modal volume `swarm-telepathy-runs`. Its checkpoint receipts identify the weights by SHA-256. The source audit records withheld SubTGraph and CTU source bytes, the licensing questions attached to those copies, and the unsuccessful MARBLE recording downloads. Source manifests identify what was available in each trial.

To verify a checkout, run `sha256sum -c SHA256SUMS` from `swarm_telepathy/archive`. Paired comparisons must use the same roster, simulator and protocol. The 32-layout development grid is a different evaluation from the native Gazebo and Isaac suites.

## Find a historical trial

For earlier training and evaluation runs, decompress `trial-extra/files.jsonl.gz`. Each row gives the original path, byte count, SHA-256, archive basename and member path. The index covers 45,363 source paths across 16 experiment families. `trial-extra/optimizer-log-metrics.jsonl.gz` preserves 337 optimizer metric records extracted from the run logs.

For early captures, failures and commissioning data, use `native-extra/source-index.jsonl.gz`. It maps 8,023 historical paths to the reviewed artifacts or the supplemental native archive. Duplicate records share a stored copy. Inclusion in the archive preserves evidence and does not change a run's training or evaluation eligibility.

The `native-temporary` directory indexes another 235 temporary-workspace records, including Isaac frames, Gazebo startup failures, commissioning diagnostics and pilot reviews. The `cited` directory provides direct access to the four independent-trial audits linked from the mission history.

## Review inputs and checkpoint inventory

The [original post-training feedback](../swarm_telepathy/archive/review-inputs/post-training-feedback.txt) accompanies the revised [training plan](swarm-telepathy-posttraining.md). The [remote file inventory](../swarm_telepathy/archive/checkpoints/modal-volume-files.jsonl) lists the paths and byte counts accessible through the private Modal volume. Separate receipts identify the [SFT checkpoints](../swarm_telepathy/archive/checkpoints/balanced-sft-checkpoints.json) and [carrier checkpoints](../swarm_telepathy/archive/checkpoints/carrier-checkpoints.json). The [export status](../swarm_telepathy/archive/checkpoints/export-status.json) records the download errors and the retrieval command for the selected adapter.

The [small diagnostic model](../swarm_telepathy/archive/checkpoints/tiny-tokenizer-smoke-fixture.tar.gz) is the local fixture used to exercise the tokenizer and checkpoint scoring paths. The selected 4B delivery-policy adapter resides on the private volume.

The [session supplement](../swarm_telepathy/archive/session-extra/CONTENTS.txt) indexes 579 additional paths from the original study and temporary directories. It includes collection and launch scripts, viewer checks, intermediate trials and historical logs. The index records separate original and stored hashes when a log needed redaction.

The [Windows inventory](../swarm_telepathy/archive/windows-extra/inventory.json) covers 26,498 project output paths under the named run and review folders. Each source path has a SHA-256 digest and a corresponding archive location. Three earlier HTML viewers required a separate copy. They are in [earlier-viewers.tar.gz](../swarm_telepathy/archive/windows-extra/earlier-viewers.tar.gz).
