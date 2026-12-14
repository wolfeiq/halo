# Swarm Telepathy source data audit

This is the pre-training data package in [`swarm_telepathy/audit/`](../swarm_telepathy/audit/manifest.json). It inventories public underground sources and contains three example SFT rows and three matching Offline GRPO groups. Their IDs are marked audit-only in the provenance file. No model was trained on this package.

| Source | Pinned version and provenance | License evidence | Collected here | Training status |
| --- | --- | --- | --- | --- |
| [SubTGraph](https://github.com/LTU-RAI/SubTGraph/tree/21a1bcabf37c8f2f6f236ba40b916094d9903b5b/benchmark) | Benchmark commit `21a1bcabf37c8f2f6f236ba40b916094d9903b5b`; [generator](https://github.com/LTU-RAI/SubTGraph/blob/1fd287906210cfded87545d600513646de364b10/src/main.py#L389-L416) commit `1fd287906210cfded87545d600513646de364b10` | Repository [MIT license](https://github.com/LTU-RAI/SubTGraph/blob/21a1bcabf37c8f2f6f236ba40b916094d9903b5b/LICENSE). The linked [Zenodo data record](https://doi.org/10.5281/zenodo.24191984) Rights field was inaccessible, so the benchmark data license is unverified. | SHA-256, shape, cell counts and four-neighbor occupied-cell counts for 75 topological pickles, 25 per environment family. No pickles, meshes or renders are copied into the package. | Quarantined pending data-rights review. |
| [DARPA SubT virtual worlds](https://github.com/osrf/subt/tree/083c6a8acb0c25aa1a35e34517e628cd3b52ae77/subt_ign/worlds) | `osrf/subt` commit `083c6a8acb0c25aa1a35e34517e628cd3b52ae77`; DOT visibility graphs generated from tile TSVs. | Repository [Apache-2.0 license](https://github.com/osrf/subt/blob/083c6a8acb0c25aa1a35e34517e628cd3b52ae77/LICENSE); DOT files have no separate notices. Referenced models and meshes may have separate terms and were excluded. | SHA-256, vertex and edge counts for 68 DOT graphs. Edge labels are heuristic visibility costs, not travel time. | Candidate topology source, pending this audit. |
| [MARBLE SubT Finals](https://arpg.colorado.edu/marble/) | CU Boulder ARPG publisher page, unversioned, inspected 2026-12-06. One Finals course at Kentucky Megacavern; BS, D01, D02, H01 and H02. | Publisher page states Apache-2.0; archive notices were not inspected. | The publisher's 14 download listings: nine rosbags totaling about 82.3 GB and five video listings. No raw file or checksum was accessible. | Field holdout inventory only. Zero verified sensor or training rows. |

The separate [DARPA virtual ground-truth repository](https://github.com/subtchallenge/virtual_ground_truth) contains artifact coordinates but has no visible license; its content was excluded. The [LTU DARPA world mirror](https://github.com/LTU-RAI/darpa_subt_worlds) also contains third-party tiles and meshes, which were excluded. Neither artifact coordinates nor observed radio messages are present in the collected DOT graphs.

## Candidate splits

| Source | Train candidates | Validation | Test or field holdout | Rule |
| --- | ---: | ---: | ---: | --- |
| SubTGraph | 45 | 15 | 15 | Within each of the three environment families, worlds 01–15 / 16–20 / 21–25. The split is provisional while rights remain unverified. |
| DARPA SubT | 41 | 9 | 18 | All paths containing `final` are held out; other `practice` worlds are validation; remaining worlds are train candidates. Byte-identical graph hashes cannot cross splits. |
| MARBLE | 0 | 0 | 14 listings | All recordings are reserved for later field evaluation; no raw sequence has been inspected or split. |

Worlds, rather than individual action rows, are the split unit. The DARPA export initially exposed three `finals_systems_*` DOT files identical to `final_event_08.dot`; the hash check puts all of them in the holdout. This split still needs a near-duplicate topology review before any training export. MARBLE's single Finals mission cannot be made independent by randomly splitting timestamps or robots.

## Example rows and labels

[`sample_sft.jsonl`](../swarm_telepathy/audit/sample_sft.jsonl) uses Halo's `messages` conversation shape. [`sample_offline_grpo.jsonl`](../swarm_telepathy/audit/sample_offline_grpo.jsonl) uses `prompt`, `completions` and numeric `rewards`. The matching [`sample_provenance.jsonl`](../swarm_telepathy/audit/sample_provenance.jsonl) identifies the source commit, path, SHA-256, and label rule for each ID.

All six examples use the actual unweighted adjacency of the included [`sample_source.dot`](../swarm_telepathy/audit/sample_source.dot) (SHA-256 `2d0563dfd3a060c260767045f43c63d248cfc661583ca5929cbac672685b2f6c`). Their target tiles are synthetic assignments to real graph nodes. The SFT answer selects the unique neighbor that shortens the minimum-hop path; each GRPO candidate receives 1 for that move and 0 otherwise. These are **route-choice format examples**, not observed robot actions, survivor locations, radio reports, or full-mission rewards. They do not yet constitute the rescue-policy training set.

The [source audit builder](../swarm_telepathy/source_audit.py) checks every collected file against the immutable [source pin list](../swarm_telepathy/source_pins.json) before labeling it with an upstream commit. It statically reads SubTGraph pickle opcodes and float64 buffers; it never calls `pickle.load`. The archive includes the full upstream Apache-2.0 `COPYING` text for the copied DOT graph, with only its trailing blank line removed. Unlisted output files are rejected.

Stage exactly the source files used here with Git. These commands require `git`, `rg`, and `tar`; use a scratch volume with at least 16 MB free for the selected files and clone metadata:

```bash
AUDIT_STAGE=/path/to/scratch/swarm-audit
mkdir -p "$AUDIT_STAGE/subtgraph" "$AUDIT_STAGE/darpa"
git clone --filter=blob:none --no-checkout --branch benchmark https://github.com/LTU-RAI/SubTGraph.git "$AUDIT_STAGE/subtgraph-git"
git clone --filter=blob:none --no-checkout https://github.com/osrf/subt.git "$AUDIT_STAGE/darpa-git"
git -C "$AUDIT_STAGE/subtgraph-git" fetch origin 21a1bcabf37c8f2f6f236ba40b916094d9903b5b
git -C "$AUDIT_STAGE/darpa-git" fetch origin 083c6a8acb0c25aa1a35e34517e628cd3b52ae77
git -C "$AUDIT_STAGE/subtgraph-git" cat-file -e '21a1bcabf37c8f2f6f236ba40b916094d9903b5b^{commit}'
git -C "$AUDIT_STAGE/darpa-git" cat-file -e '083c6a8acb0c25aa1a35e34517e628cd3b52ae77^{commit}'
git -C "$AUDIT_STAGE/subtgraph-git" ls-tree -r --name-only 21a1bcabf37c8f2f6f236ba40b916094d9903b5b benchmark | rg 'subtgraph\.topological\.pkl$' > "$AUDIT_STAGE/subtgraph-paths.txt"
git -C "$AUDIT_STAGE/darpa-git" ls-tree -r --name-only 083c6a8acb0c25aa1a35e34517e628cd3b52ae77 subt_ign/worlds | rg '\.dot$' > "$AUDIT_STAGE/darpa-paths.txt"
git -C "$AUDIT_STAGE/subtgraph-git" archive 21a1bcabf37c8f2f6f236ba40b916094d9903b5b LICENSE $(cat "$AUDIT_STAGE/subtgraph-paths.txt") | tar -xf - -C "$AUDIT_STAGE/subtgraph"
git -C "$AUDIT_STAGE/darpa-git" archive 083c6a8acb0c25aa1a35e34517e628cd3b52ae77 LICENSE COPYING $(cat "$AUDIT_STAGE/darpa-paths.txt") | tar -xf - -C "$AUDIT_STAGE/darpa"
```

Then regenerate inside the project's container with that scratch volume mounted at `/sources`:

```bash
python -m swarm_telepathy.source_audit \
  --subtgraph-dir /sources/subtgraph \
  --darpa-dir /sources/darpa \
  --out /workspace/swarm_telepathy/audit
cd /workspace/swarm_telepathy/audit
sha256sum -c checksums.sha256
```

The tracked package contains derived inventories, sample rows, one DOT graph, repository license notices and the full Apache-2.0 terms. It contains no meshes, SubTGraph pickles or MARBLE bags. The current Cloud environment could not reach `drive.google.com` (egress 403), and its free disk space was below the sum of MARBLE's listed rosbags. A future raw-data audit needs a suitably sized volume, file checksums, ROS topic and timestamp inspection, and a field split. Terra Incognita and Isaac integration come after this source review; no Isaac access or run is represented here.

The paired [DARPA SDF scene audit](swarm-telepathy-darpa-sdf.md) contains pinned 3D world descriptions and their external model dependency inventory. It contains no simulator observations or trajectories.
