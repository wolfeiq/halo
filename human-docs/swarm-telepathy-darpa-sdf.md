# DARPA SubT SDF scene audit

The [SDF exporter](../swarm_telepathy/darpa_sdf_data.py) copies 68 complete, pinned Gazebo world descriptions into a separate audit package. Each SDF is paired by path and world name with one of the 68 [audited DOT graphs](swarm-telepathy-source-scenarios.md). These are source scene files. No robot was launched, and the package contains zero sensor observations, actions, trajectories, SFT rows, or Offline GRPO groups.

The source is [`osrf/subt` at `083c6a8acb0c25aa1a35e34517e628cd3b52ae77`](https://github.com/osrf/subt/tree/083c6a8acb0c25aa1a35e34517e628cd3b52ae77/subt_ign/worlds). Its [repository license](https://github.com/osrf/subt/blob/083c6a8acb0c25aa1a35e34517e628cd3b52ae77/LICENSE) and [`subt_ign/package.xml`](https://github.com/osrf/subt/blob/083c6a8acb0c25aa1a35e34517e628cd3b52ae77/subt_ign/package.xml) identify Apache 2.0 for the package. The 3D models named by the SDFs live on Gazebo Fuel, outside this repository. Their model bytes and individual licenses are absent from this export.

## Reproduce the package

Use the project container and a scratch volume outside the checkout. The exporter reads each file from the pinned Git commit, checks the DOT hashes against `source_pins.json`, and writes the SDF bytes unchanged.

```bash
git clone --filter=blob:none --no-checkout https://github.com/osrf/subt.git /scratch/osrf-subt-git
git -C /scratch/osrf-subt-git fetch origin 083c6a8acb0c25aa1a35e34517e628cd3b52ae77
python -m swarm_telepathy.darpa_sdf_data \
  --darpa-git /scratch/osrf-subt-git \
  --out /scratch/darpa-sdf-audit
cd /scratch/darpa-sdf-audit
sha256sum -c checksums.sha256
```

`sdf/subt_ign/worlds/` contains the 68 original SDF files. `scenes.jsonl` maps each world to its DOT path and hash, SDF path and hash, included models, resource URIs, and effective split. `fuel_uris.jsonl` lists each distinct external Fuel URI and every world that references it. `manifest.json` records the source commit, license evidence, exclusions, split counts, and the absence of rollouts. `checksums.sha256` covers every package file except itself.

The source tree has 160 SDF files under `subt_ign/worlds/`. The package selects the 68 world SDFs paired with pinned DOT files; it excludes 92 other SDFs, including nested model descriptions. The effective whole-world splits are 36 train candidates, 10 validation worlds, and 22 holdouts. They inherit the [DOT topology leakage screen](swarm-telepathy-source-scenarios.md); identical SDF bytes also share the most restrictive split. These assignments reserve worlds for later collection and do not authorize training on SDF metadata.

The 68 worlds contain 8,251 Fuel URI references to 327 distinct URIs, none with an explicit model version. Source model versions and licenses therefore remain unresolved. `final_prelim_01.sdf` also contains an XML comment with a double hyphen in a CLI flag. The exporter preserves that exact pinned file byte for byte and strips comments only while indexing its XML; any other malformed SDF fails. The manifest flags the known file as not well formed. A Gazebo launch must validate the world and resolved assets separately before any record can be called a simulator rollout.
