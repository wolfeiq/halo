# Delivery evaluation

Use the development readiness gate before joint training. The evaluator's
`predict` command writes prediction JSONL and a corresponding
`*.policy.json` identity. The readiness command uses the emitted identity to
bind those predictions to the three operator-approved role adapter digests.

```bash
python -m swarm_telepathy.delivery_evaluation --readiness \
  --validation dev_decisions.jsonl \
  --predictions specialists.jsonl \
  --policy-identity specialists.policy.json \
  --role-sha256 "scout=$SCOUT_ADAPTER_SHA" \
  --role-sha256 "explorer=$EXPLORER_ADAPTER_SHA" \
  --role-sha256 "carrier=$CARRIER_ADAPTER_SHA" \
  --output readiness.json
```

The receipt goes to `readiness_receipt` in the joint trainer config. Each
role must independently reach 0.95 macro-averaged recall across its four
action classes. The reference `target_action` assigns the class for
weighting. The scorer accepts equally valid actions listed in
`target_actions`. Every frozen development decision must have a prediction
from the same exact policy and prompt. The receipt gives overall and per-role
decision coverage, class support, and predictions per class. An absent class
leaves macro recall undefined for that role. A missing prediction counts as
an incorrect decision for its class and also fails the coverage gate. The
command exits 1 on a failed gate and writes the reason in the receipt metrics.
The 0.95 threshold applies to development decision recall.

## Native release gate

Run `python -m swarm_telepathy.delivery_evaluation manifest.json --output
release.json` inside the image. Keep the manifest, referenced JSONL, and
original native text files together. Its `files` object records relative
`path` and lowercase `sha256` for each entry below. It also contains
`action_classes` for Scout, Explorer and Carrier, and distinct
`policy_sha256` values for the scripted, frozen, SFT and trained profiles.
Freeze the case roster, geometry signatures, thresholds and tested checkpoint
before examining held-out outcomes. The pilot preregisters exactly 24 fresh,
distinct Gazebo geometries and 24 fresh, distinct Isaac geometries. Each of the
four policy profiles runs on every registered geometry in its engine. A smaller
or larger case registry cannot pass this release gate. Artifact digests check immutable inputs
on replay. The lab run record supplies the chronology.

| File key | Row fields |
| --- | --- |
| `training` | `geometry_id`, canonical D4 `geometry_sha256`, and the actual optimizer `prompt` or `messages`. Include all optimizer rows for both learning stages. |
| `validation` | Geometry identity, `decision_id`, `role`, visible `messages`, full `allowed_actions`, canonical `target_action`, and optional `target_actions`. |
| `scripted`, `frozen`, `sft`, `trained` | Validation predictions with `decision_id`, exact `prompt_sha256` and `action`. |
| `cases` | `case_id`, `engine` (`gazebo` or `isaac`), `split: test`, geometry identity and frozen `deadline_step`. |
| `test_decisions` | `case_id`, geometry identity, `decision_id`, `role`, `profile`, `policy_sha256` and actual policy-visible `messages` from the native test dispatch. Include every reached observation from the compared policies. |
| `native` | `case_id`, `engine`, `geometry_sha256`, `profile`, `policy_sha256`, `deadline_step`, `terminal_step`, `status`, `trace_path`, `trace_sha256` and one-based `trace_line`. |

For native `status: delivered`, include `pickup_lift_m`, `release_step`,
`authorized_receiver`, `detached`, `payload_xyz_m` and `receiver_xy_m`.
Also include measured `payload_motion_0_2s_m` for Gazebo or
`payload_velocity_m_s` for Isaac. Keep the original native outcome at
`trace_line`. The bridge can accept raw JSONL or the original
`V3_OUTCOME`, `V4_OUTCOME` or `DATA_OUTCOME` log line. The scored case ID
must be the simulator's native layout ID. The gate re-reads both the terminal
label and the original physical measurements before accepting a delivery.
Mark policy failures as `failed` and separately flag missing simulator
observations as `infrastructure_failure` in the native run record.

Release needs clean split isolation, trained readiness across all roles,
complete paired evidence on both engines, a successful scripted reference
in every paired case, and more measured delivery wins than losses against
both frozen and SFT. Unavailable native cases stay in the scheduled
denominator. The report gives each profile's certified delivery fraction and
two-sided 95% Wilson score interval for each engine. If a scheduled observation
is missing or blocked by infrastructure, the interval describes the
certified-on-schedule fraction only. The report separately lists observed
policy outcomes and their coverage. The paired sign test uses only cases
with an observed outcome under both compared policies. Wilson bounds describe
each profile's rate. The paired statistic handles the shared worlds.

Scripted substitutes, grid proxy transitions and historical results under a
different policy interface belong in separate diagnostics.
