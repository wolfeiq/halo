# Qwen3-4B delivery pilot, 9 December 2026

The pilot uses one H200 and the pinned Qwen3-4B-Instruct-2507 weights. All policies see the same 32 development layouts and 1,260 development decisions. The fixed budget is 32 SFT updates and two carrier GRPO updates. Full-team readiness, blind-grid scoring and native evaluation are later stages.

| Policy | Authorized deliveries | Scout macro recall | Explorer macro recall | Carrier macro recall |
| --- | ---: | ---: | ---: | ---: |
| Frozen Qwen | 0/32 | 28.1% | 25.0% | 30.1% |
| Shared SFT, step 32 | 0/32 | 21.9% | 27.3% | 51.3% |

Frozen Qwen hit the deadline on all 32 missions. After SFT, 25 timed out and seven reached the wrong dock. The warm start used 512 training examples from the 3,670-row pool, approximately 0.14 epoch. Training loss fell from 4.51 at step one to 0.255 at step 32. The carrier improved on the decision panel while the team still made zero authorized deliveries. Every development request received a prediction in both profiles.

## Online carrier results

The preregistered carrier run uses four new layouts per update, eight branches per layout, an 18-tick deadline reserve and an SFT KL reference. The scout and explorer retain their SFT weights. Each checkpoint is scored on the same complete development missions. The full compute budget and held-out rosters remain reserved.

| Carrier GRPO checkpoint | Fresh training branches | Training moves blocked | Development deliveries | Development failures | Development blocked attempts |
| --- | ---: | ---: | ---: | --- | ---: |
| Update 1 | 32 | 275/396 | 0/32 | 26 deadlines, 6 wrong docks | 450 |
| Update 2 | 32 | 302/516 | 0/32 | 26 deadlines, 6 wrong docks | 447 |

All eight training groups had variation in carrier reward. None had variation in authorized delivery. The carrier received a learning signal, but blocked moves were common and neither update increased deliveries. Both checkpoints tied at 532 mean capped ticks. The selection rule retains update one. The development panel after SFT also puts both radio roles far below the 95% joint-training threshold.

The largest discrepancy between a sampled token log probability and its pre-update recomputation was 0.417 nats in update one and 0.164 in update two. Weights had not changed at that point. The cause remains unverified. The implementation now records the pre/post difference with the same optimizer batch layout as a separate diagnostic. Resolve the discrepancy before increasing the compute budget. These development results do not establish native transfer.

[Training plan and reward definitions](swarm-telepathy-posttraining.md)

## Artifact recovery

The sealed SFT run yielded the adapter identity and full frozen/SFT predictions. The provider terminated the carrier image build after both optimizer updates and both complete development evaluations, during final decision-panel evaluation. Modal returned `PermissionDeniedError('')`. The two mission summaries and training metrics were recovered from the logs. The carrier adapter, raw trajectories and final carrier decision panel could not be recovered. The selection rule picks step one on the recorded tie, but there is no deployable carrier checkpoint from this pilot.
