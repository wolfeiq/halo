# Radio SFT and carrier training gates

The original 32-step run consumed 512 of 3,670 training rows. Reconstructing the seeded sampler yields 40 scout, 39 explorer and 433 carrier examples. The count of 512 comes from the trainer. The role breakdown is reconstructed because the old run did not archive individual batches.

## What the token audit found

On all 1,260 development decisions the archived SFT prompt prefix and gold action tokens matched the policy renderer. For the matched scout example with gold answer NORTH, the policy received 121 prefix tokens. The old Halo collator scored the assistant header at positions 118–120, the two NORTH tokens at 121–122, and EOS at 123. Choosing the first command token at 121 determines this four-way action. The three header tokens, forced suffix and EOS contributed to the old loss.

An independent decoder used only printed observations to reconstruct the answer on every radio SFT row and all 160 development radio decisions. It recovered all 256 training scout labels, all 256 training explorer labels, all 32 development scout bearings and all 128 development-panel station choices.

| Old pilot radio behavior | Frozen Qwen | After 32 SFT steps |
| --- | ---: | ---: |
| Scout correct | 9/32 | 7/32 |
| Explorer correct | 32/128 | 35/128 |

Frozen Qwen chose JADE for every explorer request. After SFT, the explorer chose JADE zero times and the scout chose WEST zero times. Confusion matrices and per-role negative log likelihoods accompany the report.

Rerunning the archived SFT checkpoint on the H200 gave mean first-decision full-vocabulary losses of 1.395 nats for scout, 1.474 for explorer and 1.200 for carrier. The original 0.255 was the last training-batch average across multiple supervised positions. The two measurements use different targets and examples.

## Unchanged-weight replay

The revised scorer uses the stored prompt IDs and legal action paths, fixed padding buckets and the same temperature in both passes. The H200 probe checked every legal token at 241 carrier, 16 scout and 16 explorer decisions. All three maximum discrepancies were 0.0 nats. The masked backward pass initially produced a nonfinite gradient through the Hopper cuDNN attention path. Enabling Halo's existing SDPA guard gave finite gradient norms of 0.446, 0.694 and 1.448 respectively. The probe applied zero optimizer updates.

## Training and evaluation order

1. Preserve all 3,670 unique demonstrations. Each balanced epoch draws 815 examples in each of 12 role/action classes, for 9,780 total exposures. Report unique examples and repeated exposures separately. Apply full-vocabulary cross-entropy only at positions where the legal commands branch. Score frozen development requests at each epoch, and compare development accuracy with a fixed training probe.
2. Require at least 95% macro recall separately on the 32 scout and 128 explorer development decisions with full prediction coverage. Verify behavior probabilities against the optimizer on the actual device. Save the original prompt IDs, legal action token paths, EOS, padding and temperature so the optimizer can reproduce the sampled distribution.
3. Give the carrier a correct dispatch from the scripted radios. Every movement choice stays with the carrier. Report dock arrival, blocked attempts, retries and terminal reasons. Save and commit checkpoint weights, training state and raw trajectories before evaluating an online update.
4. Proceed to joint training only when the team passes the per-role gate and the carrier reaches the dock in at least 80% of correct-dispatch development missions. Evaluate final native delivery on the separate preregistered suite.

[Delivery plan](swarm-telepathy-posttraining.md) · [Previous pilot](swarm-telepathy-pilot.md)

## Balanced Qwen3-4B pilot

The shared LoRA completed three full balanced epochs, 29,340 example exposures and 918 optimizer steps. Every epoch included all 3,670 distinct demonstrations. Items repeated within an epoch count as optimizer exposures only. The development decision panel uses accepted actions for carrier navigation because a position can admit multiple valid moves.

The radio checkpoint selection rule ranks the weaker radio role first, then the sum of radio recalls, then the earlier checkpoint. Epochs two and three tied on both radio measures. The selected warm start is epoch two, step 612. Its adapter weights have SHA-256 `b301b467c7513c1939f78e5955538a759df29be56281c31f848d607c979da5ea`. The durable checkpoint directory is `/private-delivery-balanced-v1/study/adapters/checkpoint-612` on the private `swarm-telepathy-runs` volume.

At epoch two, replacing the learned radios with correct scripted dispatches gave the same 16 deliveries in aggregate. In the 16 learned-team deadline failures, the carrier made a median of 18 attempts, hit seven blocked directions and revisited three positions after legal moves. Successful missions had medians of 7.5 attempts, one blocked direction and zero revisits. Both groups had a median of zero immediate repeats after rejection. A carrier can obey the latest rejection and still return to the same blocked corridor several turns later.

The first carrier GRPO trial started from epoch one. It sampled 128 branches in four updates. With correct dispatches its development deliveries went from 13 of 32 to 12, 12, 13 and 13. The final checkpoint delivered on exactly the original 13 layouts. It reduced blocked attempts from 197 to 189. That change did not rescue a failed mission.

| Balanced SFT epoch | Scout correct / 32 | Explorer correct / 128 | Carrier accepted / 1,100 | Team deliveries / 32 | Blocked attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 31 | 126 | 702 | 12 | 217 |
| 2 (selected) | 32 | 126 | 740 | 16 | 147 |
| 3 | 32 | 126 | 742 | 15 | 152 |

All mission counts here come from the same 32 development grid layouts. The carrier decision panel scores individual moves, while a delivered mission requires a sequence that reaches the dock before the deadline. Epoch three illustrates the difference. The policy gained two accepted moves on the panel and lost one delivery in the mission suite.

The second carrier GRPO trial started from the selected epoch-two SFT adapter. It sampled 256 branches across four updates on 32 fresh training layouts. The difficulty controller gave the carrier successful training deliveries in every update (22, 12, 17 and 14 out of 64 branches). On the fixed correct-dispatch development layouts, deliveries went from 16 to 15, 15, 15 and 16. Blocked attempts went from 147 to 154, 163, 158 and 134. Both carrier trials ended with their starting delivery count. These short trials establish a reproducible baseline for further carrier work. They leave the benefit of a larger RL run unresolved.

The 80% correct-dispatch requirement means at least 26 deliveries on this 32-mission panel. Joint training and blind native Gazebo and Isaac evaluation remain pending. No native performance claim follows from this grid pilot.

One trajectory makes the failure easy to inspect by hand. On development mission `delivery-145408`, the epoch-two carrier moved south to cell (4, 4). It then alternated south and east for 20 blocked attempts at that same cell until the deadline. The case is in `evidence/radio/epoch-2-evidence.tar.xz`, member `evaluation-2/missions.json/sft.json`.

In the second carrier trial, 7, 3, 6 and 3 of the eight rollout groups per update contained both a delivery and a failure. The maximum unchanged-weight discrepancy was zero at every update. These checks rule out a complete absence of delivery contrast or an observed replay mismatch in this trial. They leave open whether more or different carrier experience will improve development delivery.
