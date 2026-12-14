# Swarm Telepathy carrier navigation without a route planner

The six workers completed the first selection round and collected round two before Modal paused the workspace. The blind rosters remain sealed. [Measured results, evidence and resume point](../swarm_telepathy/results/unaided-navigation-v1/progress.md)

## Two experiments

| | Planner-assisted delivery | Unaided carrier navigation |
|---|---|---|
| Question | Can the team communicate the active dock and physically deliver there with route control? | Can the learned carrier navigate from its observations and the relayed dock? |
| Scout and explorer | Changed together with the carrier in the original-Qwen comparison | Use the frozen C-F0-s3 radio adapters in every condition |
| Primary carrier menu | The controller uses breadth-first search on the observed map to offer route-shortening moves | The carrier scores all four moves and takes its greedy choice |
| Controls | Trained team and original Qwen with the same route controller | New carrier with a local guard, frozen C-F0-s3 raw, original Qwen carrier raw, and the locked planner-assisted team |
| Blind layouts | 24 per environment | 192 fresh grid layouts and 48 fresh layouts per native engine |
| Training | Complete | Carrier-only DAgger, three seeds per arm. Joint RL stays off. |

The locked planner-assisted team delivered **23/24 on grid, 24/24 in Gazebo and 23/24 in Isaac Sim**. Replacing all three roles with original Qwen under the same controller gave **6/24, 7/24 and 6/24**. On the archived carrier decision panel, the planner left one eligible move on 981 of 1,100 turns. Earlier native development trials with the local revisit guard and frozen C-F0-s3 yielded 9/12 in Gazebo and 10/12 in Isaac. The primary endpoint in this study uses the full move menu. [Planner-assisted results](../swarm_telepathy/results/native-development-f01273d7/blind-original-qwen/comparison.md) · [Earlier controller comparison](../swarm_telepathy/results/native-development-f01273d7/navigation-retest/report.md)

## Study registration

The primary result requires at least **164/192 on grid and 41/48 in each simulator**, plus a paired two-sided exact McNemar win over the original-Qwen carrier at p < 0.05 in each environment. Guard adds the local wall and gate mask and suppresses revisits when an unvisited legal move is available. Mask alone is descriptive. All conditions share each environment's starts, destinations and deadlines. Native delivery requires the physical pickup and authorized release by the deadline. [Registered protocol](../swarm_telepathy/results/unaided-navigation-v1/protocol-unaided-v1.json)

The CPU registration reserved 10,543 layouts across selection, confirmation, native development, blind evaluation, smoke and all possible training rounds. The expert delivered on every registered grid check. The audit compared both open and closed footprints against 77,046 historical grid hashes and 1,510 native hashes and recorded zero overlaps. The three blind rosters have hash commitments. Stage 1 receives only the 41 open rosters. [Roster audit](../swarm_telepathy/results/unaided-navigation-v1/roster-registration.json)

All three controllers ran one fresh smoke mission in each simulator. Across the six missions, the native prompt matched the grid v3 renderer on all 38 carrier turns after supplying the measured gate height, range, feedback height and physics clock. The check covered the full messages, map rows, adjacency, visits and eligible actions. These missions serve as tooling checks. [Prompt parity](../swarm_telepathy/results/unaided-navigation-v1/smoke-parity.json) · [Smoke replay evidence](../swarm_telepathy/results/unaided-navigation-v1/smoke-evidence.json)

The Modal preflight verified the base revision, step-612 warm start, frozen radio weights, the three selected v5 X checkpoints, their inherited collections and the open roster hashes. X+ continues aggregate DAgger. N adds a 15% opportunity to execute a legal non-shortest move during collection. Both arms train on the expert's accepted shortest moves. [Checkpoint and roster verification](../swarm_telepathy/results/unaided-navigation-v1/remote-inputs.json)

Both training arms receive the correct dock from the scripted v5 scout and explorer when collecting carrier examples. Every scored rollout uses the same learned C-F0-s3 scout and explorer, including the original-Qwen carrier control. A preliminary X+ seed 1 engineering run used learned dispatch during collection. The learned and expert dispatches agreed on 255 of its 256 training layouts. On the other layout the expert sent JADE and the learned radios sent AMBER. The official X+ round recollects all 256 registered layouts and refits the adapter from step 612. The preliminary adapter has its own output directory and is excluded from selection. [Dispatch audit](../swarm_telepathy/results/unaided-navigation-v1/dispatch-provenance.json)

The first six official collections executed expert dispatch on **1,536/1,536 training layouts**. The N collectors injected 401, 412 and 432 legal non-shortest moves across seeds 1–3. Every injected move was outside its training state's accepted labels. X+ injected zero moves. The excluded engineering pilot used 0.368 H200 worker-hours. [First-round trajectories and worker receipt](../swarm_telepathy/results/unaided-navigation-v1/round-1-collection-check.json)

The native inference service reproduced all eight archived action-score vectors used to verify role assignment. That check included two original-Qwen carrier turns with the trained radios still active for the scout and explorer. [Role assignment check](../swarm_telepathy/results/unaided-navigation-v1/role-service-check.json)

## Frozen grid controls

| Carrier and move menu | K6 development | K6 tight |
|---|---:|---:|
| Original Qwen, raw | 12/384 | 7/384 |
| Frozen C-F0-s3, raw | 313/384 | 261/384 |
| Frozen C-F0-s3, local revisit guard | 323/384 | 266/384 |
| Frozen C-F0-s3, route planner | 380/384 | 376/384 |

On K6 development, replacing only the original carrier with C-F0-s3 gained 301 deliveries, or 78.4 percentage points, with the full move menu. The route planner added a further 67 deliveries with the same C-F0-s3 weights. All 5,376 control trajectories across both rosters were checked against their registered layouts, radio roles and action menus. These confirmation results measure the existing carriers. [All controls and trace hashes](../swarm_telepathy/results/unaided-navigation-v1/grid-control-check.json)
