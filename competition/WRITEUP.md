# Swarm Telepathy

## Teaching three robots to agree on a delivery

Team lead: @wolfeiq

A crate is hanging from the carrier in Isaac Sim. The explorer says **JADE**. The carrier reaches JADE, looks up with LiDAR, and finds no active receiver. The crate belongs at **COBALT**. We counted that mission as a failure.

That was one of two misses by our post-trained team across 72 held-out missions. We used Halo to fine-tune one Qwen3-4B adapter shared by a scout, an explorer and a carrier. With the same routing and scoring code, the original model completed **19/72** missions. The post-trained team completed **70/72**. The difference was **70.8 percentage points**.

The most revealing number was how often the original team said JADE. It chose that dock **71 times in 72 missions**. A route planner can take a crate to the wrong place very efficiently.

## Who knows what

The scout sees a beacon in its own coordinate frame. It transmits a compass bearing. The explorer interprets that report and chooses one of four named docks. The carrier receives that dispatch, a survey and local observations. It has to reach the receiver before the deadline. The three roles share weights, but each sees its own prompt. The route controller sees the dispatched dock. Only the scorer checks the authorized destination against ground truth.

```mermaid
flowchart TD
    W["Qwen3-4B-Instruct-2507"] --> S["Halo supervised fine-tuning<br/>3,670 demonstrations · balanced by role and action"]
    S --> D["One DAgger round<br/>Expert labels on states the carrier visited"]
    D --> A["Frozen shared LoRA · C-F0-s3"]
    A -. shared weights .-> R["Scout<br/>Read beacon"]
    A -. shared weights .-> E["Explorer<br/>Choose dock"]
    A -. shared weights .-> C["Carrier<br/>Score allowed moves"]
    R -->|bearing| E
    E -->|dispatch| P["Fixed route controller<br/>Survey, gate and blocked cells"]
    P -->|allowed moves| C
    C -->|move| O["Simulator<br/>Update pose and gate observations"]
    O -->|next observation| P
    O --> F{"Correct dock before deadline?"}
    F --> G["Grid<br/>Docking proxy"]
    F --> N["Gazebo and Isaac Sim<br/>Verify pickup, release and settlement"]
```

The shared decision is a small one. For example, on grid mission `delivery-155401`, the target was AMBER. The original model dispatched JADE. The trained model dispatched AMBER and delivered. This comparison holds the map, start, deadline, controller and action selection fixed.

## How we trained the team

**Start with the radio.** A first short run saw only 512 of the 3,670 demonstrations. Reconstructing the sampler showed that 433 came from the carrier. Long routes naturally produce more training examples than a single radio exchange. The most frequent role was dominating the batch.

We balanced 12 role-and-action classes. Each epoch drew 815 examples per class, or 9,780 exposures, while retaining every distinct demonstration. We used Halo's supervised trainer to teach the tokens where legal commands diverge. At the selected second epoch, step 612, the scout answered 32/32 development bearings correctly and the explorer answered 126/128 dock questions correctly. Yet the team delivered only 16/32 development crates. Good individual radio scores still left a sequence of navigation decisions to solve.

**Teach recovery.** We started from that shared checkpoint and collected one DAgger round on 256 fresh training layouts. An expert and the warm policy each had a 50% chance of controlling a turn. At visited states we labeled every equally short legal first move and gave extra weight to disagreements. The selected run visited 2,728 carrier states and disagreed with the expert on 844. We retained the original demonstrations and ran one aggregate epoch of Halo decision-token SFT, with LoRA rank 32, alpha 64, effective batch 32 and learning rate 0.00003.

**Choose on development data.** The selected checkpoint, C-F0-s3, completed 207/256 selection missions and 29/32 final development missions with a revisit guard. In the separate matched comparison on fresh development layouts, step-level RL completed 986/1,152 missions versus 1,022/1,152 for additional DAgger. We retained the supervised checkpoint. No joint multi-agent RL update contributed to the reported result.

## What the simulator changed

On one failed development route, moving north reduced the Manhattan distance from five cells to four, but increased the traversable distance from 11 moves to 12. The revisit guard could then prevent the carrier from undoing the mistake. We changed the controller to compute distances on the observed traversable map and allow progress toward the explorer's chosen dock. The model ranks the remaining moves. The controller can backtrack or fall back to exploration when necessary.

On 12 fresh matched development layouts, this change cut moves away from the destination from 19 to zero in Gazebo and from 20 to zero in Isaac Sim. Isaac deliveries went from 10 to 12. Gazebo stayed at nine. That discrepancy exposed a second problem.

All three Gazebo misses reached IVORY on time. On six instrumented repeats the simulator confirmed joint removal and the lift probe separated the crate every time. The latch topic still said attached in two runs. We changed verification to inspect the physical joint and crate pose. The next fresh confirmation panel delivered 12/12 in each engine. We then locked the controller and scoring.

## Held-out results

| Environment | Original Qwen | Shared adapter | Gained | Lost |
|---|---:|---:|---:|---:|
| Grid | 6/24 | 23/24 | 18 | 1 |
| Gazebo | 7/24 | 24/24 | 17 | 0 |
| Isaac Sim | 6/24 | 23/24 | 17 | 0 |
| All missions | 19/72 | 70/72 | 52 | 1 |

A gain means only the trained system delivered on that layout. A loss means only the original delivered. The two native engines together recorded **47/48** trained deliveries versus **13/48** for original Qwen. The grid uses a docking proxy. Each engine has a separate roster, and both systems faced identical missions within each roster. Every native roster included 12 closed gates and six missions per dock.

A native success required lifting the crate more than 0.15 m, removing the attachment at the authorized receiver before the deadline, placing the payload within 0.13 m horizontally, and recording settlement by the deadline. The team acted on live observations. The scorer retained wrong destinations as failures even when the carrier navigated correctly.

The trained team's other miss was grid mission `delivery-155416`, where the explorer dispatched IVORY instead of JADE. Both remaining misses involve wrong dispatches. Two examples are too few to establish that joint RL is the right remedy.

## Scope of the claim

This is a paired comparison of the complete system with and without the adapter. The deterministic route controller assisted both systems. We cannot assign the whole gain to the carrier, claim unaided navigation, or infer real-world reliability. The original-model comparison ran after the trained results were known. The three environments are distinct evaluation populations, not three independent training repeats.

Two Gazebo attempts stalled before any scored decision and were retried on the registered missions. Four post-score lift probes for original Qwen were interrupted, and two supplemental scan records were missing. The scored in-mission evidence was retained. The comparison includes every scheduled mission.

## Reproduction and provenance

The base model is [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). The shared adapter SHA-256 is `b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b`. The training and evaluation data for this result are our procedural delivery layouts, role-local observations, expert actions and recovery traces. The separate Collapse benchmark did not supply these training examples.

From the project root, run `python competition/verify_swarm.py` to verify the two result files against the archived comparison and recompute the table. This is an evidence audit. A fresh model and physics run additionally requires the pinned model, adapter and simulator environments. The Halo training implementations are in `swarm_telepathy/delivery_warmstart.py` and `swarm_telepathy/delivery_dagger_sft.py`. The frozen controller is in `swarm_telepathy/native_carrier.py`.

To inspect the paired missions, open `swarm_telepathy/results/native-development-f01273d7` and run the following commands there.

```bash
python restore.py blind-cf0s3 restored
python restore.py blind-original-qwen restored
```

Open `restored/blind-original-qwen/comparison.html` to inspect the successful and failed traces side by side. The original and trained result files, roster registrations, version locks and training receipts are retained alongside the experiment reports.

## Platforms used

We used [White Circle Halo](https://github.com/whitecircle/halo) for supervised post-training, [Hugging Face](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for the base model and tokenizer, and Modal H200 compute for training and development comparisons. The v5 comparison alone recorded 30.81 H200-hours across 153 successful stages, including alternatives that did not ship. We ran the native physics checks locally with Gazebo Sim 10.7.0 and NVIDIA Isaac Sim 4.5.0-rc.36. Codex assisted with implementation, debugging, evaluation and documentation.

[Lovable project](https://amber-stillness-studio.lovable.app) · [Interactive replay library](space/index.html)

For the related Collapse stress test, OpenRouter handled radio generation, independent checks and hosted baselines, including OpenAI GPT-OSS 120B. The cumulative hosted spend was $9.14. These separate evaluations did not train C-F0-s3. White Circle Halo provided our training framework. We have no verified separate White Circle reward API run.

[Adapter](https://huggingface.co/wolfeiq/swarm-telepathy-cf0s3) · [Data](https://huggingface.co/datasets/wolfeiq/swarm-telepathy-data) · [Gazebo test](https://huggingface.co/datasets/wolfeiq/swarm-telepathy-data/blob/main/evaluation/gazebo.jsonl) · [Isaac Sim test](https://huggingface.co/datasets/wolfeiq/swarm-telepathy-data/blob/main/evaluation/isaac.jsonl) · [X post](https://x.com/the13olympian/status/2132383112630046743?s=46)
