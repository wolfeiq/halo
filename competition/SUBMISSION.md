# Swarm Telepathy

Team lead: @wolfeiq  
Track: `ft-hf` · Model: `Qwen/Qwen3-4B-Instruct-2507`  
Branch of the public fork that holds the final code: `codex/swarm-telepathy-gates1-3`  
Best-use selections: `openrouter`, `lovable`, `white-circle`, `modal`

## What changed

We trained a shared scout, explorer and carrier adapter with Halo supervised fine-tuning and DAgger. The scout communicates a bearing, the explorer selects a dock and the carrier ranks moves allowed by a fixed route controller. Both teams used identical prompts, routing and scoring.

## Result

Original Qwen delivered 19/72 held-out missions. The C-F0-s3 team delivered 70/72, a gain of 70.8 percentage points. Gazebo and Isaac Sim together recorded 13/48 versus 47/48. The grid uses a proxy. The native scorer requires physical pickup, authorized release and settlement by the deadline.

## Reproduction and limits

Run `python competition/verify_swarm.py` from the root to recompute the comparison from both result files. This audits recorded runs. The distinct environments do not constitute independent training repeats. The evaluation uses route assistance. The baseline ran after the trained evaluation. No real-world deployment was tested.

[Writeup and diagram](WRITEUP.md) · [Lovable](https://amber-stillness-studio.lovable.app) · [144 replays](space/index.html)

## What it builds on

[Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [White Circle Halo](https://github.com/whitecircle/halo).

## Acknowledgment

- Rules read and accepted by: @wolfeiq, 2026-12-05

[Adapter](https://huggingface.co/wolfeiq/swarm-telepathy-cf0s3) · [Data](https://huggingface.co/datasets/wolfeiq/swarm-telepathy-data) · [Gazebo test](https://huggingface.co/datasets/wolfeiq/swarm-telepathy-data/blob/main/evaluation/gazebo.jsonl) · [Isaac Sim test](https://huggingface.co/datasets/wolfeiq/swarm-telepathy-data/blob/main/evaluation/isaac.jsonl) · [X post](https://x.com/the13olympian/status/2132383112630046743?s=46)
