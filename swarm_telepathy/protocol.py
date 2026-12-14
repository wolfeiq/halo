"""Distill a local neural scout and test readable edits to its learned radio codes."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import EVAL_SEEDS, TRAIN_SEED
from .latent import N_CODES, LatentTeam, examples, measure_codes

MEANINGS = (
    "Scout reports no fresh, verified survivor on an accessible route.",
    "Scout reports a verified priority-1 survivor on an accessible route.",
    "Scout reports a verified priority-2 survivor on an accessible route.",
    "Scout reports a verified priority-3 survivor on an accessible route.",
)


@torch.no_grad()
def fit_translator(teacher, observations, priorities):
    symbols = teacher.encoder(observations).argmax(dim=-1).flatten()
    counts = torch.bincount(symbols * 4 + priorities.flatten(), minlength=N_CODES * 4)
    counts = counts.reshape(N_CODES, 4)
    words = torch.eye(N_CODES, device=observations.device)
    receiver_meanings = teacher.decoder(words).argmax(dim=-1)
    table = []
    for symbol, row in enumerate(counts.tolist()):
        priority = int(receiver_meanings[symbol])
        samples = sum(row)
        table.append(
            {
                "byte": symbol,
                "label": MEANINGS[priority] if samples else "Uncalibrated packet.",
                "priority": priority if samples else None,
                "calibration_samples": samples,
                "meaning_precision": row[priority] / samples if samples else None,
            }
        )

    edits = {}
    for priority in range(len(MEANINGS)):
        candidates = [row for row in table if row["priority"] == priority and row["meaning_precision"] > 0]
        if candidates:
            best = max(candidates, key=lambda row: (row["meaning_precision"], row["calibration_samples"]))
            edits[priority] = bytes([best["byte"]])
    return table, edits


def distill_scout(teacher, observations, steps):
    with torch.no_grad():
        target = teacher.encoder(observations).argmax(dim=-1)
    student = nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, N_CODES))
    student.to(observations.device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.004)
    for _ in range(steps):
        indexes = torch.randint(observations.shape[0], (192,), device=observations.device)
        logits = student(observations[indexes])
        loss = F.cross_entropy(logits.flatten(0, 1), target[indexes].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return student.eval()


@torch.no_grad()
def measure_fleets(teacher, student, edit, device, n):
    for split in ("heldout", "fresh"):
        for seed in EVAL_SEEDS:
            batch = examples(split, seed, n, device, loss=0.5)
            observations = batch[0]
            teacher_ids = teacher.encoder(observations).argmax(dim=-1)
            student_ids = student(observations).argmax(dim=-1)
            # Rotate which scout keeps the teacher encoder within the mixed fleet.
            slot = torch.arange(n, device=device).unsqueeze(1) % 3
            keep_teacher = torch.arange(3, device=device) == slot
            fleets = {
                "all_teacher": teacher_ids,
                "mixed_two_students": torch.where(keep_teacher, teacher_ids, student_ids),
                "all_student": student_ids,
            }
            edit_code = F.one_hot(torch.tensor(edit[0], device=device), N_CODES)
            for name, ids in fleets.items():
                codes = F.one_hot(ids, N_CODES).to(observations.dtype)
                yield {
                    "split": split,
                    "seed": seed,
                    "fleet": name,
                    "teacher_code_agreement": (ids == teacher_ids).float().mean().item(),
                    **measure_codes(teacher.decoder, codes, batch, edit_code),
                }


def describe_packet(metrics, wire):
    payload = bytes.fromhex(wire)
    if len(payload) != 1 or payload[0] >= N_CODES:
        raise ValueError("Expected one protocol byte from 00 to 04")
    row = metrics["operator_translations"][payload[0]]
    meaning = row["label"]
    precision = row["meaning_precision"]
    return f"{wire}: {meaning}" if precision is None else (f"{wire}: {meaning} Calibration precision {precision:.1%}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path)
    source.add_argument("--read-packet", metavar="HEX")
    parser.add_argument("--edit-priority", type=int, choices=range(4))
    parser.add_argument("--out", type=Path, default=Path("outputs/learned-protocol"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--scenes", type=int, default=4096)
    parser.add_argument("--eval-scenes", type=int, default=256)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.read_packet is not None:
        metrics = json.loads((args.out / "metrics.json").read_text(encoding="utf-8"))
        try:
            print(describe_packet(metrics, args.read_packet))  # noqa: T201
            if args.edit_priority is not None:
                replacement = metrics["operator_edits"].get(str(args.edit_priority))
                if replacement is None:
                    parser.error("Calibration did not find a code for that edit")
                print(f"Edited packet {describe_packet(metrics, replacement)}")  # noqa: T201
        except ValueError as exc:
            parser.error(str(exc))
        return
    if args.edit_priority is not None:
        parser.error("--edit-priority requires --read-packet")
    if min(args.steps, args.scenes, args.eval_scenes) < 1:
        parser.error("steps and scene counts must be positive")

    torch.manual_seed(TRAIN_SEED + 200)
    torch.set_num_threads(2)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    teacher = LatentTeam().to(device)
    teacher.load_state_dict(torch.load(args.teacher, map_location=device, weights_only=True))
    teacher.eval()
    observations = examples("train", TRAIN_SEED + 200, args.scenes, device)[0]
    student = distill_scout(teacher, observations, args.steps)
    calibration, _, priority, _, _ = examples("train", TRAIN_SEED + 100, 768, device)
    table, edits = fit_translator(teacher, calibration, priority)
    if 3 not in edits:
        raise ValueError("Calibration did not find a received code that supports a priority-3 edit")

    metrics = {
        "device": str(device),
        "student_training_steps": args.steps,
        "train_scenes": args.scenes,
        "teacher_scout_parameters": sum(value.numel() for value in teacher.encoder.parameters()),
        "student_scout_parameters": sum(value.numel() for value in student.parameters()),
        "bytes_per_code": 1,
        "operator_translations": table,
        "operator_edits": {priority: packet.hex() for priority, packet in edits.items()},
        "results": list(measure_fleets(teacher, student, edits[3], device, args.eval_scenes)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(student.state_dict(), args.out / "student.pt")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
