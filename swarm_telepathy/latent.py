"""Train a small learned discrete channel as a local experiment before Halo."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import simulator as sim
from .data import EVAL_SEEDS, TRAIN_SEED

N_CODES = 5


class LatentTeam(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 48), nn.GELU(), nn.Linear(48, N_CODES))
        self.decoder = nn.Sequential(nn.Linear(N_CODES, 32), nn.GELU(), nn.Linear(32, 4))

    def forward(self, inputs, radio, temperature=None):
        logits = self.encoder(inputs)
        if temperature is None:
            codes = F.one_hot(logits.argmax(dim=-1), N_CODES).to(inputs.dtype)
        else:
            codes = F.gumbel_softmax(logits, tau=temperature, hard=True, dim=-1)
        # A dropped packet reaches the decoder as an all-zero vector.
        decoded = self.decoder(radio * codes)
        return codes, decoded


def examples(split, seed, n, device, loss=None):
    observations, arrived, priorities, travel, labels = [], [], [], [], []
    for i in range(n):
        scene = sim.make_scene(split, seed, i, budget=6, loss=loss)
        order = sorted(scene.branches, key=lambda branch: branch.site)
        observations.append(
            [
                [
                    value
                    for reading in branch.readings
                    for value in (
                        reading.age / 6,
                        float(reading.clear),
                        float(reading.confirmed),
                        reading.priority / 3,
                    )
                ]
                for branch in order
            ]
        )
        delivered = [bool(sim.transmit(scene, branch, "code", (1, 2))[0]) for branch in order]
        arrived.append([[float(value)] for value in delivered])
        priorities.append([branch.priority for branch in order])
        travel.append([branch.travel for branch in order])
        labels.append([branch.priority if delivered[j] else 0 for j, branch in enumerate(order)])
    return tuple(torch.tensor(values, device=device) for values in (observations, arrived, priorities, travel, labels))


def choose(priorities, travel):
    utility = priorities * 16 - travel
    dispatch = utility.argmax(dim=-1) + 1
    return torch.where(priorities.amax(dim=-1) == 0, 0, dispatch)


def ratio(numerator, denominator):
    count = int(denominator.sum())
    return int((numerator & denominator).sum()) / count if count else None


@torch.no_grad()
def measure(model, batch, code_for_priority):
    observations, radio, _, _, _ = batch
    codes, _ = model(observations, radio)
    return measure_codes(model.decoder, codes, batch, code_for_priority[3])


@torch.no_grad()
def measure_codes(decoder, codes, batch, priority_three_code):
    observations, radio, priorities, travel, target = batch
    received_codes = codes * radio
    estimated = decoder(received_codes).argmax(dim=-1)
    predicted = choose(estimated, travel)
    expected = choose(target, travel)
    site = predicted.sub(1).clamp_min(0).unsqueeze(-1)
    grounded = (target.gather(1, site).squeeze(1) > 0) & (predicted > 0)
    report_opportunity = priorities.amax(dim=-1) > 0

    # Intervene on a received code when two branches have timely reports and the lower-ranked
    # branch is closer. A priority-3 edit can make that closer branch the warranted dispatch.
    masks = (target > 0) & (target < 3)
    old_site = (expected - 1).clamp_min(0).unsqueeze(-1)
    closer = travel < travel.gather(1, old_site)
    candidates = masks & closer & (expected.unsqueeze(1) > 0)
    edited_site = candidates.long().argmax(dim=-1)
    edited_codes = received_codes.clone()
    count = observations.shape[0]
    edited_codes[torch.arange(count, device=observations.device), edited_site] = priority_three_code.to(codes.dtype)
    edited = choose(decoder(edited_codes).argmax(dim=-1), travel)
    eligible = candidates.any(dim=-1)
    follows = (predicted == expected) & (edited == edited_site + 1)

    return {
        "scenarios": count,
        "timely_packet_decoding_accuracy": ratio(estimated == target, radio.squeeze(-1).bool()),
        "dispatch_accuracy": (predicted == expected).float().mean().item(),
        "rescue_rate": ratio(grounded, report_opportunity),
        "unsupported_dispatch_rate": ((predicted > 0) & ~grounded).float().mean().item(),
        "edit_pairs": int(eligible.sum()),
        "edit_following_rate": ratio(follows, eligible),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--scenes", type=int, default=4096)
    parser.add_argument("--alignment", type=float, default=0.4)
    parser.add_argument("--out", type=Path, default=Path("outputs/local_latent"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.steps, args.scenes) < 1:
        parser.error("steps and scenes must be positive")
    if args.alignment < 0:
        parser.error("--alignment must be nonnegative")
    torch.manual_seed(TRAIN_SEED)
    torch.set_num_threads(2)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    training = examples("train", TRAIN_SEED, args.scenes, device)
    model = LatentTeam().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(args.steps):
        selection = torch.randint(args.scenes, (192,), device=device)
        obs, radio, priority, _, target = [array[selection] for array in training]
        temperature = max(0.35, 1.4 - step / args.steps)
        _, decoded = model(obs, radio, temperature)
        loss = F.cross_entropy(decoded.flatten(0, 1), target.flatten(), reduction="none")
        # Missing packets are frequent and can dominate a small model's training signal.
        weights = 0.25 + 0.75 * radio.flatten()
        objective = (loss * weights).mean()
        if args.alignment:
            labels = F.one_hot(priority.flatten(), 4).to(obs.dtype)
            probabilities = model.encoder(obs).softmax(dim=-1).flatten(0, 1)
            prototypes = labels.T @ probabilities / labels.sum(dim=0).clamp_min(1).unsqueeze(-1)
            # Separate report meanings without assigning them code indices by hand.
            similarity = prototypes @ prototypes.T
            orthogonality = (similarity - torch.eye(4, device=device)).square().mean()
            objective = objective + args.alignment * orthogonality
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()

    # Name codes from a separate calibration draw of training-family observations.
    calibration = examples("train", TRAIN_SEED + 100, 768, device)
    with torch.no_grad():
        codes, _ = model(calibration[0], calibration[1])
        target = calibration[2].flatten()
        code = codes.argmax(dim=-1).flatten()
        counts = torch.bincount(code * 4 + target, minlength=N_CODES * 4).view(N_CODES, 4)
        code_for_priority = F.one_hot(counts.argmax(dim=0), N_CODES)
    metrics = {
        "device": str(device),
        "training_steps": args.steps,
        "train_scenes": args.scenes,
        "alignment_weight": args.alignment,
        "code_to_priority_counts": counts.tolist(),
        "seed_results": [
            {
                "split": split,
                "seed": seed,
                **measure(model, examples(split, seed, 256, device, loss=0.5), code_for_priority),
            }
            for split in ("heldout", "fresh")
            for seed in EVAL_SEEDS
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "prototype.pt")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
