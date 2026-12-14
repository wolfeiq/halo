"""B3 DeBERTa cross-encoder. Full candidate sets during selection and testing."""

import gc
import json
import math
import os
import random
import time
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from .a2 import panels
from .common import P, rows, snapshot, write
from .seal import sha
from .tasks import command, option, prefix, rollout

REPO = "microsoft/deberta-v3-base"
REV = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(REPO, revision=REV, local_files_only=True)
        assert self.backbone.config._commit_hash == REV
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.head = nn.Linear(self.backbone.config.hidden_size, 10)

    def forward(self, tokens, mask):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            rep = self.backbone(input_ids=tokens, attention_mask=mask).last_hidden_state[:, 0]
            logits = self.head(rep)
        return logits.float()


class Pairs:
    def __init__(self):
        # Use the pinned SentencePiece vocabulary directly, including byte fallback.
        self.tok = AutoTokenizer.from_pretrained(snapshot(REPO, REV), use_fast=False, local_files_only=True)
        self.encode = lru_cache(maxsize=100000)(self._encode)

    def _encode(self, text):
        # Keep the tokenized oracle states compact on a 16 GiB laptop.
        return np.asarray(self.tok.encode(text, add_special_tokens=False, verbose=False), dtype=np.int32)

    def state(self, p, opts):
        a = self.encode(p)
        return [(a, self.encode(c)) for c in opts]

    def tensors(self, pairs):
        tok = self.tok

        def combine(a, b):
            free = 509 - len(b)
            if len(a) > free:
                a = np.concatenate((a[:144], a[-(free - 144) :]))
            return [tok.cls_token_id, *a, tok.sep_token_id, *b, tok.sep_token_id]

        texts = [combine(a, b) for a, b in pairs]
        width = ((max(map(len, texts)) + 7) // 8) * 8
        arr = np.full((len(texts), width), tok.pad_token_id, dtype=np.int64)
        for i, seq in enumerate(texts):
            arr[i, : len(seq)] = seq
        x = torch.from_numpy(arr).to("cuda")
        return x, x.ne(tok.pad_token_id).long()

    def data(self, folder, split):
        assert split in ("train", "validation")
        for part, name in panels():
            if part != split:
                continue
            for source, choices, ix, k, a, neg in rows(folder / split / (name + ".jsonl.gz")):
                if split == "train":
                    choices = [choices[j] for j in [ix, *neg]]
                    assert len(choices) == 4
                    ix = 0
                yield self.state(source, choices), (ix, k, a)


@torch.inference_mode()
def predict(net, pairs, groups):
    flat = [p for group in groups for p in group]
    cuts = np.cumsum([len(g) for g in groups])[:-1]
    chunks = []
    for i in range(0, len(flat), 8):
        chunks.append(net(*pairs.tensors(flat[i : i + 8])))
    data = torch.cat(chunks).cpu().numpy()
    result = []
    for chunk in np.split(data, cuts):
        i = int(chunk[:, 0].argmax())
        choice = chunk[i]
        result.append((i, int(choice[1:6].argmax()), int(choice[6:].argmax())))
    return result


def validate(net, pairs, items):
    net.eval()
    correct = np.zeros(3)
    for i in range(0, len(items), 64):
        groups, labels = zip(*items[i : i + 64], strict=True)
        predictions = predict(net, pairs, groups)
        correct += (np.array(predictions) == np.array(labels)).sum(axis=0)
    net.train()
    return (correct / len(items)).tolist()


def objective(logits, y):
    matrix = logits.view(-1, 4, 10)
    return (
        F.cross_entropy(matrix[:, :, 0], y[:, 0])
        + F.cross_entropy(matrix[:, 0, 1:6], y[:, 1])
        + F.cross_entropy(matrix[:, 0, 6:], y[:, 2])
    )


def fit(seed, pairs, train, validation, folder, progress):
    set_seed(seed)
    rand = random.Random(seed)
    net = Classifier().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-5, fused=True)
    n = math.ceil(len(train) / 32)
    schedule = get_linear_schedule_with_warmup(opt, math.ceil(0.06 * 2 * n), 2 * n)
    best = -1.0
    records = []
    path = folder / f"encoder-{seed}.safetensors"
    from safetensors.torch import load_model, save_model  # noqa: PLC0415

    selected = folder / f"selected-{seed}.json"
    if selected.exists():
        if sha(path) != json.loads(selected.read_bytes())["sha256"]:
            raise RuntimeError("Checkpoint changed")
        load_model(net, str(path))
        return net.eval()
    resume = folder / "training-resume.pt"
    completed = 0
    micro = int(os.getenv("COLLAPSE_MICRO", "4"))
    if resume.exists():
        restored = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if restored["seed"] == seed:
            net.load_state_dict(restored["model"])
            opt.load_state_dict(restored["optimizer"])
            schedule.load_state_dict(restored["schedule"])
            completed = restored["completed"]
            records = restored["records"]
            best = restored["best"]
            torch.set_rng_state(restored["cpu"])
            torch.cuda.set_rng_state(restored["cuda"])
            progress(f"Resuming {seed} step {completed}")
        del restored
    net.train()
    started = time.monotonic()
    for epoch in range(2):
        order = list(range(len(train)))
        rand.shuffle(order)
        for step in range(1, n + 1):
            if epoch * n + step <= completed:
                continue
            ids = order[(step - 1) * 32 : step * 32]
            opt.zero_grad(set_to_none=True)
            # Keep each decision's four candidates together; accumulate to 32 decisions.
            for start in range(0, len(ids), micro):
                group = [train[i] for i in ids[start : start + micro]]
                out = net(*pairs.tensors([p for ps, _ in group for p in ps]))
                loss = objective(out, torch.tensor([labels for _, labels in group], device="cuda"))
                (loss * (len(group) / len(ids))).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step % 25 == 0 or step in (1, 10):
                print("B3", seed, epoch, step, n, "seconds", round(time.monotonic() - started, 1), flush=True)  # noqa: T201
            if step in (math.ceil(n / 2), n):
                scores = validate(net, pairs, validation)
                macro = sum(scores) / 3
                if macro > best:
                    best = macro
                    save_model(net, str(path))
                records.append({"step": epoch * n + step, "target_kit_action": scores, "macro": macro})
                (folder / f"validation-{seed}.json").write_text(json.dumps(records, indent=2) + "\n")
                progress(f"DeBERTa {seed} step {epoch * n + step} validated")
            if step % 250 == 0 or step in (math.ceil(n / 2), n):
                tmp = resume.with_suffix(".partial")
                torch.save(
                    {
                        "seed": seed,
                        "model": net.state_dict(),
                        "optimizer": opt.state_dict(),
                        "schedule": schedule.state_dict(),
                        "completed": epoch * n + step,
                        "records": records,
                        "best": best,
                        "cpu": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(),
                    },
                    tmp,
                )
                tmp.replace(resume)
    load_model(net, str(path))
    write(
        folder / f"selected-{seed}.json",
        {
            "seed": seed,
            "model": REPO,
            "revision": REV,
            "file": path.name,
            "sha256": sha(path),
            "selected": next(record for record in records if record["macro"] == best),
        },
    )
    return net.eval()


def fit_three(seal, folder, dest, progress):
    pairs = Pairs()
    train = list(pairs.data(folder, "train"))
    validation = list(pairs.data(folder, "validation"))
    progress(f"Tokenized {len(train)} train and {len(validation)} validation decisions")
    for seed in P["seeds"]["training"]:
        model = fit(seed, pairs, train, validation, dest, progress)

        def policy(views, net=model):
            inputs = [pairs.state(prefix(v), list(map(option, v["candidates"]))) for v in views]
            return [command(*action) for action in predict(net, pairs, inputs)]

        rollout(seal, f"B3-{seed}", policy)
        progress(f"DeBERTa {seed} evaluated")
        del policy, model
        gc.collect()
        torch.cuda.empty_cache()
