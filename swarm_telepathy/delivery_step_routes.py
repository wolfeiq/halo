"""Sample free route text around one unmasked MOVE drawn from its exact optimizer prefix."""

import re
from collections import defaultdict

import torch
from transformers import GenerationConfig

from .delivery_env import MOVES
from .delivery_policy import PreparedMenu
from .delivery_route_policy import ROUTE_TOKEN_LIMIT
from .delivery_step_rollout import MoveSample

_MOVE_FIELD = re.compile(r"ROUTE: [NESW](?: [NESW])*\nMOVE:( ?)")


class _AtMoveField:
    def __init__(self, tokenizer, width):
        self.tokenizer = tokenizer
        self.width = width
        self.lengths = {}

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.width :], clean_up_tokenization_spaces=False)
        matched = [_MOVE_FIELD.fullmatch(t) is not None for t in texts]
        for i, done in enumerate(matched):
            if done and i not in self.lengths:
                self.lengths[i] = input_ids.shape[1] - self.width
        return torch.tensor(matched, device=input_ids.device)


def _sample_text(model, tokenizer, prefixes, limit, stop_at_move):
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    width = max(map(len, prefixes))
    ids = torch.tensor([[pad] * (width - len(p)) + list(p) for p in prefixes], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prefixes], device=model.device)
    settings = GenerationConfig(
        do_sample=True,
        num_beams=1,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        use_cache=True,
        max_new_tokens=limit,
        eos_token_id=eos,
        pad_token_id=pad,
    )
    stops = [_AtMoveField(tokenizer, width)] if stop_at_move else []
    output = model.generate(input_ids=ids, attention_mask=mask, generation_config=settings, stopping_criteria=stops)
    sequences = output[:, width:].tolist()
    if stops:
        for i, size in stops[0].lengths.items():
            sequences[i] = sequences[i][:size]
    return sequences


def _decode(tokenizer, values):
    return tokenizer.decode(values, clean_up_tokenization_spaces=False)


@torch.no_grad()
def sample_route_moves(policy, observations):
    tokenizer = policy.tokenizer
    prompts = [
        tuple(
            tokenizer.apply_chat_template(o["messages"], tokenize=True, add_generation_prompt=True, return_dict=False)
        )
        for o in observations
    ]
    sequences = _sample_text(policy.model, tokenizer, prompts, ROUTE_TOKEN_LIMIT, True)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    results = [None] * len(prompts)
    by_limit = defaultdict(list)
    choices = {}
    for i, (prompt, seq) in enumerate(zip(prompts, sequences, strict=True)):
        if eos in seq:
            seq = seq[: seq.index(eos)]
        prefix = _decode(tokenizer, seq)
        field = _MOVE_FIELD.fullmatch(prefix)
        remaining = ROUTE_TOKEN_LIMIT - len(seq) - 1
        if not field or remaining < 1:
            results[i] = MoveSample("INVALID_ROUTE", None, (), prefix)
            continue
        lead = "" if field.group(1) else " "
        if lead not in choices:
            tokens = [tokenizer.encode(lead + m, add_special_tokens=False) for m in MOVES]
            if any(
                len(ids) != 1 or _decode(tokenizer, ids) != lead + move
                for ids, move in zip(tokens, MOVES, strict=True)
            ):
                raise ValueError("The four raw MOVE choices must each occupy exactly one lossless token")
            choices[lead] = tuple((ids[0], eos) for ids in tokens)
        menu = PreparedMenu(MOVES, prompt + tuple(seq), choices[lead], pad)
        by_limit[remaining].append((i, prompt, seq, menu, lead))
    for remaining, items in by_limit.items():
        laws = policy.laws([row[3] for row in items])
        samples = [
            policy.sample_move(menu, law.cpu(), 1)[0] for (_, _, _, menu, _), law in zip(items, laws, strict=True)
        ]
        prefixes = []
        for (_, _, _, menu, _), move in zip(items, samples, strict=True):
            token = menu.tokens[menu.actions.index(move.action)][0]
            prefixes.append(menu.prompt + (token,))
        policy.check_time()
        tails = _sample_text(policy.model, tokenizer, prefixes, remaining, False)
        for (i, prompt, seq, _, lead), move, tail, prefix in zip(items, samples, tails, prefixes, strict=True):
            terminated = eos in tail
            if terminated:
                tail = tail[: tail.index(eos)]
            reply = _decode(tokenizer, list(prefix[len(prompt) :]) + tail)
            expected = _decode(tokenizer, seq) + lead + move.action
            if terminated and reply in (expected, expected + "\n"):
                move.reply = reply
                move.route_prefix_tokens = tuple(seq)
                results[i] = move
            else:
                results[i] = MoveSample("INVALID_ROUTE", None, (), reply)
    return results
