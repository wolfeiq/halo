"""Frozen B4. Greedy next-token selection in a trie of legal JSON commands."""

import gc
import json
from functools import lru_cache

import torch
from accelerate import dispatch_model
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import P, snapshot, write
from .seal import sha
from .tasks import SYSTEM, prompt, rollout
from .world import go, question, text_action


class Greedy:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        tokenizer.padding_side = "left"
        if not tokenizer.pad_token:
            tokenizer.pad_token = tokenizer.eos_token
        self.tree = lru_cache(maxsize=40)(self._tree)

    def _tree(self, n):
        root = {}
        actions = [go(i, k) for i in range(1, n + 1) for k in "ABCDE"]
        actions.extend(question(w) for w in ("Amber", "Birch", "order", "hazard", "clearance"))
        actions.extend([text_action("wait"), text_action("reroute")])
        for a in actions:
            cursor = root
            tokens = self.tok.encode(json.dumps(a, separators=(",", ":")), add_special_tokens=False)
            for token in tokens:
                cursor = cursor.setdefault(token, {})
            cursor[None] = a
        return root

    @torch.inference_mode()
    def batch(self, pairs):
        strings = [s for s, n in pairs]
        cursors = [self.tree(n) for s, n in pairs]
        encoded = self.tok(strings, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        tokens = encoded.input_ids
        mask = encoded.attention_mask
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        cache = None
        for _ in range(48):
            outputs = self.model(
                input_ids=tokens,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = outputs.past_key_values
            if any(len(c) > 1 for c in cursors):
                allowed = [list(c) if None not in c else [self.tok.pad_token_id] for c in cursors]
                width = max(map(len, allowed))
                indices = torch.tensor([a + [a[0]] * (width - len(a)) for a in allowed], device="cuda")
                best = outputs.logits[:, -1, :].gather(1, indices).argmax(1, keepdim=True)
                values = indices.gather(1, best).flatten().tolist()
            else:
                values = [next(iter(c)) if None not in c else self.tok.pad_token_id for c in cursors]
            cursors = [c[v] if None not in c else c for c, v in zip(cursors, values, strict=True)]
            if all(None in c for c in cursors):
                return [c[None] for c in cursors]
            tokens = torch.tensor(values, device="cuda")[:, None]
            mask = torch.cat([mask, torch.ones_like(tokens)], dim=1)
            positions = positions[:, -1:] + 1
        raise RuntimeError("Command trie exceeded maximum length")

    def __call__(self, views):
        pairs = [
            (
                self.tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(v)}],
                    tokenize=False,
                    add_generation_prompt=True,
                ),
                len(v["candidates"]),
            )
            for v in views
        ]
        return [self.batch([pair])[0] for pair in pairs]


def verify_adapter(model, adapter):
    """Fail closed on dropped keys, new active LoRA options or modified weights."""
    config = json.loads((adapter / "adapter_config.json").read_bytes())
    loaded = model.peft_config["default"]
    for key, value in config.items():
        if key != "peft_version" and not hasattr(loaded, key) and value is not None and value is not False:
            raise ValueError(f"Unrecognized active carrier setting: {key}")
    for key in ("r", "lora_alpha", "lora_dropout", "use_rslora", "use_dora", "bias"):
        if getattr(loaded, key) != config[key]:
            raise ValueError(f"Carrier setting mismatch: {key}")
    if (
        set(loaded.target_modules) != set(config["target_modules"])
        or config["base_model_name_or_path"] != P["freeze"]["base"]
    ):
        raise ValueError("Carrier adapter target mismatch")
    expected = load_file(adapter / "adapter_model.safetensors", device="cpu")
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    if actual.keys() != expected.keys() or not expected:
        raise ValueError("Carrier adapter parameter names differ")
    for key, weight in expected.items():
        if not torch.equal(actual[key].detach().cpu(), weight.to(dtype=actual[key].dtype)):
            raise ValueError(f"Carrier weight mismatch: {key}")
    return len(expected)


def local_model(adapter=None):
    """Keep weights in BF16. Stage a contiguous group of blocks from system RAM."""
    frozen = P["freeze"]
    model = AutoModelForCausalLM.from_pretrained(
        frozen["base"],
        revision=frozen["revision"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    if model.config._commit_hash != frozen["revision"]:
        raise ValueError("Qwen revision mismatch")
    model.requires_grad_(False)
    wrapped = model
    if adapter is not None:
        wrapped = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=False, torch_device="cpu", local_files_only=True
        )
        verify_adapter(wrapped, adapter)
    if any(p.requires_grad for p in wrapped.parameters()):
        raise RuntimeError("B4 must be frozen")
    # Leave room for the KV cache, activations, transient blocks and Windows.
    free, _ = torch.cuda.mem_get_info()
    budget = free - 1800 * 1024**2
    blocks = model.model.layers
    sizes = [sum(p.numel() * p.element_size() for p in layer.parameters()) for layer in blocks]
    fixed = sum(p.numel() * p.element_size() for p in model.parameters()) - sum(sizes)
    if budget < fixed + max(sizes):
        raise RuntimeError("Insufficient free CUDA memory for frozen inference")
    mapping = {"model.embed_tokens": 0, "model.norm": 0, "model.rotary_emb": 0, "lm_head": 0}
    used = fixed
    for i, size in enumerate(sizes):
        resident = used + size <= budget
        mapping[f"model.layers.{i}"] = 0 if resident else "cpu"
        if resident:
            used += size
    dispatch_model(model, device_map=mapping, main_device=0, preload_module_classes=["Qwen3DecoderLayer"])
    return wrapped.eval(), mapping


def qwen(seal, adapter, dest, progress):
    frozen = P["freeze"]
    tok = AutoTokenizer.from_pretrained(snapshot(frozen["base"], frozen["revision"]), local_files_only=True)
    for arm, source in (("B4-base", None), ("B4-C-F0-s3", adapter)):
        model, mapping = local_model(source)
        write(
            dest / (arm + ".json"),
            {
                "repo": frozen["base"],
                "revision": frozen["revision"],
                "loaded": model.config._commit_hash,
                "adapter": sha(source / "adapter_model.safetensors") if source else None,
                "adapter_config": sha(source / "adapter_config.json") if source else None,
                "precision": "bf16",
                "mode": "greedy-legal",
                "batch_size": 1,
                "device_map": mapping,
            },
        )
        progress(arm + " frozen weights loaded")
        rollout(seal, arm, Greedy(model, tok))
        progress(arm + " complete")
        del model
        gc.collect()
        torch.cuda.empty_cache()
