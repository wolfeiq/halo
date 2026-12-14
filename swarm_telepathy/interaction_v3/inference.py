"""Frozen BF16 inference. The four registered radio paths branch only at token zero."""

import json
import os
import sqlite3
from contextlib import nullcontext
from hashlib import file_digest, sha256
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from swarm_telepathy.delivery_env import COMPASS, STATIONS

from .common import CACHE, PROTOCOL, REPO, key

MENUS = {"scout": COMPASS, "explorer": STATIONS, "carrier": tuple("NESW")}


class Runtime:
    def __init__(self):
        folder = REPO / ".cache/recovery-controls-v2/policy"
        identity = json.loads((folder / "grid-policy-identity.json").read_bytes())["policy_identity"]
        base = Path(
            os.environ.get(
                "SWARM_BASE",
                str(Path.home() / "Documents/swarm-native-dev-f01273d7/policy/base" / identity["revision"]),
            )
        )
        adapter = REPO / ".cache/native-dev/checkpoints/C-F0-s3"
        assert identity["adapters"]["shared"]["adapter_model.safetensors"] == PROTOCOL["model"]["adapter"]
        for directory, hashes in [
            (base, {**identity["base_files"], "config.json": identity["base_config_sha256"]}),
            (adapter, identity["adapters"]["shared"]),
        ]:
            for name, h in hashes.items():
                with (directory / name).open("rb") as f:
                    assert file_digest(f, "sha256").hexdigest() == h
        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        assert sha256(self.tok.get_chat_template().encode()).hexdigest() == identity["chat_template_sha256"]
        self.indices = {
            r: [self.tok.encode(x, add_special_tokens=False)[0] for x in menu] for r, menu in MENUS.items()
        }
        assert all(len(set(ids)) == 4 for ids in self.indices.values())
        torch.set_num_threads(4)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, device_map="cpu", attn_implementation="sdpa", local_files_only=True
        )
        self.model = (
            PeftModel.from_pretrained(model, str(adapter), adapter_name="shared", is_trainable=False)
            .eval()
            .requires_grad_(False)
        )
        self.decoder = model.model
        for module in (self.decoder.layers, self.decoder.rotary_emb, self.decoder.norm):
            module.to("cuda")
        self.head = {r: model.lm_head.weight[ids].to("cuda") for r, ids in self.indices.items()}
        self.db = sqlite3.connect(CACHE / "radio.sqlite")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, model TEXT, role TEXT, system TEXT, prompt TEXT, probabilities TEXT)"
        )
        self.cache = {row[0]: json.loads(row[1]) for row in self.db.execute("SELECT id, probabilities FROM calls")}
        self.db.execute("CREATE TABLE IF NOT EXISTS timing (model TEXT, role TEXT, n INT, seconds REAL)")
        self.batch = int(os.environ.get("SWARM_RADIO_BATCH", "8"))
        self.device = torch.cuda.get_device_name()
        print("Verified weights, tokenizer, distinct first tokens", self.indices, self.device, flush=True)  # noqa: T201
        for row in json.loads((folder / "regression-turns.json").read_bytes()):
            if row["role"] in MENUS:
                sys, user = (m["content"] for m in row["messages"])
                prob = self.score("adapted", row["role"], [(sys, user)])[0]
                assert max(row["allowed_actions"], key=lambda a: prob[MENUS[row["role"]].index(a)]) == row["expected"]

    @torch.inference_mode()
    def score(self, model, role, texts):
        ids = [key(model, role, p) for p in texts]
        pending = {i: p for i, p in zip(ids, texts, strict=True) if i not in self.cache}
        if pending:
            prepared = []
            for ident, (system, user) in pending.items():
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prepared.append((ident, system, user, prompt))
            tokens = self.tok([x[3] for x in prepared], add_special_tokens=False)["input_ids"]
            items = sorted(zip(prepared, tokens, strict=True), key=lambda x: len(x[1]))
            start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            with self.model.disable_adapter() if model == "original" else nullcontext():
                for j in range(0, len(items), self.batch):
                    group = items[j : j + self.batch]
                    width = (max(len(t) for _, t in group) // 32 + 1) * 32
                    inputs = torch.tensor([[self.tok.pad_token_id] * (width - len(t)) + t for _, t in group])
                    mask = torch.tensor([[0] * (width - len(t)) + [1] * len(t) for _, t in group], device="cuda")
                    emb = self.decoder.embed_tokens(inputs).to("cuda")
                    start_event.record()
                    hidden = self.decoder(
                        inputs_embeds=emb,
                        attention_mask=mask,
                        position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                        use_cache=False,
                    ).last_hidden_state[:, -1, :]
                    scores = torch.nn.functional.linear(hidden, self.head[role]).float().softmax(-1)
                    end_event.record()
                    values = scores.tolist()
                    gpu_s = start_event.elapsed_time(end_event) / 1000
                    self.db.execute("INSERT INTO timing VALUES(?,?,?,?)", (model, role, len(group), gpu_s))
                    for ((ident, system, user, _), _), probs in zip(group, values, strict=True):
                        self.cache[ident] = probs
                        self.db.execute(
                            "INSERT INTO calls VALUES(?,?,?,?,?,?)",
                            (ident, model, role, system, user, json.dumps(probs)),
                        )
                    self.db.commit()
                    if getattr(self, "server", None):
                        server, self.server = self.server, None
                        try:
                            if model == "original":
                                self.model.base_model.enable_adapter_layers()
                            server.handle_request()
                        finally:
                            if model == "original":
                                self.model.base_model.disable_adapter_layers()
                            self.server = server
                    if j % (self.batch * 100) == 0 and len(items) > 500:
                        print(model, role, j, "/", len(items), "CUDA batch seconds", round(gpu_s, 3), flush=True)  # noqa: T201
        return [self.cache[i] for i in ids]


if __name__ == "__main__":
    Runtime()
