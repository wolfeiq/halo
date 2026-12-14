"""Check the Gate 0 training renderer against Qwen3-4B-Instruct's generation prompt."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .data import read_rows
from .evaluate import BASE_MODEL, BASE_REVISION, TEMPLATE_KWARGS

CONFIG = Path(__file__).with_name("offline-grpo.yaml")


def verify_rows(rows, tokenizer, template):
    """Refuse prompt mismatches, clipping, or completions without the expected stop token."""
    prompt_limit = 0
    completion_limit = 0
    for row in rows:
        prompt = row["prompt"]
        training = tokenizer.apply_chat_template(prompt, chat_template=template, tokenize=False)
        generation = tokenizer.apply_chat_template(prompt, **TEMPLATE_KWARGS)
        if training != generation or not generation.endswith("<|im_start|>assistant\n"):
            raise ValueError(f"{row['id']}: training and generation prompts disagree")
        tokenize = tokenizer.encode
        prompt_ids = tokenize(training, add_special_tokens=False)
        prompt_limit = max(prompt_limit, len(prompt_ids))
        for completion in row["completions"]:
            full = tokenizer.apply_chat_template(prompt + completion, chat_template=template, tokenize=False)
            expected = training + completion[0]["content"] + "<|im_end|>"
            if full != expected:
                raise ValueError(f"{row['id']}: assistant action does not follow the generation prefix")
            # Halo Offline GRPO tokenizes the stored prompt and completion separately.
            completion_ids = tokenize(full[len(training) :], add_special_tokens=False)
            if (
                not completion_ids
                or completion_ids[-1] != tokenizer.eos_token_id
                or prompt_ids + completion_ids != tokenize(full, add_special_tokens=False)
            ):
                raise ValueError(f"{row['id']}: tokenization broke at the prompt/completion boundary")
            completion_limit = max(completion_limit, len(completion_ids))
    if not prompt_limit or not completion_limit:
        raise ValueError("No training prompts and completions to verify")
    return prompt_limit, completion_limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Keep verify_rows usable in a CPU check without Hugging Face dependencies.
    import yaml  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    recipe = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if (recipe["model_name_or_path"], recipe["model_revision"]) != (BASE_MODEL, BASE_REVISION):
        raise ValueError("The training recipe and scorer must use the same pinned Qwen checkpoint")
    if not recipe["force_chat_template"]:
        raise ValueError("Halo must replace Qwen's stock template during training")
    template_path = Path(recipe["chat_template"])
    # Resolve the pinned commit prefix to the immutable snapshot used for the tokenizer.
    config = Path(hf_hub_download(BASE_MODEL, "tokenizer_config.json", revision=BASE_REVISION))
    revision = config.parent.name
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=revision)
    rows = read_rows(args.data)
    template = template_path.read_text(encoding="utf-8")
    prompt_limit, completion_limit = verify_rows(rows, tokenizer, template)
    if prompt_limit > recipe["max_prompt_length"] or completion_limit > recipe["max_completion_length"]:
        raise ValueError(f"Training caps would clip prompt/completion: {prompt_limit}/{completion_limit}")
    report = {
        "model": BASE_MODEL,
        "revision": revision,
        "mode": "native_non_thinking",
        "training_template_sha256": sha256(template_path.read_bytes()).hexdigest(),
        "stock_template_sha256": sha256(tokenizer.chat_template.encode()).hexdigest(),
        "training_groups_checked": len(rows),
        "max_prompt_tokens": prompt_limit,
        "max_completion_tokens": completion_limit,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
