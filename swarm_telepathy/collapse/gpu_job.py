"""Run Collapse B3 and B4 entirely on the local CUDA machine.

Use --check for a hardware and checkpoint audit. No fitting or scoring before a
complete roster seal and its corresponding CPU decision receipt.
"""

import argparse
import gc
import hashlib
import json
import os
import time

from .a2 import panels
from .a3 import LOCAL, SEAL
from .a3.seal import require_seal
from .common import CACHE, P, snapshot
from .common import LOCAL as BASE_CACHE
from .seal import sha

ADAPTER = BASE_CACHE.parent / "native-dev" / "checkpoints" / "C-F0-s3"
WEIGHTS = {
    "model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
    "pytorch_model.bin": "691d48a2800b926a19e3051def466fc2cca4f59a15e42ce4a0cf7f1b380b5e33",
    "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
    "adapter_model.safetensors": P["freeze"]["adapter"],
}


def verify_files(encoder_repo, encoder_rev):
    qwen = snapshot(P["freeze"]["base"], P["freeze"]["revision"])
    encoder = snapshot(encoder_repo, encoder_rev)
    required = [
        encoder / "config.json",
        encoder / "tokenizer_config.json",
        ADAPTER / "adapter_config.json",
        *(
            qwen / name
            for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json")
        ),
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    for name, expected in WEIGHTS.items():
        folder = (
            ADAPTER if name.startswith("adapter") else encoder if name in {"pytorch_model.bin", "spm.model"} else qwen
        )
        with (folder / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Local checkpoint mismatch: {name}")
    return dict(WEIGHTS)


def inputs(seal_sha):
    if not SEAL.is_file():
        raise RuntimeError("Collapse is unsealed. No fitting or evaluation allowed.")
    seal = require_seal(seal_sha)
    folder = LOCAL / "decisions"
    receipt = json.loads((folder / "digest.json").read_bytes())
    expected = {f"{s}/{n}" for s, n in panels() if s in ("train", "validation")}
    if receipt["seal"] != seal_sha or set(receipt["files"]) != expected:
        raise ValueError("Invalid training and validation receipt")
    for name, value in receipt["files"].items():
        if sha(folder / (name + ".jsonl.gz")) != value:
            raise ValueError("Decision cache mismatch")
    return seal, folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify local CUDA and files only")
    mode.add_argument("--seal", help="Committed SHA-256 of the completed roster")
    args = parser.parse_args()
    if args.seal is not None:
        seal, folder = inputs(args.seal)
    os.environ.update(
        HF_HOME=str(CACHE),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="0",
    )
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    from .encoder import REPO, REV, fit_three  # noqa: PLC0415
    from .frozen import qwen  # noqa: PLC0415

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Local NVIDIA CUDA with BF16 support is required")
    x = torch.eye(16, device="cuda", dtype=torch.bfloat16)
    if not torch.equal(x @ x, x):
        raise RuntimeError("CUDA BF16 check failed")
    info = {
        "backend": "local",
        "device": torch.cuda.get_device_name(0),
        "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "seal": args.seal,
    }
    print(json.dumps(info), flush=True)  # noqa: T201
    info["verified_weights"] = verify_files(REPO, REV)
    if args.check:
        print("Checkpoint checks passed. Check only, no evaluation. Seal present:", SEAL.is_file())  # noqa: T201
        return
    dest = LOCAL / "gpu" / args.seal
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()

    def progress(label):
        elapsed = round(time.monotonic() - start, 3)
        print("Local GPU", label, elapsed, flush=True)  # noqa: T201
        with (dest / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**info, "step": label, "elapsed": elapsed}) + "\n")

    progress("verified")
    fit_three(seal, folder, dest, progress)
    gc.collect()
    torch.cuda.empty_cache()
    qwen(seal, ADAPTER, dest, progress)
    progress("complete")


if __name__ == "__main__":
    main()
