"""Pack checksummed stage receipts and traces without duplicating optimizer or model tensors."""

import gzip
import hashlib
import io
import json
import tarfile


def export(root, label):
    dest = root / "export"
    dest.mkdir(exist_ok=True)
    file = dest / (label + ".tar.gz")
    paths = []
    for group in root.iterdir():
        if label == "training" and (
            group.name.startswith(("X+-s", "N-s")) or group.name == "controls" or group.name == "aux-receipts"
        ):
            paths.extend(
                p
                for p in group.rglob("*")
                if p.is_file() and not p.name.endswith((".bin", ".pt", ".pth", ".safetensors"))
            )
        if label == "blind" and group.name in ("blind-grid", "aux-receipts"):
            paths.extend(p for p in group.rglob("*") if p.is_file())

    def include(p):
        name = p.name
        if name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            return False
        return name.endswith((".json", ".jsonl", ".jsonl.gz", ".md", ".yaml", ".log"))

    if label == "training":
        paths.extend((root.parent / "open").glob("*.jsonl"))
    paths = sorted(p for p in paths if include(p))
    if not paths:
        raise ValueError(f"No {label} evidence")
    manifest = {}
    temp = file.with_suffix(".partial")
    with (
        temp.open("wb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=5, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as t,
    ):
        for p in paths:
            n = p.relative_to(root if p.is_relative_to(root) else root.parent).as_posix()
            data = p.read_bytes()
            manifest[n] = hashlib.sha256(data).hexdigest()
            info = tarfile.TarInfo(n)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        body = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        info = tarfile.TarInfo("files.sha256.json")
        info.size = len(body)
        t.addfile(info, io.BytesIO(body))
    temp.replace(file)
    with file.open("rb") as src:
        sha = hashlib.file_digest(src, "sha256").hexdigest()
    return {"archive": file.name, "bytes": file.stat().st_size, "files": len(manifest), "sha256": sha}
