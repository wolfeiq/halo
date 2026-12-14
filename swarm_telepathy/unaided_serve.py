"""Serve fixed C-F0-s3 radio adapters and one separately identified carrier on loopback."""

import argparse
from contextlib import nullcontext
from http.server import HTTPServer
from pathlib import Path
from types import ModuleType

from .unaided_registration import checked, digest, read

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / ".cache/native-dev/blind-cf0s3-f01273d7/policy"
LOCK = REPO / "swarm_telepathy/results/native-development-f01273d7/blind-cf0s3/final-system-lock.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--carrier", required=True, help="shared, original, or a separately downloaded adapter directory"
    )
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--output", required=True, type=Path)
    p = parser.parse_args()
    p.output.mkdir(parents=True, exist_ok=False)
    lock = read(LOCK)
    src = checked(FROZEN / "serve.py", lock["sources"]["policy/serve.py"]).decode().replace("\r\n", "\n")
    model = ModuleType("frozen_inference")
    model.__file__ = str(FROZEN / "serve.py")
    carrier = "shared" if p.carrier == "shared" else "original" if p.carrier == "original" else "candidate"
    if carrier == "candidate":
        folder = Path(p.carrier)
        checked(folder / "adapter_model.safetensors", p.adapter_sha256)
        model.candidate_path = str(folder)
        line = "        self.model.eval().requires_grad_(False)"
        if src.count(line) != 1:
            raise ValueError("Frozen loader differs")
        src = src.replace(
            line, '        self.model.load_adapter(candidate_path,adapter_name="carrier",is_trainable=False)\n' + line
        )
    exec(compile(src, model.__file__, "exec"), model.__dict__)
    model.IDENTITY_PATH = FROZEN / "grid-policy-identity.json"
    model.ROOT = p.output
    runtime = model.Runtime(16)
    if carrier == "candidate":
        extra = {name: model.sha_file(folder / name) for name in ("adapter_model.safetensors", "adapter_config.json")}
        runtime.identity["adapters"]["carrier"] = extra
    mapping = {
        "scout": "shared",
        "explorer": "shared",
        "carrier": {"original": "original", "candidate": "carrier", "shared": "shared"}[carrier],
    }
    if carrier != "shared":
        runtime.identity["role_to_adapter"] = mapping
    runtime.digest = model.digest_json(runtime.identity)
    runtime.meta.update(
        identity=runtime.identity,
        policy_sha256=runtime.digest,
        adapter_by_role=mapping,
        source_loader_sha256=lock["sources"]["policy/serve.py"],
        executed_loader_sha256=digest(src.encode()),
        role_wrapper_sha256=model.sha_file(Path(__file__)),
    )
    choose = runtime.choose

    @model.torch.inference_mode()
    def select(request, smoke=False):
        adapter = mapping[request["role"]]
        if adapter != "original":
            runtime.model.set_adapter(adapter, inference_mode=True)
            runtime.model.requires_grad_(False)
        with runtime.model.disable_adapter() if adapter == "original" else nullcontext():
            row = choose(request, smoke=smoke)
        row["active_adapter"] = adapter
        return row

    runtime.choose = select
    reg = read(FROZEN / "regression-turns.json")
    for row in reg:
        if row["role"] == "carrier" and carrier != "shared":
            continue
        if select(row, smoke=True)["action"] != row["expected"]:
            raise ValueError("Locked role sentinel differs")
    model.write_json(
        p.output / "grid-policy-identity.json", {"policy_identity": runtime.identity, "policy_sha256": runtime.digest}
    )
    model.write_json(p.output / "runtime.json", runtime.meta)
    with HTTPServer(("127.0.0.1", 18637), model.Handler) as server:
        server.runtime = runtime
        print("Fixed role mapping ready", mapping, flush=True)  # noqa: T201
        server.serve_forever()


if __name__ == "__main__":
    main()
