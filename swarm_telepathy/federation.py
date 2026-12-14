"""Aggregate compatible Halo LoRA checkpoints while retaining site-local tensors."""

import json
import math
import re
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


@dataclass(frozen=True)
class SiteAdapter:
    name: str
    path: Path
    weight: float


def hash_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load_adapter(site: SiteAdapter) -> tuple[dict, dict[str, torch.Tensor]]:
    config_path = site.path / "adapter_config.json"
    weights_path = site.path / "adapter_model.safetensors"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("peft_type") != "LORA"
        or config.get("bias") != "none"
        or not config.get("base_model_name_or_path")
        or not config.get("revision")
    ):
        raise ValueError(f"{site.name}: expected a bias-free LoRA adapter with a pinned base and revision")
    tensors = load_file(weights_path, device="cpu")
    if not tensors:
        raise ValueError(f"{site.name}: adapter has no tensors")
    for key, tensor in tensors.items():
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all().item():
            raise ValueError(f"{site.name}: tensor {key} must be finite and floating point")
    return config, tensors


def aggregate_adapters(
    sites: list[SiteAdapter], output_dir: Path, *, local_key_prefixes: tuple[str, ...] = ()
) -> dict:
    """Write factor-FedAvg shared weights and reloadable adapters with each site's local tensors.

    The weighted mean is taken separately for every LoRA tensor. This is not a
    mean of the full low-rank weight updates B @ A. Output paths must be new.
    """
    if len(sites) < 2:
        raise ValueError("Factor FedAvg needs at least two site adapters")
    if len({site.name for site in sites}) != len(sites):
        raise ValueError("Site names must be distinct")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", site.name) for site in sites):
        raise ValueError("Site names may contain only letters, digits, underscore and hyphen")
    if not all(math.isfinite(site.weight) and site.weight > 0 for site in sites):
        raise ValueError("Every site weight must be positive and finite")
    if any(not prefix or prefix in (".", "..") for prefix in local_key_prefixes):
        raise ValueError("Local tensor prefixes must be nonempty module paths")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")

    input_hashes = {
        site.name: {
            "adapter_config.json": hash_file(site.path / "adapter_config.json"),
            "adapter_model.safetensors": hash_file(site.path / "adapter_model.safetensors"),
        }
        for site in sites
    }
    loaded = [(site, *load_adapter(site)) for site in sites]
    if any(
        hash_file(site.path / filename) != digest
        for site in sites
        for filename, digest in input_hashes[site.name].items()
    ):
        raise RuntimeError("An input adapter changed while it was being loaded")
    reference_config = loaded[0][1]
    if any(config != reference_config for _, config, _ in loaded[1:]):
        raise ValueError("Site adapter configs differ; use the same pinned base and LoRA layout")

    def is_local(key: str) -> bool:
        return any(key.startswith(prefix) for prefix in local_key_prefixes)

    if local_key_prefixes and any(
        not any(key.startswith(prefix) for _, _, tensors in loaded for key in tensors) for prefix in local_key_prefixes
    ):
        raise ValueError("A local tensor prefix matched no adapter key")
    shared_keys = {key for key in loaded[0][2] if not is_local(key)}
    if not shared_keys:
        raise ValueError("No shared tensors remain after excluding local keys")
    for site, _, tensors in loaded:
        keys = {key for key in tensors if not is_local(key)}
        if keys != shared_keys:
            raise ValueError(f"{site.name}: shared tensor keys differ from the first site")
        for key in shared_keys:
            reference = loaded[0][2][key]
            tensor = tensors[key]
            if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
                raise ValueError(f"{site.name}: shared tensor {key} has a different shape or dtype")

    total_weight = math.fsum(site.weight for site in sites)
    if not math.isfinite(total_weight):
        raise ValueError("Total site weight must be finite")
    shared = {}
    for key in sorted(shared_keys):
        weighted = sum(
            (tensors[key].to(torch.float64) * (site.weight / total_weight) for site, _, tensors in loaded),
            torch.zeros_like(loaded[0][2][key], dtype=torch.float64),
        )
        shared[key] = weighted.to(loaded[0][2][key].dtype).contiguous()
        if not torch.isfinite(shared[key]).all().item():
            raise ValueError(f"Aggregated tensor {key} is non-finite")

    output_dir.mkdir(parents=True)
    shared_path = output_dir / "shared.safetensors"
    save_file(shared, shared_path)
    manifest = {
        "method": "weighted_lora_factor_fedavg",
        "base_model_name_or_path": reference_config["base_model_name_or_path"],
        "revision": reference_config["revision"],
        "local_key_prefixes": list(local_key_prefixes),
        "shared_keys": sorted(shared_keys),
        "shared_sha256": hash_file(shared_path),
        "sites": [],
    }
    for site, _, tensors in loaded:
        site_dir = output_dir / site.name
        site_dir.mkdir()
        config_path = site_dir / "adapter_config.json"
        config_path.write_bytes((site.path / "adapter_config.json").read_bytes())
        weights_path = site_dir / "adapter_model.safetensors"
        local = {key: tensor for key, tensor in tensors.items() if is_local(key)}
        save_file({**shared, **local}, weights_path)
        manifest["sites"].append(
            {
                "name": site.name,
                "weight": site.weight,
                "normalized_weight": site.weight / total_weight,
                "input_sha256": input_hashes[site.name],
                "local_keys": sorted(local),
                "output_sha256": {
                    "adapter_config.json": hash_file(config_path),
                    "adapter_model.safetensors": hash_file(weights_path),
                },
            }
        )
    (output_dir / "aggregation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def aggregate_delta_adapters(sites: list[SiteAdapter], output_dir: Path) -> dict:
    """Represent the weighted mean of full B @ A updates with an expanded LoRA rank.

    Concatenated factors satisfy B_cat @ A_cat = sum_i weight_i * B_i @ A_i.
    Increase alpha with rank to preserve PEFT's alpha/r scaling. Apart from
    output dtype rounding, this avoids a low-rank projection or cross terms.
    """
    if len(sites) < 2 or len({site.name for site in sites}) != len(sites):
        raise ValueError("Delta FedAvg needs at least two distinct site adapters")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", site.name) for site in sites):
        raise ValueError("Site names may contain only letters, digits, underscore and hyphen")
    if not all(math.isfinite(site.weight) and site.weight > 0 for site in sites):
        raise ValueError("Every site weight must be positive and finite")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    loaded = [(site, *load_adapter(site)) for site in sites]
    config = loaded[0][1]
    if any(other != config for _, other, _ in loaded[1:]):
        raise ValueError("Site adapter configs differ; use the same pinned base and LoRA layout")
    if (
        config.get("use_rslora") or config.get("use_dora") or config.get("rank_pattern")
        or config.get("alpha_pattern") or config.get("modules_to_save")
        or not isinstance(config.get("r"), int) or config["r"] < 1
        or not isinstance(config.get("lora_alpha"), (int, float)) or config["lora_alpha"] <= 0
    ):
        raise ValueError("Delta FedAvg supports uniform ordinary LoRA factors without extra trained modules")
    keys = set(loaded[0][2])
    a_keys = sorted(key for key in keys if ".lora_A." in key)
    if not a_keys or keys != set(a_keys) | {key.replace(".lora_A.", ".lora_B.") for key in a_keys}:
        raise ValueError("Delta FedAvg needs paired LoRA A/B tensors and no other trained tensors")
    for site, _, tensors in loaded:
        if set(tensors) != keys:
            raise ValueError(f"{site.name}: LoRA tensor keys differ from the first site")
        for key in keys:
            reference = loaded[0][2][key]
            if tensors[key].shape != reference.shape or tensors[key].dtype != reference.dtype:
                raise ValueError(f"{site.name}: tensor {key} has a different shape or dtype")
    total_weight = math.fsum(site.weight for site in sites)
    if not math.isfinite(total_weight):
        raise ValueError("Total site weight must be finite")
    output = {}
    for a_key in a_keys:
        b_key = a_key.replace(".lora_A.", ".lora_B.")
        first_a, first_b = loaded[0][2][a_key], loaded[0][2][b_key]
        rank = config["r"]
        if first_a.ndim != 2 or first_b.ndim != 2 or first_a.shape[0] != rank or first_b.shape[1] != rank:
            raise ValueError(f"{a_key}: factor shapes do not match configured LoRA rank")
        left, right = [], []
        for site, _, tensors in loaded:
            scale = math.sqrt(site.weight / total_weight)
            left.append(tensors[b_key].to(torch.float64) * scale)
            right.append(tensors[a_key].to(torch.float64) * scale)
        output[a_key] = torch.cat(right, dim=0).to(first_a.dtype).contiguous()
        output[b_key] = torch.cat(left, dim=1).to(first_b.dtype).contiguous()
        if not torch.isfinite(output[a_key]).all().item() or not torch.isfinite(output[b_key]).all().item():
            raise ValueError(f"{a_key}: concatenated factors are non-finite")
    expanded_config = {**config, "r": config["r"] * len(sites),
                       "lora_alpha": config["lora_alpha"] * len(sites)}
    output_dir.mkdir(parents=True)
    config_path = output_dir / "adapter_config.json"
    config_path.write_text(json.dumps(expanded_config, indent=2) + "\n", encoding="utf-8")
    weights_path = output_dir / "adapter_model.safetensors"
    save_file(output, weights_path)
    manifest = {
        "method": "weighted_full_lora_delta_fedavg_rank_expanded",
        "base_model_name_or_path": config["base_model_name_or_path"],
        "revision": config["revision"],
        "original_rank": config["r"],
        "expanded_rank": expanded_config["r"],
        "original_alpha": config["lora_alpha"],
        "expanded_alpha": expanded_config["lora_alpha"],
        "output_sha256": {"adapter_config.json": hash_file(config_path),
                          "adapter_model.safetensors": hash_file(weights_path)},
        "sites": [{"name": site.name, "weight": site.weight,
                   "input_sha256": {filename: hash_file(site.path / filename) for filename in
                                    ("adapter_config.json", "adapter_model.safetensors")}}
                  for site in sites],
    }
    (output_dir / "aggregation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
