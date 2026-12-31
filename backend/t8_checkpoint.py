# SPDX-License-Identifier: Apache-2.0
"""Local model discovery and preflight for the two MAGI-2 layouts."""
from __future__ import annotations

import json
from pathlib import Path

FITQ_MANIFEST = "magi2_fitq_manifest.json"
FITQ_NAME = "MAGI-2-FITQ/2.25bpw"
FITQ_135_NAME = "MAGI-2-FITQ/1.35bpw"
FITQ_NAMES = (FITQ_NAME, FITQ_135_NAME)
MODEL_INDEX = "model.safetensors.index.json"
AUDIO_STATS = "audio_latent_stats.safetensors"


def index_file(root):
    root = Path(root)
    fitq = root / FITQ_MANIFEST
    return fitq if fitq.is_file() else root / MODEL_INDEX


def audio_stats(root):
    """The FITQ packages ship only DiT. Prefer a local override."""
    root = Path(root)
    path = root / AUDIO_STATS
    if path.is_file() or not (root / FITQ_MANIFEST).is_file():
        return path
    # A second model tree may be exposed by extra_model_paths.yaml.
    bases = [root.parent, root.parent.parent]
    try:
        import folder_paths
    except ImportError:
        pass
    else:
        bases.append(Path(folder_paths.models_dir) / "magi2")
        for key in ("magi2", "diffusion_models", "unet", "checkpoints"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    bases.extend((Path(p), Path(p) / "magi2"))
            except (KeyError, AttributeError):
                pass
    for base in dict.fromkeys(bases):
        sibling = base / "MAGI-2-INT4-ConvRot" / AUDIO_STATS
        if sibling.is_file():
            return sibling
    return path


def _read_json(path):
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError(f"Oversized MAGI-2 metadata {path.name}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Malformed MAGI-2 metadata {path.name}")
    return value


def fitq_encoding(root, meta=None):
    """Infer the actual precision family from the 36 expert banks, never the directory label."""
    from .t8_fitq_codec import BANK_135, BANK_225
    if meta is None:
        meta = _read_json(Path(root) / FITQ_MANIFEST)
    banks = meta.get("moe_shards")
    if not isinstance(banks, list) or len(banks) != 36 or any(not isinstance(r, dict) for r in banks):
        raise ValueError("Expected 36 FITQ expert banks")
    values = [r.get(field) for r in banks for field in ("code_w13", "code_w2")]
    for label, options in (("1.35", BANK_135), ("2.25", BANK_225)):
        if all(c in options for c in values):
            return label, "/".join(c for c in options if c in values)
    raise ValueError("Unsupported or mixed MAGI-2 FITQ expert encodings")


def inspect_fitq(root, layers=40):
    """Check every shard before encoding text. Payload digests belong to the downloader."""
    from safetensors import SafetensorError
    from .t8_win_maps import header_info

    root = Path(root)
    meta = _read_json(root / FITQ_MANIFEST)
    config = _read_json(root / "config.json")
    quant = config.pop("quantization_config", {})
    moe = config.get("moe", {})
    indices = list(range(2, 38))
    banks = meta.get("moe_shards")
    if (meta.get("format") != "magi2-fitq2-v1" or meta.get("variant") != "flagship"
            or config != meta.get("model_config") or not isinstance(quant, dict)
            or quant.get("quant_method") != "fitq2_mhl_moe" or quant.get("version") != "2.0"
            or quant.get("manifest") != FITQ_MANIFEST or config.get("num_layers") != layers
            or layers != 40 or config.get("hidden_size") != 6144 or not isinstance(moe, dict)
            or moe.get("moe_layers") != indices or moe.get("num_heads") != 16
            or moe.get("num_experts") != 256 or moe.get("top_k") != 8
            or not isinstance(banks, list) or len(banks) != len(indices)):
        raise ValueError("Expected MAGI-2 FITQ 1.35 or 2.25 bpw flagship with 40 layers and 36 MoE files")

    def check(row, name):
        if not isinstance(row, dict) or row.get("file") != name:
            raise ValueError(f"Invalid FITQ shard entry for {name}")
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 FITQ download, missing {path}")
        size = path.stat().st_size
        if size != row.get("bytes") or size <= 8:
            raise ValueError(f"Incomplete MAGI-2 FITQ download, invalid size of {name}")
        return path

    family, _ = fitq_encoding(root, meta)
    if root.name.casefold() in ("1.35bpw", "2.25bpw") and root.name.casefold() != family+"bpw":
        raise ValueError("FITQ folder and expert encodings disagree")
    core = check(meta.get("core_shard"), "core.safetensors")
    files = [core] * (layers + 1)
    for i, row in zip(indices, banks, strict=True):
        files[i+1] = check(row, f"moe_layer_{i:02d}.safetensors")
        if row.get("layer_idx") != i or row.get("num_heads") != 16:
            raise ValueError(f"Unsupported FITQ expert configuration in layer {i}")
    nbytes = sum(row["bytes"] for row in banks)
    if (meta.get("total_moe_bytes") != nbytes
            or meta.get("total_bytes") != nbytes + meta["core_shard"]["bytes"]):
        raise ValueError("Inconsistent FITQ shard sizes")
    for i in [-1, *indices]:
        path = files[i+1]
        try:
            tags, count = header_info(path)
            if tags.get("format") != meta["format"]:
                raise ValueError(f"Wrong FITQ format in {path.name}")
            if i < 0:
                if tags.get("role") != "core" or count != 1432:
                    raise ValueError("Invalid FITQ core")
            elif (tags.get("layer_idx") != str(i) or tags.get("num_heads") != "16"
                  or count != 128):
                raise ValueError(f"Invalid FITQ bank in {path.name}")
        except SafetensorError as error:
            raise ValueError(f"Corrupt FITQ header in {path.name}") from error
    return files
