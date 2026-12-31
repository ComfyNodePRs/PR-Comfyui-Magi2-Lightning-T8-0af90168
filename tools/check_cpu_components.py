"""Exercise installed MAGI-2 codecs and Qwen vision assets on tiny CPU fixtures."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3",
                  MKL_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")

import torch

from backend import encoders, media, references, text


def summary(tensor, expected):
    if tensor.device.type != "cpu" or tuple(tensor.shape) != tuple(expected):
        raise ValueError(f"Expected CPU {expected}, got {tensor.device} {tensor.shape}")
    values = tensor.float()
    if not torch.isfinite(values).all() or values.amax() == values.amin():
        raise ValueError("Empty, constant or non-finite output")
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "finite": True,
            "min": float(values.amin()), "max": float(values.amax())}


def check_video(folder):
    latent = torch.linspace(-1, 1, 48 * 2 * 2 * 2).reshape(48, 2, 2, 2)
    pixels = media.decode_video(folder, latent, 12.5, "cpu", tile_size=0)
    if pixels.amin() < 0 or pixels.amax() > 1:
        raise ValueError("Decoded ComfyUI IMAGE outside [0, 1]")
    return {"input_shape": list(latent.shape), "fps": 12.5, "decoded": summary(pixels, (5, 32, 32, 3))}


def audio_group():
    t = torch.arange(2 * 44100) * (2 * torch.pi / 44100)
    tone = torch.stack((torch.sin(220 * t), torch.sin(330 * t))) * 0.03
    return references.ReferenceGroup("audio", audio=references.AudioTrack(tone, 44100))


def check_audio(path, stats):
    bundle = references.ReferenceBundle((audio_group(),))
    ref = media.encode_references(bundle, None, path, "cpu", stats_path=stats)
    if ref.audio_parents != [-1] or not ref.audio_normalized:
        raise ValueError("Unexpected standalone audio metadata")
    z = ref.audios[0]
    encoded = summary(z, (86, 64))
    decoded = media.decode_audio(path, stats, z, "cpu")
    if decoded["sample_rate"] != 44100:
        raise ValueError("Incorrect decoded sample rate")
    return {"input_shape": [2, 88200], "sample_rate": 44100, "normalized": True,
            "encoded": encoded, "decoded": summary(decoded["waveform"], (1, 2, 86 * 1024))}


def image_fixture():
    return torch.linspace(0, 1, 32 * 32 * 3).reshape(1, 32, 32, 3)


def check_first_frame(path):
    z = media.encode_frame(path, image_fixture(), 32, 32, "cpu")
    return {"input_shape": [1, 32, 32, 3], "encoded": summary(z, (48, 1, 2, 2))}


def check_reference_encoder(path):
    from backend.vae2_2 import load_video_encoder

    x = image_fixture().mul(2).sub(1).permute(0, 3, 1, 2)
    clip = torch.stack([x.roll(i, dims=-1) for i in range(5)], dim=2)
    model = load_video_encoder(path, "cpu")
    return {"input_shape": list(clip.shape), "encoded": summary(model(clip), (1, 48, 2, 2, 2))}


def check_tokenizer(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    prompt = "  ref_1 的声音，清晨微风。\n"
    ids, start = text._tokens(tok, prompt, (audio_group(),))
    expected = tok.encode(prompt, add_special_tokens=False)
    if ids[0, start:start + len(expected)].tolist() != expected:
        raise ValueError("Tokenized prompt suffix mismatch")
    return {"input_tokens": ids.shape[1], "prompt_start": start,
            "prompt_tokens": len(expected), "suffix_match": True}


def multimodal_groups():
    img = image_fixture()[0].mul(255).round().byte()
    frames = torch.stack([img.roll(i, dims=1) for i in range(4)])
    groups = (references.ReferenceGroup("image", image=img.numpy()),
              references.ReferenceGroup("video", video_frames=frames.numpy(), video_fps=2.0),
              audio_group())
    references.check_limits(groups)
    return groups


def multimodal_fixture(folder):
    from transformers import Qwen3_5Config

    config = Qwen3_5Config.from_pretrained(folder, local_files_only=True)
    processor = text._load_processor(folder, folder)
    groups = multimodal_groups()
    inputs, start = text._multimodal_inputs(processor, "ref_1 跟随 ref_2 的节奏，伴随 ref_3。", groups)
    return config, inputs, start


def check_processor(path):
    config, inputs, start = multimodal_fixture(path)
    result = {"input_tokens": inputs["input_ids"].shape[1], "prompt_start": start}
    for kind in ("image", "video"):
        grid = inputs[f"{kind}_grid_thw"]
        rows = int((inputs["input_ids"] == getattr(config, f"{kind}_token_id")).sum())
        if not rows or rows != grid.prod().item() // config.vision_config.spatial_merge_size**2:
            raise ValueError(f"{kind} placeholder count mismatch")
        result[kind] = {"grid_thw": grid.tolist(), "placeholder_tokens": rows}
    return result


def check_vision(path):
    config, inputs, _ = multimodal_fixture(path)
    visual = text._load_vision_model(path, config, "cpu")
    result = {}
    for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
        grid = inputs[f"{kind}_grid_thw"]
        rows = int((inputs["input_ids"] == getattr(config, f"{kind}_token_id")).sum())
        features = visual(inputs[key].bfloat16(), grid_thw=grid, return_dict=True).pooler_output
        result[kind] = summary(features, (rows, text.FEATURE_WIDTH))
    return result


def check_qwen(gguf, multimodal):
    """Exercise the actual streaming loader up to MAGI-2's requested feature layer."""
    refs = references.ReferenceBundle(multimodal_groups()) if multimodal else None
    prompt = "ref_1 跟随 ref_2 的节奏，伴随 ref_3。" if multimodal else "雨滴落在蓝色瓷碗中。"
    loaded = []

    def progress(n, total):
        loaded.append(n)
        if n % 8 == 0 or n == total:
            print(f"Qwen {n}/{total}", flush=True)

    features = text.encode_text(gguf, prompt, torch.device("cpu"), progress=progress,
                                roots=[gguf.parent], references=refs)
    if not len(features) or loaded != list(range(1, text.FEATURE_LAYER + 2)):
        raise ValueError("Missing Qwen features or incomplete layer execution")
    buf = features.contiguous().view(torch.uint8).numpy()
    return {"layers": len(loaded), "features": summary(features, (len(features), text.FEATURE_WIDTH)),
            "sha256": hashlib.sha256(buf).hexdigest()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models" / "magi2")
    parser.add_argument("--out", type=Path, default=ROOT / "verification" / "cpu-components.json")
    parser.add_argument("--qwen", action="store_true", help="Also run the full GGUF prompt encoder twice on CPU")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    root = args.models
    turbo, wan, ear = root / "turbo_vae", root / "Wan2.2_VAE.pth", root / "ear_vae.pyt"
    stats = root / "MAGI-2-INT4-ConvRot" / "audio_latent_stats.safetensors"
    vision = root / encoders.VISION_FOLDER
    tokenizer = [vision / name for name in encoders.TOKENIZER_FILES]
    processor = tokenizer + [vision / "preprocessor_config.json", vision / "video_preprocessor_config.json"]
    checks = {}
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
              "transformers": version("transformers"),
              "scope": "Local checkpoints with synthetic CPU inputs. No text model or diffusion sampling.",
              "device": "cpu", "threads": torch.get_num_threads(), "checks": checks}

    def run(name, files, fn, *params):
        missing = [f.relative_to(root).as_posix() for f in files if not f.is_file()]
        if missing:
            checks[name] = {"status": "skipped", "missing": missing}
        else:
            start = time.perf_counter()
            try:
                result = fn(*params)
                checks[name] = {"status": "passed", **result}
            except Exception as exc:
                checks[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            checks[name]["seconds"] = round(time.perf_counter() - start, 3)
            checks[name]["file_bytes"] = {f.relative_to(root).as_posix(): f.stat().st_size for f in files}
            gc.collect()
        report["cuda_initialized"] = torch.cuda.is_initialized()
        if report["cuda_initialized"]:
            raise RuntimeError("CUDA must stay disabled for component checks")
        print(name, checks[name], flush=True)

    run("turbo_decode", [turbo / "config.json", turbo / "model.safetensors"], check_video, turbo)
    run("ear_encode_normalize_decode", [ear, stats], check_audio, ear, stats)
    run("qwen_tokenizer", tokenizer, check_tokenizer, vision)
    run("qwen_multimodal_processor", processor, check_processor, vision)
    run("wan_first_frame", [wan], check_first_frame, wan)
    run("wan_reference_clip", [wan], check_reference_encoder, wan)
    index = vision / "model.safetensors.index.json"
    shards = [vision / "model.safetensors"]
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({vision / v for k, v in weight_map.items() if k.startswith(text.VISUAL_PREFIX)})
    run("qwen_vision", processor + shards, check_vision, vision)
    if args.qwen:
        from backend.t8_native import _library
        report["native_available"] = _library() is not None
        report["scope"] = "CPU component checks with actual Qwen3.5-27B GGUF, no diffusion sampling."
        gguf = root / "Qwen3.5-27B-Q4_K_M.gguf"
        run("qwen_text", tokenizer + [gguf], check_qwen, gguf, False)
        run("qwen_multimodal", processor + shards + [gguf], check_qwen, gguf, True)
    totals = {state: sum(c["status"] == state for c in checks.values())
              for state in ("passed", "failed", "skipped")}
    report["totals"] = totals
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(bool(totals["failed"]) or not totals["passed"])


if __name__ == "__main__":
    sys.exit(main())
