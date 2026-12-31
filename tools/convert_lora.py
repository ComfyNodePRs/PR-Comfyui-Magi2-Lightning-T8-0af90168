"""Create a separate ComfyUI ModelOnly LoRA in the same directory as a MAGI-2 adapter."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors.torch import save_file
from backend.t8_lora import read


def convert(source, destination=None):
    source = Path(source)
    target = Path(destination) if destination else source.with_name(source.stem + "_comfy.safetensors")
    if target.exists():
        raise FileExistsError(f"Keep existing file: {target}")
    if target.suffix.lower() != ".safetensors":
        raise ValueError("Select a .safetensors destination")
    patches, report = read(source)
    output = {}
    for key, ((a,b,scale),) in patches.items():
        stem = "diffusion_model." + key.removesuffix(".weight")
        output[stem + ".lora_A.weight"] = a
        output[stem + ".lora_B.weight"] = b
        output[stem + ".alpha"] = torch.tensor(scale * a.shape[-2], dtype=torch.float32)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".safetensors.tmp") as f:
        temp = Path(f.name)
    try:
        save_file(output, str(temp), metadata={"source":source.name, "model":"MAGI-2", "format":"pt"})
        # A hard link fails rather than replacing a destination created concurrently.
        if os.name == "nt":
            temp.rename(target)
        else:
            os.link(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(*convert(args.source, args.out))
