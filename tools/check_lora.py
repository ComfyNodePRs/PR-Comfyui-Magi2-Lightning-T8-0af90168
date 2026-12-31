"""CPU-only end-to-end adapter loading against an installed ComfyUI checkout."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy-root", type=Path, required=True)
    p.add_argument("--models", type=Path, default=root/"models")
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, str(args.comfy_root.resolve()))
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes
    import torch
    folder_paths.add_model_folder_path("loras",str(args.models.resolve()/"loras"), is_default=True)
    folder_paths.add_model_folder_path("magi2",str(args.models.resolve()/"magi2"), is_default=True)
    spec = importlib.util.spec_from_file_location("test_magi2_t8", root/"__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    make = lambda name: package.NODE_CLASS_MAPPINGS["T8MAGI2"+name]()
    filename = "magi2_dmd2_v3_4-6step_WIP_g0042"
    native_file = filename + "_comfy.safetensors"
    original, = make("ModelLoader").load("MAGI-2-INT4-ConvRot", keep_cache=True)
    raw, raw_report = make("LoRA").apply(original, filename+".safetensors", 1.)
    base, = make("ToModel").wrap(original)
    loader = nodes.LoraLoaderModelOnly().load_lora_model_only
    one, = loader(base, native_file, 1.)
    double, = loader(one, native_file, -.25)
    zero, = loader(base, native_file, 0.)
    assert zero is base and not base.patches
    unbridge = make("FromModel").unwrap
    via, native_report = unbridge(one)
    stacked, _ = unbridge(double)
    assert len(raw[4]) == 160 and raw[4].keys() == via[4].keys() == stacked[4].keys()
    assert original[3] is via[3] is stacked[3]
    for key, ((a,b,scale),) in raw[4].items():
        (x,y,s), = via[4][key]
        assert torch.equal(a,x) and torch.equal(b,y) and scale==s==1., key
        assert [p[2] for p in stacked[4][key]] == [1.,-.25]
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(direct=json.loads(raw_report),native=json.loads(native_report),
                          matched_tensors=2*len(raw[4]),stacked=True,device="cpu"),indent=2))


if __name__ == "__main__":
    main()
