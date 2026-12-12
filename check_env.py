"""Check that everything the pipeline needs is in place. Installs nothing.

  python check_env.py               # packages, GPU, model cache, input parquet files
  python check_env.py --load-model  # also load Parakeet on the GPU and transcribe one extracted clip
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

from modules.config import load_config

OK, BAD = "OK  ", "FAIL"


def line(ok: bool, what: str, detail: str = "") -> bool:
    print(f"  [{OK if ok else BAD}] {what}{' - ' + detail if detail else ''}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--load-model", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    good = True

    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    print("packages:")
    for mod in ("numpy", "pyarrow", "soundfile", "scipy", "tqdm", "yaml", "torch", "nemo", "kili"):
        good &= line(importlib.util.find_spec(mod) is not None, mod)

    print("GPU:")
    try:
        import torch
        cuda = torch.cuda.is_available()
        good &= line(cuda, f"torch {torch.__version__} CUDA",
                     f"{torch.cuda.get_device_name(0)}, "
                     f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB, "
                     f"bf16={torch.cuda.is_bf16_supported()}" if cuda else "not available")
    except ImportError:
        good &= line(False, "torch")

    print("model:")
    model = cfg["transcribe"].get("model", "")
    if model.endswith(".nemo"):
        good &= line(Path(model).exists(), model)
    else:
        cache = Path.home() / ".cache/huggingface/hub" / ("models--" + model.replace("/", "--"))
        line(cache.exists(), f"{model} in HF cache", str(cache) if cache.exists() else "will download on first run")

    print("input:")
    from modules.extract_parquet import list_parquets
    try:
        for p in list_parquets(cfg["paths"]["input_parquet"]):
            line(p.exists(), str(p), f"{p.stat().st_size / 1024**2:.0f} MB")
    except FileNotFoundError as e:
        good &= line(False, "input parquet", str(e))

    print("Label Studio (optional, own venv):")
    ls = Path.home() / "venvs/labelstudio/bin/label-studio"
    line(ls.exists() or shutil.which("label-studio") is not None, "label-studio",
         "found" if ls.exists() or shutil.which("label-studio") else "not installed - see readme.md")

    if args.load_model and good:
        from modules.jsonio import read_json
        from modules.transcribe import _decode, load_model
        from kili.infer.onnx_run import load_audio
        t = cfg["transcribe"]
        m = load_model(model, t.get("device", "cuda"), t.get("bf16", True))
        import torch
        print(f"  GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        jsons = sorted(Path(cfg["paths"]["metadata_dir"]).glob("*.json"))
        if jsons and read_json(jsons[0]):
            r = read_json(jsons[0])[0]
            print(f"  {r['id']}: {_decode(m, [load_audio(str(cfg['root'] / r['audio_path']))], 1)[0]}")
        else:
            print("  (run `python pipeline.py extract --limit 5` first to test a transcription)")

    print("\nREADY" if good else "\nNOT READY - fix the FAIL lines above")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
