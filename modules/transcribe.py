"""Stage 2 - transcribe every WAV in a metadata JSON with Parakeet Tamil Kili and write the text back into the JSON.

Uses the kili package's own loader (kili.infer.transcribe.load_model), which
  * sets local attention [256, 256] the way the model was trained, without the random-bias bug of NeMo's
    change_attention_model() (the old test_model.py hit that bug);
  * runs in bf16 on GPUs that support it (RTX 30xx does).

Fills  "transcript"  and  "transcript_model"  for every record whose transcript is still null.
Progress is saved every `save_every` batches, so Ctrl+C / a crash loses at most that much; just run it again.
CUDA out-of-memory halves the batch for that batch instead of crashing.
"""
from __future__ import annotations

import time
from pathlib import Path

from tqdm import tqdm

from .jsonio import read_json, write_json


def load_model(model: str, device: str = "cuda", bf16: bool = True):
    import torch
    from kili.infer.transcribe import load_model as kili_load_model

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available - check `nvidia-smi` in WSL, or set transcribe.device: cpu")
        print(f"  GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")
    t = time.time()
    m = kili_load_model(model, device, bf16=bf16)
    p = next(m.parameters())
    print(f"  model {model} loaded on {p.device} ({p.dtype}) in {time.time() - t:.0f} s")
    return m


def _decode(model, audios: list, batch_size: int) -> list[str]:
    """Transcribe arrays; on CUDA OOM split the batch in half and retry."""
    import torch
    from kili.infer.transcribe import text_of, transcribe_arrays

    try:
        return [text_of(h).strip() for h in transcribe_arrays(model, audios, batch_size=batch_size)]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(audios) == 1:
            raise
        half = len(audios) // 2
        tqdm.write(f"  CUDA OOM at batch {len(audios)} - retrying as {half} + {len(audios) - half}")
        return _decode(model, audios[:half], max(1, half)) + _decode(model, audios[half:], max(1, half))


def transcribe_json(model, metadata_path: str | Path, root: str | Path, model_name: str,
                    batch_size: int = 8, save_every: int = 10, overwrite: bool = False) -> dict:
    """Fill "transcript" for every record of one metadata JSON that has none yet (all of them with overwrite).

    Resumable: progress is written every `save_every` batches and on exit (also Ctrl+C), and a re-run only
    does the records still empty. Returns counts and timing for the log.
    """
    from kili.infer.onnx_run import load_audio  # soundfile -> float32 mono 16 kHz

    metadata_path, root = Path(metadata_path), Path(root)
    records = read_json(metadata_path)
    todo = [r for r in records if overwrite or r.get("transcript") is None]
    if not todo:
        print(f"  all {len(records)} records already transcribed - {metadata_path.name}")
        return {"total": len(records), "done": 0}

    # Longest first: similar lengths batch together (less padding) and any OOM shows up in the first minute.
    todo.sort(key=lambda r: r.get("duration_sec", 0), reverse=True)
    audio_sec = sum(r.get("duration_sec", 0) for r in todo)
    t0 = time.time()
    done = 0
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    try:
        for n, batch in enumerate(tqdm(batches, desc=f"transcribe {metadata_path.stem}", unit="batch"), 1):
            audios = [load_audio(str(root / r["audio_path"])) for r in batch]
            for r, text in zip(batch, _decode(model, audios, batch_size)):
                r["transcript"] = text
                r["transcript_model"] = model_name
            done += len(batch)
            if n % save_every == 0:
                write_json(metadata_path, records)
    finally:  # also on Ctrl+C: keep what was transcribed
        write_json(metadata_path, records)

    took = time.time() - t0
    empty = sum(1 for r in todo if not r["transcript"])
    print(f"  {done} clips ({audio_sec / 60:.1f} min audio) in {took / 60:.1f} min "
          f"= {audio_sec / max(took, 1e-9):.0f}x real time; {empty} empty transcripts -> {metadata_path}")
    return {"total": len(records), "done": done, "empty": empty, "seconds": took}
