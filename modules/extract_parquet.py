"""Stage 1 - parquet -> WAV files + metadata JSON.

For every row of the parquet:
  * the audio struct (bytes) is written to  <audio_dir>/<parquet stem>/<id>.wav  as 16 kHz mono PCM-16
    (copied byte-for-byte when it already is that, otherwise decoded, down-mixed and resampled);
  * every other column goes into the record's "metadata".

Output: <metadata_dir>/<parquet stem>.json, a list of records:
  {"id", "audio_path" (relative to the project root), "duration_sec", "source": {"parquet", "row"},
   "metadata": {...}, "transcript": null, "transcript_model": null}

Re-running is safe: existing WAVs are kept (unless overwrite) and transcripts / review fields already in the JSON are
carried over, so a later run never throws away work done by the later stages (LATER_STAGE_FIELDS).
"""
from __future__ import annotations

import io
import re
from math import gcd
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

from .jsonio import read_json, rel_path, write_json

# Fields written by later stages (2 transcribe, 3 fix, 7 dataset): copied over from the existing JSON when stage 1
# is re-run, so re-extracting never throws away transcripts, LLM results or reviews.
LATER_STAGE_FIELDS = ("transcript", "transcript_model",
                      "fixed_transcript", "fix_status", "fix_note", "fix_candidate", "fix_model",
                      "claude_status", "manual_check",
                      # only in files made before the fields were reduced (00005):
                      "fix_prev", "claude_checked", "claude_suggestions", "claude_review", "route", "manual_reason",
                      "reviewed_transcript", "review_status", "reviewer", "reviewed_at")


def list_parquets(src: str | Path) -> list[Path]:
    """A .parquet file -> [it]; a folder -> every .parquet in it, sorted (so parts are processed in order)."""
    src = Path(src)
    if src.is_file():
        return [src]
    files = sorted(p for p in src.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no .parquet files in {src}")
    return files


def metadata_path_for(parquet_path: Path, metadata_dir: Path) -> Path:
    """Each source parquet has exactly one metadata JSON, named after it - every stage finds it this way."""
    return Path(metadata_dir) / f"{Path(parquet_path).stem}.json"


def _safe_name(s: str) -> str:
    """Record id -> safe file name (the id becomes <id>.wav, so no slashes, spaces or odd characters)."""
    return re.sub(r"[^\w.\-]+", "_", str(s)).strip("._") or "item"


def _clean(value, decimals: int):
    """Make a parquet value JSON-friendly: round floats, drop raw bytes, recurse into lists / dicts."""
    if isinstance(value, float):
        return round(value, decimals) if np.isfinite(value) else None
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if isinstance(value, dict):
        return {k: _clean(v, decimals) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v, decimals) for v in value]
    return value


def write_wav(audio_bytes: bytes, out_path: Path, sample_rate: int) -> float:
    """Write audio bytes as mono PCM-16 WAV at sample_rate. Returns duration in seconds."""
    info = sf.info(io.BytesIO(audio_bytes))
    if (info.format == "WAV" and info.subtype == "PCM_16" and info.channels == 1
            and info.samplerate == sample_rate):
        out_path.write_bytes(audio_bytes)  # already in the target format: lossless copy
        return info.frames / info.samplerate

    x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != sample_rate:
        from scipy.signal import resample_poly
        g = gcd(sr, sample_rate)
        x = resample_poly(x, sample_rate // g, sr // g).astype(np.float32)
    sf.write(out_path, np.clip(x, -1.0, 1.0), sample_rate, subtype="PCM_16")
    return len(x) / sample_rate


def extract_parquet(parquet_path: str | Path, audio_dir: str | Path, metadata_dir: str | Path, root: str | Path,
                    audio_column: str = "audio", id_column: str | None = "segment_id", sample_rate: int = 16000,
                    float_decimals: int = 4, limit: int | None = None, overwrite: bool = False,
                    batch_rows: int = 64) -> Path:
    """Write one WAV per row + the metadata JSON for one parquet file. Returns the JSON path.

    The parquet is read in batches of `batch_rows`, so a large file never has to fit in memory.
    The record id comes from `id_column` (falls back to <stem>_<row> when missing) and must be unique,
    because it is the WAV file name and links the record through every later stage and Label Studio.
    """
    parquet_path = Path(parquet_path)
    stem = parquet_path.stem
    wav_dir = Path(audio_dir) / stem
    wav_dir.mkdir(parents=True, exist_ok=True)
    out_json = metadata_path_for(parquet_path, metadata_dir)

    previous = {r["id"]: r for r in read_json(out_json)} if out_json.exists() else {}

    pf = pq.ParquetFile(parquet_path)
    if audio_column not in pf.schema_arrow.names:
        raise KeyError(f"{parquet_path.name}: no '{audio_column}' column (columns: {pf.schema_arrow.names})")
    if id_column and id_column not in pf.schema_arrow.names:
        print(f"  '{id_column}' column not found - using <parquet stem>_<row> as id")
        id_column = None
    total = pf.metadata.num_rows if limit is None else min(limit, pf.metadata.num_rows)

    records, seen, skipped, written = [], set(), 0, 0
    row_idx = 0
    with tqdm(total=total, desc=f"extract {stem}", unit="row") as bar:
        for batch in pf.iter_batches(batch_size=batch_rows):
            for row in batch.to_pylist():
                if row_idx >= total:
                    break
                audio = row.pop(audio_column) or {}
                audio_bytes = audio.get("bytes") if isinstance(audio, dict) else None
                rid = _safe_name(row.get(id_column)) if id_column and row.get(id_column) else f"{stem}_{row_idx:06d}"
                if rid in seen:  # never let two rows share one WAV file
                    rid = f"{rid}_{row_idx:06d}"
                seen.add(rid)

                if not audio_bytes:
                    skipped += 1
                else:
                    wav = wav_dir / f"{rid}.wav"
                    if overwrite or not wav.exists():
                        duration = write_wav(audio_bytes, wav, sample_rate)
                        written += 1
                    else:
                        duration = sf.info(wav).duration
                    meta = _clean(row, float_decimals)
                    if isinstance(audio, dict) and audio.get("path"):
                        meta["original_filename"] = audio["path"]
                    rec = {
                        "id": rid,
                        "audio_path": rel_path(wav, root),
                        "duration_sec": round(duration, 3),
                        "source": {"parquet": parquet_path.name, "row": row_idx},
                        "metadata": meta,
                        "transcript": None,
                        "transcript_model": None,
                    }
                    old = previous.get(rid, {})
                    for k in LATER_STAGE_FIELDS:
                        if k in old and (old[k] is not None or k not in rec):
                            rec[k] = old[k]
                    records.append(rec)
                row_idx += 1
                bar.update(1)
            if row_idx >= total:
                break

    write_json(out_json, records)
    hours = sum(r["duration_sec"] for r in records) / 3600
    print(f"  {len(records)} records ({hours:.2f} h audio), {written} WAVs written, "
          f"{skipped} rows without audio skipped -> {out_json}")
    return out_json
