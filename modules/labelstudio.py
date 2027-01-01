"""Stage 4 - metadata JSON -> Label Studio import file (tasks pre-filled with the LLM-corrected transcript).

Each task:
  data.audio            "/data/local-files/?d=<path relative to document_root>"  (Label Studio local file serving)
  data.record_id        links the reviewed task back to the metadata JSON in stage 7
  data.auto_transcript  the raw Parakeet output (shown read-only, to see what the LLM changed)
  data.llm_transcript   the pre-filled text as plain text, so it can be read in the Data Manager table (not edited)
  data.llm              LLM result: ok / fallback / error / not run (also a Data Manager column)
  data.listen           "LISTEN: <what is unclear>" for clips in "manual_correction needed.txt", else "" (shown
                        above the audio; filter the Data Manager on it to do those clips first)
  data.<display field>  the review format below, shown in the task and as Data Manager columns (filter / sort)
  predictions[0]        the text to start from: the LLM text when it passed its checks, else the raw text

Every key under data is a Data Manager column; predictions are not, which is why llm_transcript repeats the
pre-filled text there. Editing happens only in the prediction-filled textarea.

Clips that already have a review in the metadata (copied there by the dataset stage) are left out, so importing
the new file into the same project does not duplicate work already done.

Display format (DISPLAY_FIELDS): file_name, duration, source_url, source_title, channel, source_type, category,
license, start_time, end_time, snr_db, tamil_prob, music_prob. Filled from the source parquet's columns where they
exist (category = language_style, tamil_prob = acoustic_ta_prob). Fields the source has no data for are left out
of the task, so they do not show up as empty columns.

Use with labelstudio/label_config.xml (from_name "transcription", to_name "audio", choices "status").
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from .codeswitch import prefill_text
from .holdback import route
from .jsonio import read_json, rel_path, write_json

DISPLAY_FIELDS = ["file_name", "duration", "source_url", "source_title", "channel", "source_type", "category",
                  "license", "start_time", "end_time", "snr_db", "tamil_prob", "music_prob"]


def display_fields(r: dict) -> dict:
    """One metadata record -> the review display format (None where the source has no such data)."""
    meta = r.get("metadata", {})
    return {
        "file_name": meta.get("original_filename") or Path(r["audio_path"]).name,
        "duration": r.get("duration_sec", meta.get("duration_sec")),
        "source_url": meta.get("source_url"),
        "source_title": meta.get("source_title"),
        "channel": meta.get("channel"),
        "source_type": meta.get("source_type"),
        "category": meta.get("category", meta.get("language_style")),
        "license": meta.get("license"),
        "start_time": meta.get("start_time", meta.get("start_sec")),
        "end_time": meta.get("end_time", meta.get("end_sec")),
        "snr_db": meta.get("snr_db"),
        "tamil_prob": meta.get("tamil_prob", meta.get("acoustic_ta_prob")),
        "music_prob": meta.get("music_prob"),
    }


def build_tasks(metadata_path: str | Path | None, output_path: str | Path, root: str | Path,
                document_root: str | Path, model_version: str = "parakeet-tamil-kili",
                include_untranscribed: bool = False, records: list[dict] | None = None) -> int:
    """Clips held back for manual correction (needs_manual) are left out: they get their own project at
    the end. `records` instead of a file: used for that final project (clips from many source files)."""
    root, document_root = Path(root), Path(document_root).resolve()
    records = read_json(metadata_path) if records is None else records
    tasks, missing, reviewed, held = [], 0, 0, 0
    for r in records:
        if r.get("review_status"):
            reviewed += 1
            continue
        if metadata_path is not None and route(r) == "needs_manual":
            held += 1
            continue
        raw, text = r.get("transcript"), prefill_text(r)
        if raw is None and not include_untranscribed:
            missing += 1
            continue
        audio = (root / r["audio_path"]).resolve()
        rel = rel_path(audio, document_root)
        if rel.startswith("/"):
            raise ValueError(f"{audio} is outside the Label Studio document root {document_root}")
        shown = {k: v for k, v in display_fields(r).items() if v is not None}
        data = {
            "record_id": r["id"],
            "audio": "/data/local-files/?d=" + quote(rel),
            "llm_transcript": text or "",
            "auto_transcript": raw or "",
            "llm": "ok" if r.get("claude_status") else r.get("fix_status") or "not run",
            "listen": f"LISTEN: {r['manual_check']}" if r.get("manual_check") else "",
            "info": "  |  ".join(f"{k}: {v}" for k, v in shown.items()),
        }
        data.update(shown)
        task = {"data": data}
        if text:
            task["predictions"] = [{
                "model_version": model_version,
                "result": [{
                    "from_name": "transcription",
                    "to_name": "audio",
                    "type": "textarea",
                    "value": {"text": [text]},
                }],
            }]
        tasks.append(task)

    write_json(output_path, tasks)
    note = f" ({missing} without transcript left out - run the transcribe stage first)" if missing else ""
    if reviewed:
        note += f" ({reviewed} already reviewed left out)"
    if held:
        note += f" ({held} held back for manual correction left out)"
    llm = sum(1 for t in tasks if t["data"]["llm"] == "ok")
    print(f"  {len(tasks)} Label Studio tasks, {llm} pre-filled with the corrected text (Claude or LLM){note} -> {output_path}")
    return len(tasks)
