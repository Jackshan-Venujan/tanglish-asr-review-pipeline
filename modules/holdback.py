"""Hold back the clips that need a person, so the rest can be published first.

After the Claude review (stage 3, modules/claude_review.py), every clip gets a route in the metadata JSON:
  "route": "auto_ok"       -> straight into the dataset with Claude's text and to Hugging Face (no Label Studio)
  "route": "needs_manual"  -> copied (WAV + text) to data/manual_correction/<parquet stem>/ and left out of the
                              dataset; reviewed by a person at the very end in one Label Studio project
  "manual_reason": why a clip needs a person

A clip needs a person when any of these is true:
  - claude_status == "needs_manual"                      the Claude review said so
  - manual_check                                         words to listen for (Claude's "listen" note)
  - claude_suggestions                                   likely errors Claude did not correct
  - fix_status != "ok"                                   no correction was applied (raw transcript only)
  - review_status == "reject"                            rejected in Label Studio (only if a file was reviewed there)
A route never changes back: once a clip is in manual_correction it stays there.

data/manual_correction/<stem>/
  audio/<id>.wav   a copy of the clip, so the folder is complete on its own
  clips.json       the clip records (audio_path points to the copy; source_audio_path to the original), with
                   manual_reason and, after the final review, the review fields
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from .jsonio import read_json, rel_path, write_json

REVIEW_FIELDS = ("reviewed_transcript", "review_status", "reviewer", "reviewed_at")


def reasons(r: dict) -> list[str]:
    """Why this clip needs a person (empty list = auto_ok)."""
    out = []
    if r.get("review_status") == "reject":
        out.append("rejected in the fast pass")
    if r.get("claude_status") == "needs_manual" and not r.get("manual_check"):
        out.append("Claude review: needs listening")
    if r.get("manual_check"):
        out.append(r["manual_check"])
    if r.get("claude_suggestions"):
        out.append("likely errors Claude did not correct: " + "; ".join(r["claude_suggestions"]))
    if r.get("fix_status") != "ok":
        out.append(f"LLM fix: {r.get('fix_status') or 'not run'} (text starts from the raw transcript)")
    return out


def not_ready(records: list[dict]) -> str | None:
    """Why the split cannot run yet (None = ready): it must come after the Claude review of every clip."""
    clips = [r for r in records if r.get("transcript")]
    if not clips:
        return "no transcripts yet"
    if unchecked := sum(not r.get("claude_checked") for r in clips):
        return f"{unchecked} clips have no Claude review yet (claude_checked)"
    return None


def split_json(metadata_path: str | Path, root: str | Path, manual_dir: str | Path) -> dict:
    """Set route / manual_reason on every clip and copy the needs_manual ones to manual_dir/<stem>/.
    Safe to run again: copies that exist are kept, reviews already in clips.json are kept."""
    metadata_path, root = Path(metadata_path), Path(root)
    out_dir = Path(manual_dir) / metadata_path.stem
    records = read_json(metadata_path)
    for r in records:
        if not r.get("transcript") or r.get("route") == "needs_manual":
            continue
        why = reasons(r) if r.get("route") != "auto_ok" or r.get("review_status") == "reject" else []
        r["route"], r["manual_reason"] = ("needs_manual", "; ".join(why)) if why else ("auto_ok", None)
    write_json(metadata_path, records)

    manual = [r for r in records if r.get("route") == "needs_manual"]
    old = {c["id"]: c for c in read_json(out_dir / "clips.json")} if (out_dir / "clips.json").exists() else {}
    clips = []
    for r in manual:
        src = root / r["audio_path"]
        dst = out_dir / "audio" / src.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        c = {k: v for k, v in r.items() if k not in REVIEW_FIELDS}  # a fast-pass reject starts fresh here
        c.update(source_metadata=metadata_path.name, source_audio_path=r["audio_path"],
                 audio_path=rel_path(dst, root), manual_check=r["manual_reason"])
        c.update({k: old[r["id"]][k] for k in REVIEW_FIELDS if r["id"] in old and k in old[r["id"]]})
        clips.append(c)
    if clips:
        write_json(out_dir / "clips.json", clips)
    stats = {"auto_ok": sum(r.get("route") == "auto_ok" for r in records), "needs_manual": len(manual),
             "folder": str(out_dir) if clips else None}
    print(f"  auto_ok {stats['auto_ok']} (into the dataset) | needs_manual {stats['needs_manual']}"
          + (f" -> {out_dir}" if clips else ""))
    return stats


def clip_files(manual_dir: str | Path) -> list[Path]:
    return sorted(Path(manual_dir).glob("*/clips.json"))


def manual_part_names(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_manual-{k:06d}-of-{n:06d}.parquet" for k in range(1, n + 1)]


def parts_needed(total_bytes: int, max_mb: float) -> int:
    """Enough parts that each stays well under max_parquet_mb (90 %, room for an uneven split)."""
    return max(1, math.ceil(total_bytes / (max_mb * 2**20 * 0.9)))
