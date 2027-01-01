"""Hold back the clips that need a person, so the rest can be published first.

After the Claude review (stage 3, modules/claude_review.py) every clip has a "claude_status" in the metadata JSON:
  "auto_ok"       -> straight into the dataset with Claude's text and to Hugging Face (no Label Studio)
  "needs_manual"  -> copied (WAV + text) to data/manual_correction/<parquet stem>/ and left out of the
                              dataset; reviewed by a person at the very end in one Label Studio project
  "manual_check": why a clip needs a person

A clip needs a person when any of these is true:
  - claude_status == "needs_manual"     Claude said so, left a listen note or a suggestion, or the word count moved
  - review_status == "reject"           rejected in Label Studio (only if a file was reviewed there)
A clip that a person already marked correct / corrected in Label Studio is not held back: it goes into the dataset.
Files made before the fields were reduced (00005) also have a "route"; it is used when it is there.

data/manual_correction/<stem>/
  audio/<id>.wav   a copy of the clip, so the folder is complete on its own
  clips.json       the clip records (audio_path points to the copy; source_audio_path to the original), with
                   manual_check and, after the final review, the review fields
data/manual_correction_needed_<NNNNN>.txt   the same clips as a readable list: text and what to listen for
"""
from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

from .jsonio import read_json, rel_path, write_json

REVIEW_FIELDS = ("reviewed_transcript", "review_status", "reviewer", "reviewed_at")


def human_ok(r: dict) -> bool:
    """A person reviewed this clip in Label Studio and kept it."""
    return r.get("review_status") in ("correct", "corrected") and bool((r.get("reviewed_transcript") or "").strip())


def route(r: dict) -> str | None:
    """auto_ok | needs_manual | None (Claude has not reviewed it yet)."""
    if human_ok(r) and (r.get("route") or r.get("claude_status")):
        return "auto_ok"
    status = r.get("route") or r.get("claude_status")
    return "needs_manual" if status and r.get("review_status") == "reject" else status


def _reason(r: dict) -> str:
    why = r.get("manual_reason") or r.get("manual_check") or ""
    return "; ".join(x for x in ("rejected in Label Studio" if r.get("review_status") == "reject" else "", why) if x)


def not_ready(records: list[dict]) -> str | None:
    """Why the split cannot run yet (None = ready): it must come after the Claude review of every clip."""
    clips = [r for r in records if r.get("transcript")]
    if not clips:
        return "no transcripts yet"
    if unchecked := sum(route(r) is None for r in clips):
        return f"{unchecked} clips have no Claude review yet"
    return None


def write_manual_list(path: Path, metadata_name: str, clips: list[dict], total: int) -> None:
    """A readable list of the needs_manual clips: id, audio, text, and what to listen for."""
    lines = [f"Manual correction needed - {metadata_name}", "",
             f"Cannot be corrected without listening: {len(clips)} of {total} clips", ""]
    for c in clips:
        lines += [c["id"], f"  audio: {c['audio_path']}  ({float(c.get('duration_sec') or 0):.1f} s)",
                  f"  text:  {c.get('fixed_transcript') or c.get('transcript')}", f"  check: {c['manual_check']}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def split_json(metadata_path: str | Path, root: str | Path, manual_dir: str | Path) -> dict:
    """Copy the needs_manual clips to manual_dir/<stem>/. The metadata JSON is only read.
    Safe to run again: copies that exist are kept, reviews already in clips.json are kept."""
    metadata_path, root = Path(metadata_path), Path(root)
    out_dir = Path(manual_dir) / metadata_path.stem
    records = read_json(metadata_path)
    manual = [r for r in records if route(r) == "needs_manual"]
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
                 audio_path=rel_path(dst, root), manual_check=_reason(r) or "needs listening")
        c.update({k: old[r["id"]][k] for k in REVIEW_FIELDS if r["id"] in old and k in old[r["id"]]})
        clips.append(c)
    ids = {c["id"] for c in clips}
    if lost := [i for i, c in old.items() if c.get("review_status") and i not in ids]:
        raise SystemExit(f"split: {len(lost)} clips in {out_dir}/clips.json have a manual review but are no longer "
                         f"needs_manual ({', '.join(lost[:3])} ...) - nothing changed; check their out_NNN.json")
    if clips or old:
        write_json(out_dir / "clips.json", clips)
        m = re.search(r"-(\d+)-of-", metadata_path.stem)
        list_file = Path(manual_dir).parent / f"manual_correction_needed_{m.group(1) if m else metadata_path.stem}.txt"
        write_manual_list(list_file, metadata_path.stem, clips, len(records))
    stats = {"auto_ok": sum(route(r) == "auto_ok" for r in records), "needs_manual": len(manual),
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
