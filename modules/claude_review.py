"""Stage 3 - Claude corrects the Parakeet transcripts (replaces the LLM fix, which took too long).

There is no Anthropic API key, so Claude works in a Claude Code session on files the pipeline writes:

  data/claude_review/<parquet stem>/in_NNN.json    written by the pipeline: up to batch_size consecutive clips
                                                   {"context_before", "context_after",
                                                    "items": [{"id", "conv", "raw"[, "text"]}]}
                                                   ("text" only when the old LLM fix ran: config pipeline.llm_fix)
  data/claude_review/<parquet stem>/out_NNN.json   written by Claude, following prompts/claude_review.txt
                                                   {"items": [{"id", "text", "status", "changes", "suggestions",
                                                               "listen"}]}

"python pipeline.py claude --parquet ..." (or the next full run) reads every out_NNN.json into the metadata JSON:
  "fixed_transcript"    Claude's text
  "fix_model"           "claude/<model>"
  "claude_status"       auto_ok | needs_manual
  "manual_check"        needs_manual: what a person must listen for, with Claude's suggestions; auto_ok: null
Nothing else is stored: "changes" and the answer as written stay in out_NNN.json. A corrected out file is applied
again. The fields of the old LLM fix (fix_status, fix_note, ...) are removed from a clip when Claude has done it.

A clip is forced to needs_manual when Claude left a suggestion or a listen note, or when the word count moved a lot
from the raw transcript (words added or dropped: nobody hears an auto_ok clip before it is published).
A batch with a missing, extra or unknown id, an empty text or a bad status is not applied at all: redo that file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .jsonio import read_json, write_json

STATUSES = ("auto_ok", "needs_manual")
OLD_FIELDS = ("fix_status", "fix_note", "fix_candidate", "fix_prev", "claude_checked", "claude_suggestions",
              "claude_review", "route", "manual_reason")


def _text_of(r: dict) -> str:
    return (r.get("fixed_transcript") or r.get("transcript") or "").strip()


def batches(records: list[dict], batch_size: int) -> list[list[dict]]:
    """Consecutive transcribed clips in fixed-size groups. The numbering is stable between runs."""
    clips = [r for r in records if (r.get("transcript") or "").strip()]
    return [clips[i:i + batch_size] for i in range(0, len(clips), batch_size)]


def _context(records: list[dict], pos: dict, first: dict, last: dict, n: int) -> tuple[str, str]:
    """Up to n clips before / after the batch, from the same conversation only."""
    conv = lambda r: (r.get("metadata") or {}).get("conversation_id") or r["id"].rsplit("_seg_", 1)[0]
    i, j = pos[first["id"]], pos[last["id"]]
    before = [r for r in records[max(0, i - n):i] if conv(r) == conv(first) and r.get("transcript")]
    after = [r for r in records[j + 1:j + 1 + n] if conv(r) == conv(last) and r.get("transcript")]
    return " ".join(_text_of(r) for r in before), " ".join(_text_of(r) for r in after)


def prepare(metadata_path: str | Path, out_dir: str | Path, batch_size: int = 100, context_clips: int = 2) -> list[Path]:
    """Write in_NNN.json for every batch that still has a clip without a Claude review. Returns those files."""
    records, out_dir = read_json(metadata_path), Path(out_dir)
    pos = {r["id"]: k for k, r in enumerate(records)}
    written = []
    for k, group in enumerate(batches(records, batch_size)):
        if all(r.get("claude_status") for r in group):
            continue
        before, after = _context(records, pos, group[0], group[-1], context_clips)
        items = []
        for r in group:
            item = {"id": r["id"], "conv": (r.get("metadata") or {}).get("conversation_id") or r["id"].rsplit("_seg_", 1)[0],
                    "raw": r["transcript"].strip()}
            if r.get("fix_status") == "ok" and r.get("fixed_transcript") and not str(r.get("fix_model", "")).startswith("claude/"):
                item["text"] = r["fixed_transcript"].strip()  # the old LLM fix ran (pipeline.llm_fix: true)
            items.append(item)
        written.append(write_json(out_dir / f"in_{k:03d}.json", {"context_before": before, "context_after": after,
                                                                 "items": items}))
    return written


def _parse(path: Path):
    """out_NNN.json as Claude wrote it; a ```json fence around it is accepted."""
    text = path.read_text(encoding="utf-8").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


def _tidy(text: str) -> str:
    """Only . , ? are allowed: ! -> ., quotes and other marks removed, spaces collapsed."""
    text = text.replace("!", ".").replace("…", ".").replace("’", "'")
    text = re.sub(r"[\"“”‘;:]|(?<![A-Za-z])'|'(?![A-Za-z])", "", text)  # keep apostrophes inside words: don't
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+([.,?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _fmt(entries) -> list[str]:
    out = []
    for s in entries or []:
        if isinstance(s, dict):
            out.append(f"{s.get('from', '')} -> {s.get('to', '')}" + (f" ({s['why']})" if s.get("why") else ""))
        elif str(s).strip():
            out.append(str(s).strip())
    return out


def _word_jump(raw: str, text: str) -> str | None:
    a, b = len(raw.split()), len(text.split())
    if abs(a - b) > max(3, round(0.25 * a)):
        return f"word count changed from {a} (raw) to {b} - check nothing was added or dropped"
    return None


def _check(batch_in: dict, answer) -> tuple[list[dict] | None, str | None]:
    if not isinstance(answer, dict) or not isinstance(answer.get("items"), list):
        return None, 'not {"items": [...]}'
    want = [it["id"] for it in batch_in["items"]]
    got = [str(it.get("id")) for it in answer["items"] if isinstance(it, dict)]
    if len(got) != len(answer["items"]):
        return None, "an item is not an object"
    if sorted(got) != sorted(want):
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        dup = sorted({g for g in got if got.count(g) > 1})
        return None, "; ".join(x for x in (missing and f"missing {missing[:5]}", extra and f"unknown {extra[:5]}",
                                            dup and f"twice {dup[:5]}") if x)
    for it in answer["items"]:
        if not str(it.get("text") or "").strip():
            return None, f"{it['id']}: empty text"
        if it.get("status") not in STATUSES:
            return None, f"{it['id']}: status {it.get('status')!r} (auto_ok | needs_manual)"
    return answer["items"], None


def apply(metadata_path: str | Path, out_dir: str | Path, model: str = "claude") -> dict:
    """Read every out_NNN.json (with its in_NNN.json) into the metadata JSON. Safe to run again."""
    metadata_path, out_dir = Path(metadata_path), Path(out_dir)
    records = read_json(metadata_path)
    by_id = {r["id"]: r for r in records}
    stats: dict[str, Any] = {"applied": 0, "unchanged": 0, "auto_ok": 0, "needs_manual": 0, "bad_files": {}}
    for out in sorted(out_dir.glob("out_*.json")):
        inp = out.with_name(out.name.replace("out_", "in_", 1))
        if not inp.exists():
            stats["bad_files"][out.name] = f"{inp.name} not found"
            continue
        batch_in = read_json(inp)
        try:
            items, err = _check(batch_in, _parse(out))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            items, err = None, f"not valid JSON ({e})"
        if err or items is None:
            stats["bad_files"][out.name] = err
            continue
        for it in items:
            r = by_id.get(str(it["id"]))
            if r is None:
                stats["bad_files"][out.name] = f"{it['id']} not in {metadata_path.name}"
                break
            text = _tidy(str(it["text"]))
            suggestions, listen = _fmt(it.get("suggestions")), str(it.get("listen") or "").strip()
            notes = [n for n in (listen, _word_jump(r["transcript"], text)) if n]
            if suggestions:
                notes.append("suggested: " + "; ".join(suggestions))
            if it["status"] == "needs_manual" and not notes:
                notes.append("needs listening")
            new = {"fixed_transcript": text, "claude_status": "needs_manual" if notes else "auto_ok",
                   "manual_check": "; ".join(notes) or None}
            if all(r.get(k) == v for k, v in new.items()):  # fix_model stays the model that did it
                stats["unchanged"] += 1
                continue
            for k in OLD_FIELDS:
                r.pop(k, None)
            r.update(fixed_transcript=text, fix_model=f"claude/{model}", claude_status=new["claude_status"],
                     manual_check=new["manual_check"])
            stats["applied"] += 1
    if stats["applied"]:
        write_json(metadata_path, records)
    clips = [r for r in records if r.get("claude_status")]
    stats["auto_ok"] = sum(r.get("claude_status") == "auto_ok" for r in clips)
    stats["needs_manual"] = len(clips) - stats["auto_ok"]
    stats["todo"] = sum(1 for r in records if (r.get("transcript") or "").strip() and not r.get("claude_status"))
    return stats
