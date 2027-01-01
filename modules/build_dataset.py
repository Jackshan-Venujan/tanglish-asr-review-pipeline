"""Stage 7 - Label Studio export -> reviewed fields in the metadata JSON -> the new dataset.

Input: an export from Label Studio (Export > "JSON" or "JSON-MIN") placed in data/labelstudio_export/.

1. For each reviewed task (matched by data.record_id) the metadata JSON gets
     "reviewed_transcript", "review_status" (correct / corrected / reject), "reviewer", "reviewed_at".
   The latest non-cancelled annotation wins.
2. Every reviewed record that is not rejected and has text goes into the dataset, and so does every clip the
   Claude review marked auto_ok (modules/claude_review.py, modules/holdback.py): its text is Claude's
   "fixed_transcript", with no Label Studio review (a review, if one was made anyway, wins):
     <dataset_dir>/<stem>/manifest.jsonl
                      NeMo training manifest: {"audio_filepath", "duration", "text", "id", ...metadata}
     <dataset_dir>/<prefix>-NNNNNN-of-TTTTTT.parquet
                      the columns of config.yaml dataset.columns, in that order: "audio" (WAV bytes + name),
                      "tanglish_transcript" (the reviewed text), "duration", the rest copied from the source
                      parquet. The raw / LLM text and review status stay in the metadata JSON only.
                      File metadata: "created_by" (config dataset.created_by) and "huggingface" (features, so
                      `datasets` loads "audio" as Audio).

Parquet naming: every source file <prefix>-<i>-of-<n>.parquet is split into exactly `parts_per_file` parts of about
equal size, numbered as one series over all sources with 6 digits:
     part k of source i  ->  <prefix>-{i * parts + k:06d}-of-{n * parts:06d}.parquet
e.g. mydata-00001-of-00097 -> mydata-000002-of-000194, mydata-000003-of-000194.
Sources in config.yaml dataset.single_part_files have one part only; the numbers after them move down.
<prefix> is config.yaml dataset.name_prefix (e.g. tanglish_train); when unset, the source file's own prefix.
A part over `max_parquet_mb` stops the build with an error. Each build replaces only that source's own parts.

Held-back clips (needs_manual, see modules/holdback.py) are not in these parts. After the final review they
are built with build_manual_dataset into <prefix>_manual-NNNNNN-of-NNNNNN.parquet (as many parts as the size needs).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .codeswitch import prefill_text
from .holdback import human_ok, route
from .jsonio import read_json, write_json


def _from_full(task: dict) -> dict | None:
    """Label Studio 'JSON' export: task with an annotations list."""
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
    out = {"reviewer": ann.get("completed_by"), "reviewed_at": ann.get("updated_at") or ann.get("created_at")}
    if isinstance(out["reviewer"], dict):
        out["reviewer"] = out["reviewer"].get("email") or out["reviewer"].get("id")
    for res in ann.get("result", []):
        v = res.get("value", {})
        if res.get("from_name") == "transcription" and "text" in v:
            out["text"] = " ".join(t.strip() for t in v["text"] if t and t.strip())
        elif res.get("from_name") == "status" and v.get("choices"):
            out["status"] = v["choices"][0]
    return out


def _from_min(task: dict) -> dict | None:
    """Label Studio 'JSON-MIN' export: data fields + annotation fields flattened into one dict."""
    if "transcription" not in task and "status" not in task:
        return None
    text = task.get("transcription")
    if isinstance(text, dict):
        text = text.get("text")
    if isinstance(text, list):
        text = " ".join(t.strip() for t in text if t and t.strip())
    status = task.get("status")
    if isinstance(status, dict):
        status = (status.get("choices") or [None])[0]
    if isinstance(status, list):
        status = status[0] if status else None
    return {"text": text, "status": status, "reviewer": task.get("annotator"),
            "reviewed_at": task.get("updated_at")}


def apply_export(export_path: str | Path, metadata_path: str | Path) -> dict:
    """Write the review results from a Label Studio export into the metadata JSON.

    Tasks are matched by data.record_id; tasks of other source files are skipped, so one export of a project that
    holds several sources can be applied to each JSON. Records not in the export keep their earlier review.
    """
    tasks = read_json(export_path)
    records = read_json(metadata_path)
    by_id = {r["id"]: r for r in records}
    stats = {"tasks": len(tasks), "applied": 0, "unreviewed": 0, "other_file": 0}
    for task in tasks:
        data = task.get("data", task)
        rid = data.get("record_id")
        if rid not in by_id:
            stats["other_file"] += 1  # task belongs to another parquet's JSON
            continue
        review = _from_full(task) if "annotations" in task else _from_min(task)
        if not review:
            stats["unreviewed"] += 1
            continue
        rec = by_id[rid]
        text = review.get("text")
        status = review.get("status")
        start = prefill_text(rec)  # what the task was pre-filled with (LLM text or raw transcript)
        if not status:  # no choice made: infer it from whether the text changed
            status = "correct" if (text or "") == (start or "") else "corrected"
        rec["reviewed_transcript"] = text if text is not None else start
        rec["review_status"] = status
        rec["reviewer"] = review.get("reviewer")
        rec["reviewed_at"] = review.get("reviewed_at")
        stats["applied"] += 1
    write_json(metadata_path, records)
    return stats


SOURCE_NAME = re.compile(r"^(?P<prefix>.+)-(?P<index>\d+)-of-(?P<total>\d+)$")


def part_names(stem: str, parts: int, prefix: str | None = None, single: list[int] | None = None) -> list[str]:
    """Source stem (mydata-00001-of-00097) -> its output parquet names, numbered across all sources.

    `prefix` replaces the source's prefix (e.g. "tanglish_train" -> tanglish_train-000002-of-000194.parquet).
    `single`: source numbers published as ONE part (config dataset.single_part_files); every later source moves
    down by the parts they did not use. The "-of-" total stays n * parts, so published names do not change.
    """
    m = SOURCE_NAME.match(stem)
    if not m:
        raise ValueError(f"{stem}: source parquet name must look like <prefix>-00001-of-00097 to number the parts")
    i, n = int(m["index"]), int(m["total"])
    prefix = prefix or m["prefix"]
    single = set(single or [])
    first = i * parts - sum(s < i for s in single) * (parts - 1)
    return [f"{prefix}-{first + k:06d}-of-{n * parts:06d}.parquet" for k in range(1 if i in single else parts)]


def _split(records: list[dict], sizes: list[int], parts: int) -> list[list[dict]]:
    """Consecutive groups with about equal audio bytes; always `parts` groups (empty ones if too few records).

    Split by audio size, not row count: clips differ in length, and the size limit is about megabytes.
    Consecutive (not shuffled), so clips of one conversation stay together in the same part.
    """
    total, out, start, acc = sum(sizes), [], 0, 0
    for k in range(1, parts):
        target = total * k / parts
        end = start
        while end < len(records) and acc + sizes[end] / 2 < target:  # cut where the running total crosses target
            acc += sizes[end]
            end += 1
        out.append(records[start:end])
        start = end
    out.append(records[start:])
    return out


DEFAULT_COLUMNS = ["original_filename", "language_style", "audio", "tanglish_transcript", "start_sec", "end_sec",
                   "duration", "tanglish_score", "acoustic_ta_prob", "acoustic_en_prob", "segment_id",
                   "conversation_id"]
AUDIO_TYPE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def _value(r: dict, col: str, root: Path):
    if col == "audio":
        wav = root / r["audio_path"]
        return {"bytes": wav.read_bytes(), "path": wav.name}
    if col == "tanglish_transcript":
        return final_text(r)
    if col == "duration":
        return r["duration_sec"]
    return r.get("metadata", {}).get(col)


def _schema(records: list[dict], columns: list[str], created_by: str | None) -> pa.Schema:
    """Fixed column order and types (same in every part, empty ones too) + hidden file metadata."""
    fields, features = [], {}
    for col in columns:
        if col == "audio":
            fields.append(pa.field(col, AUDIO_TYPE))
            features[col] = {"_type": "Audio", "sampling_rate": 16000}
            continue
        if col == "tanglish_transcript":
            values = ["x"]
        elif col == "duration":
            values = [1.0]
        else:
            values = [r.get("metadata", {}).get(col) for r in records]
            values = [v for v in values if v is not None]
            if not values:
                raise ValueError(f"column {col!r} (config.yaml dataset.columns) is not in the source data")
        if all(isinstance(v, str) for v in values):
            t, d = pa.string(), "string"
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            t, d = pa.int64(), "int64"
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            t, d = pa.float64(), "float64"
        else:
            raise ValueError(f"column {col!r} mixes types ({sorted({type(v).__name__ for v in values})})")
        fields.append(pa.field(col, t))
        features[col] = {"dtype": d, "_type": "Value"}
    meta = {"huggingface": json.dumps({"info": {"features": features}})}  # lets `datasets` see audio as Audio
    if created_by:
        meta["created_by"] = created_by
    return pa.schema(fields, metadata=meta)


def _write_manifest(path: Path, keep: list[dict], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps({
                "audio_filepath": str((root / r["audio_path"]).resolve()),
                "duration": r["duration_sec"],
                "text": final_text(r),
                "id": r["id"],
                **{k: v for k, v in r.get("metadata", {}).items() if k not in ("text", "duration")},
            }, ensure_ascii=False) + "\n")


def _write_parts(keep: list[dict], names: list[str], dataset_dir: Path, root: Path, columns: list[str] | None,
                 created_by: str | None, max_parquet_mb: float, rows_per_group: int, remove: list[Path]) -> list[dict]:
    """Split `keep` into len(names) parts of about equal audio size and write them. Everything is checked before
    any file is deleted; then the files in `remove` are deleted and the parts written."""
    sizes = [(root / r["audio_path"]).stat().st_size for r in keep]
    groups = _split(keep, sizes, len(names))
    limit = max_parquet_mb * 2**20
    pos = 0
    for name, part in zip(names, groups):  # check before writing anything (3 % kept for parquet overhead)
        part_bytes = sum(sizes[pos:pos + len(part)])
        pos += len(part)
        if part_bytes > limit * 0.97:
            raise ValueError(f"{name} would be ~{part_bytes / 2**20:.0f} MB, over max_parquet_mb={max_parquet_mb}: "
                             f"raise parts_per_file in config.yaml (this renumbers every file)")
    columns = columns or DEFAULT_COLUMNS
    schema = _schema(keep, columns, created_by) if keep else None  # checked before any file is deleted
    for old in remove:
        old.unlink(missing_ok=True)
    files = []
    for name, part in zip(names, groups) if keep else []:
        path = dataset_dir / name
        if not part:  # too few clips for every part: written empty, to keep the numbering complete
            pq.write_table(schema.empty_table(), path)
        else:
            with pq.ParquetWriter(path, schema) as writer:
                for i in range(0, len(part), rows_per_group):
                    batch = part[i:i + rows_per_group]
                    writer.write_table(pa.Table.from_pydict(
                        {c: [_value(r, c, root) for r in batch] for c in columns}, schema=schema))
        files.append({"file": name, "rows": len(part), "mb": round(path.stat().st_size / 2**20, 1)})
    return sorted(files, key=lambda f: f["file"])


def _auto_ok(r: dict) -> bool:
    """Claude marked it auto_ok and nobody reviewed it in Label Studio: Claude's text goes in as it is."""
    return (route(r) == "auto_ok" and not r.get("review_status")
            and bool((r.get("fixed_transcript") or "").strip()))


def final_text(r: dict) -> str:
    """The text that is published: the Label Studio review if there is one, else Claude's text (auto_ok)."""
    return (r["reviewed_transcript"] if human_ok(r) else r["fixed_transcript"]).strip()


def _kept(records: list[dict]) -> list[dict]:
    return [r for r in records if human_ok(r) or _auto_ok(r)]


def build_dataset(metadata_path: str | Path, dataset_dir: str | Path, root: str | Path,
                  rows_per_group: int = 64, parts_per_file: int = 2, max_parquet_mb: float = 400,
                  columns: list[str] | None = None, created_by: str | None = None,
                  name_prefix: str | None = None, single_part_files: list[int] | None = None) -> dict:
    """Write manifest.jsonl + the source's `parts_per_file` parquet parts for reviewed, non-rejected records.
    Clips held back for manual correction (needs_manual) are not in these parts: see build_manual_dataset."""
    metadata_path, root, dataset_dir = Path(metadata_path), Path(root), Path(dataset_dir)
    stem = metadata_path.stem
    names = part_names(stem, parts_per_file, name_prefix, single_part_files)
    out_dir = dataset_dir / stem
    records = read_json(metadata_path)
    keep = [r for r in _kept(records) if route(r) != "needs_manual"]
    counts = {s: sum(1 for r in records if r.get("review_status") == s)
              for s in ("correct", "corrected", "reject")}
    counts["held_back"] = sum(1 for r in records if route(r) == "needs_manual")
    counts["auto_ok"] = sum(1 for r in records if _auto_ok(r))
    counts["unreviewed"] = sum(1 for r in records if not r.get("review_status") and not route(r))

    manifest = out_dir / "manifest.jsonl"
    _write_manifest(manifest, keep, root)
    files = _write_parts(keep, names, dataset_dir, root, columns, created_by, max_parquet_mb, rows_per_group,
                         remove=[*out_dir.glob("*.parquet"), *(dataset_dir / n for n in names)])
    hours = sum(r["duration_sec"] for r in keep) / 3600
    print(f"  review status: {counts}  (auto_ok = Claude's text, no Label Studio; "
          "held_back = in data/manual_correction, published at the end)")
    print(f"  dataset: {len(keep)} clips ({hours:.2f} h) -> {manifest}")
    for f in files:
        print(f"    {f['file']}  {f['rows']} rows  {f['mb']} MB")
    return {"kept": len(keep), "hours": hours, "parquet_files": files, **counts}


def build_manual_dataset(clip_files: list[Path], dataset_dir: str | Path, root: str | Path, prefix: str,
                         rows_per_group: int = 64, max_parquet_mb: float = 400, columns: list[str] | None = None,
                         created_by: str | None = None) -> dict:
    """The held-back clips (data/manual_correction/*/clips.json), reviewed in the final project ->
    <prefix>_manual-NNNNNN-of-NNNNNN.parquet, as many parts as needed to stay under max_parquet_mb."""
    from .holdback import manual_part_names, parts_needed

    root, dataset_dir = Path(root), Path(dataset_dir)
    records = [r for f in clip_files for r in read_json(f)]
    keep = _kept(records)
    counts = {s: sum(1 for r in records if r.get("review_status") == s) for s in ("correct", "corrected", "reject")}
    counts["unreviewed"] = sum(1 for r in records if not r.get("review_status"))
    total = sum((root / r["audio_path"]).stat().st_size for r in keep)
    names = manual_part_names(prefix, parts_needed(total, max_parquet_mb))
    manifest = dataset_dir / "manual_correction" / "manifest.jsonl"
    _write_manifest(manifest, keep, root)
    files = _write_parts(keep, names, dataset_dir, root, columns, created_by, max_parquet_mb, rows_per_group,
                         remove=list(dataset_dir.glob(f"{prefix}_manual-*.parquet")))
    hours = sum(r["duration_sec"] for r in keep) / 3600
    print(f"  manual clips from {len(clip_files)} source files - review status: {counts}")
    print(f"  dataset: {len(keep)} clips ({hours:.2f} h) -> {manifest}")
    for f in files:
        print(f"    {f['file']}  {f['rows']} rows  {f['mb']} MB")
    return {"kept": len(keep), "hours": hours, "parquet_files": files, **counts}


def write_summary(dataset_dir: str | Path, results: dict) -> None:
    write_json(Path(dataset_dir) / "summary.json", results)
