"""Source parquet -> WAV + JSON -> Parakeet transcripts -> LLM clean-up -> Label Studio review -> new dataset.

  python pipeline.py next                  # ONE COMMAND: download the next file, stages 1-4, upload to Label Studio
  python pipeline.py next --00007          # the same for file 00007 instead of the next one (or: --index 7)
  python pipeline.py download --00007      # only download file 00007
  python pipeline.py next --gemma          # the same, but the fix stage uses only local Gemma (no fallback chain)
                                           #   also: --gemini | --orcarouter | --groq | --ollama; none = the chain
  python pipeline.py                       # stages 1-4 + Label Studio upload on the parquet(s) already downloaded
  python pipeline.py next --no-ls-upload   # stop after the import file (stage 4), do not touch Label Studio
  python pipeline.py download              # stage 0 only: next source parquet from Hugging Face -> data/input_parquet/
  python pipeline.py extract --limit 20    # one stage only (quick test on the first 20 rows)
  python pipeline.py transcribe
  python pipeline.py fix                   # LLM: English words to English, Tamil typos, punctuation
  python pipeline.py fix --limit 30        # try it on the first 30 clips
  python pipeline.py fix --eval            # compare raw vs LLM text against clips you already reviewed
  python pipeline.py fix --backend gemma --thinking budget   # local Gemma, thinking off | budget | full
  python pipeline.py fix --backend ollama  # only this backend (gemini | orcarouter | groq | gemma | ollama), no fallback chain
  python pipeline.py labelstudio           # import file; clips already reviewed are left out
  python pipeline.py dataset               # stage 7, after review: newest export in data/labelstudio_export/
  python pipeline.py dataset --export data/labelstudio_export/project-1.json
  python pipeline.py upload                # stage 8: final parquet files -> Hugging Face (HF_TOKEN from .env)
  python pipeline.py upload --dry-run      # check the token and the repos, send nothing

Every stage reads and updates the same JSON (data/metadata/<parquet stem>.json) and can be re-run safely:
finished work is skipped, so an interrupted run just continues.

Why one JSON per source file: it is the single place that holds everything about a clip (source metadata, raw
transcript, LLM text, review). Stages only add fields to it, so any stage can be re-run or run later on its own,
and nothing depends on a program staying open.

Label Studio upload (end of 'all' / 'next'): labelstudio/ls_upload.py for each new import file. It needs Label
Studio running and LABEL_STUDIO_TOKEN in .env; if that fails the run still ends normally and prints the command.
It is skipped while clips still have fix_status "error" (a project with tasks is never updated, so it waits until
the text is final): run the same command again to retry those clips, then it uploads.

Who does the work:  extract = CPU | transcribe = GPU | fix = LLM (cloud or local) | labelstudio = CPU
                    review = a person in Label Studio | dataset = CPU | upload = network
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from modules.config import load_config
from modules.extract_parquet import extract_parquet, list_parquets, metadata_path_for

STAGES = ("extract", "transcribe", "fix", "labelstudio")
BACKENDS = ("gemini", "orcarouter", "groq", "gemma", "ollama")


def stage_download(cfg, index: int | None = None) -> Path | None:
    """0. The next file of the Hugging Face series (or file number `index`) -> data/input_parquet/. Remembers the last
    one in a state file.
    Not part of 'all': re-running 'all' to continue interrupted work must not fetch another file."""
    from modules.codeswitch import load_dotenv
    from modules.download import download_next

    load_dotenv(cfg["root"] / ".env")  # HF_TOKEN
    print("[0 download]")
    target = Path(cfg["paths"]["input_parquet"])
    return download_next(cfg["download"], target.parent if target.suffix == ".parquet" else target, cfg["root"],
                         index=index)


def stage_extract(cfg, parquets, args):
    """1. parquet -> data/audio/<stem>/<id>.wav (16 kHz mono) + data/metadata/<stem>.json. CPU only."""
    p, e = cfg["paths"], cfg["extract"]
    for pq_path in parquets:
        print(f"[1/4 extract] {pq_path}")
        extract_parquet(pq_path, p["audio_dir"], p["metadata_dir"], cfg["root"],
                        audio_column=e.get("audio_column", "audio"), id_column=e.get("id_column"),
                        sample_rate=e.get("sample_rate", 16000), float_decimals=e.get("float_decimals", 4),
                        limit=args.limit, overwrite=args.overwrite)


def stage_transcribe(cfg, parquets, args):
    """2. WAV -> "transcript" with Parakeet Tamil Kili on the GPU. The model loads once, only if there is work."""
    from modules.transcribe import load_model, transcribe_json

    t = cfg["transcribe"]
    model_id = t.get("model", "shrirajh/parakeet-tamil-kili")
    model = None
    for js in _existing_jsons(cfg, parquets, "transcribe"):
        print(f"[2/4 transcribe] {js}")
        if model is None:
            model = load_model(model_id, t.get("device", "cuda"), t.get("bf16", True))
        transcribe_json(model, js, cfg["root"], model_name=model_id,
                        batch_size=args.batch_size or t.get("batch_size", 8), save_every=t.get("save_every", 10),
                        overwrite=args.overwrite)


def stage_fix(cfg, parquets, args):
    """3. "transcript" -> "fixed_transcript" with an LLM (English words in English, Tamil typos, punctuation).
    With --eval: score the LLM against clips already reviewed instead (metadata untouched)."""
    from modules.codeswitch import LLM, evaluate, fix_json

    c = dict(cfg.get("codeswitch", {}))
    if args.backend:
        c["chain"] = [args.backend]  # only this backend, no fallback
    elif args.eval:
        chain = c.get("chain") or [c.get("backend", "gemini")]
        c["chain"] = [chain] if isinstance(chain, str) else list(chain)[:1]  # score one model; others: --backend
    if args.thinking:  # local Gemma only (gemma_server.py)
        c["gemma"] = {**(c.get("gemma") or {}), "thinking": args.thinking}
    batch_size = args.batch_size or c.get("batch_size", 15)
    llm = LLM(c, cfg["root"])
    try:
        for js in _existing_jsons(cfg, parquets, "fix"):
            print(f"[3/4 fix{' --eval' if args.eval else ''}] {js}  ({llm.name})")
            if args.eval:
                evaluate(llm, js, cfg["root"] / "data" / "eval", batch_size=batch_size)
            else:
                fix_json(llm, js, batch_size=batch_size, limit=args.limit, overwrite=args.overwrite)
    finally:  # finished, out of quota, error or Ctrl+C: stop the Gemma server if this run started it
        llm.close()


def stage_labelstudio(cfg, parquets, args):
    """4. metadata JSON -> data/labelstudio_import/<task_file_prefix><stem>.json (e.g.
    tanglish-dataset_zhagaram_train-00001-of-00097.json), pre-filled for review. Then a person reviews the clips in
    Label Studio and exports the result (JSON) into data/labelstudio_export/."""
    from modules.labelstudio import build_tasks

    p, ls = cfg["paths"], cfg["labelstudio"]
    prefix = ls.get("task_file_prefix", "")
    for js in _existing_jsons(cfg, parquets, "labelstudio"):
        print(f"[4/4 labelstudio] {js}")
        build_tasks(js, p["labelstudio_import_dir"] / f"{prefix}{js.stem}.json", cfg["root"], ls["document_root"],
                    model_version=ls.get("model_version", "parakeet-tamil-kili"))


def stage_ls_upload(cfg, parquets, args):
    """5 (first half). Import file -> Label Studio project, by running labelstudio/ls_upload.py on it.
    Then a person reviews in Label Studio. Problems here never stop the run: the import file is ready either way."""
    import json, subprocess

    p, prefix = cfg["paths"], cfg["labelstudio"].get("task_file_prefix", "")
    for js in _existing_jsons(cfg, parquets, "ls-upload"):
        task_file = p["labelstudio_import_dir"] / f"{prefix}{js.stem}.json"
        later = f"python3 labelstudio/ls_upload.py {task_file.relative_to(cfg['root'])}"
        print(f"[5 Label Studio upload] {task_file.name}")
        errors = sum(r.get("fix_status") == "error" for r in json.loads(js.read_text(encoding="utf-8")))
        if errors:
            print(f"  skipped: {errors} clips have fix_status 'error' - run the same command again to retry them "
                  f"(or upload as it is: {later})")
            continue
        if not task_file.exists():
            print(f"  skipped: {task_file} not found")
            continue
        if subprocess.run([sys.executable, str(cfg["root"] / "labelstudio" / "ls_upload.py"), str(task_file)],
                          cwd=cfg["root"]).returncode:
            print(f"  Label Studio upload FAILED (see above). The import file is ready; when Label Studio runs: {later}")


def stage_dataset(cfg, parquets, args):
    """7. Label Studio export -> reviews copied into the metadata JSON -> final parquet parts + NeMo manifest.
    Not part of 'all': it needs the human review to be done (or partly done) first."""
    from modules.build_dataset import apply_export, build_dataset, write_summary

    p = cfg["paths"]
    export = Path(args.export) if args.export else _newest(p["labelstudio_export_dir"])
    print(f"[7 dataset] export: {export}")
    results = {"export": str(export), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    for js in _existing_jsons(cfg, parquets, "dataset"):
        stats = apply_export(export, js)
        print(f"  {js.name}: {stats['applied']} reviews applied, {stats['unreviewed']} tasks not reviewed yet")
        d = cfg.get("dataset", {})
        results["files"][js.stem] = {"review": stats, "dataset": build_dataset(
            js, p["dataset_dir"], cfg["root"], parts_per_file=d.get("parts_per_file", 2),
            max_parquet_mb=d.get("max_parquet_mb", 400), columns=d.get("columns"), created_by=d.get("created_by"),
            name_prefix=d.get("name_prefix"))}
    write_summary(p["dataset_dir"], results)


def stage_upload(cfg, args):
    """8. data/dataset/*.parquet -> the Hugging Face dataset repos in config.yaml upload.repos.
    Not part of 'all': it publishes files, so it only runs when asked for. --parquet: only that source's parts."""
    from modules.build_dataset import part_names
    from modules.codeswitch import load_dotenv
    from modules.upload import upload_files

    u, d, folder = cfg.get("upload") or {}, cfg.get("dataset", {}), Path(cfg["paths"]["dataset_dir"])
    repos = [args.repo] if args.repo else u.get("repos") or []
    if not repos:
        sys.exit("upload: no repo - set upload.repos in config.yaml or pass --repo <user>/<repo>")
    if args.parquet:
        files = [folder / n for q in list_parquets(args.parquet)
                 for n in part_names(Path(q).stem, d.get("parts_per_file", 2), d.get("name_prefix"))]
    else:
        files = sorted(folder.glob("*.parquet"))
    missing = [f.name for f in files if not f.exists()]
    if missing or not files:
        sys.exit(f"upload: {', '.join(missing) or 'no .parquet files'} not in {folder} - run the dataset stage first")
    load_dotenv(cfg["root"] / ".env")  # HF_TOKEN
    print("[8 upload]")
    upload_files(files, repos, u.get("path_in_repo") or "", dry_run=args.dry_run)


def _existing_jsons(cfg, parquets, stage) -> list[Path]:
    """The metadata JSON of every input parquet; stops with a clear message if extract has not run yet."""
    jsons = [metadata_path_for(q, cfg["paths"]["metadata_dir"]) for q in parquets]
    missing = [j for j in jsons if not j.exists()]
    if missing:
        sys.exit(f"{stage}: run the extract stage first - missing {', '.join(str(m) for m in missing)}")
    return jsons


def _newest(folder: Path) -> Path:
    """Newest export file - each export contains all reviews so far, so the newest one is the complete one."""
    files = sorted(folder.glob("*.json"), key=lambda f: f.stat().st_mtime)
    if not files:
        sys.exit(f"no Label Studio export (*.json) in {folder} - export from Label Studio and save it there, "
                 "or pass --export PATH")
    return files[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "download", "next", *STAGES, "dataset", "upload"),
                    help="'all' = extract + transcribe + fix + labelstudio (default); "
                         "'next' = download the next source file, then 'all' on it")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--parquet", help="a .parquet file or folder (overrides paths.input_parquet)")
    ap.add_argument("--index", type=int, metavar="N",
                    help="'download' / 'next': take source file number N instead of the next one; --00007 = --index 7")
    ap.add_argument("--limit", type=int, help="extract / fix only the first N rows of each parquet (for testing)")
    llm = ap.add_mutually_exclusive_group()
    llm.add_argument("--backend", choices=BACKENDS,
                     help="fix stage: use only this backend instead of the codeswitch.chain fallback order")
    for b in BACKENDS:
        llm.add_argument(f"--{b}", dest="backend", action="store_const", const=b,
                         help=f"fix stage: use only {b} (same as --backend {b}); no option = the fallback chain")
    ap.add_argument("--no-ls-upload", action="store_true",
                    help="'all' / 'next': stop after the import file, do not upload it to Label Studio")
    ap.add_argument("--eval", action="store_true",
                    help="fix stage: score raw vs LLM text against the clips already reviewed (metadata untouched)")
    ap.add_argument("--batch-size", type=int, help="override transcribe.batch_size (transcribe) or "
                    "codeswitch.batch_size (fix: clips per LLM request)")
    ap.add_argument("--thinking", choices=("off", "budget", "full"),
                    help="fix stage, local Gemma: override codeswitch.gemma.thinking")
    ap.add_argument("--overwrite", action="store_true",
                    help="redo work already done (re-write WAVs / re-transcribe / re-run the LLM)")
    ap.add_argument("--export", help="dataset stage: Label Studio export JSON (default: newest in export dir)")
    ap.add_argument("--repo", help="upload stage: send to this Hugging Face dataset repo only (default: upload.repos)")
    ap.add_argument("--dry-run", action="store_true", help="upload stage: check token and repos, send nothing")
    # argparse has no options that are plain numbers: --00007 -> --index=00007
    args = ap.parse_args([re.sub(r"^--(\d+)$", r"--index=\1", a) for a in sys.argv[1:]])
    if args.index is not None and args.stage not in ("download", "next"):
        ap.error(f"a file number only works with 'download' or 'next', e.g. python pipeline.py next --{args.index:05d}")

    cfg = load_config(args.config)
    if args.stage == "upload":
        return stage_upload(cfg, args)
    if args.stage in ("download", "next"):
        if args.parquet:
            ap.error(f"--parquet cannot be used with '{args.stage}' (choose a source file by number instead, e.g. --00007)")
        new = stage_download(cfg, args.index)
        if args.stage == "download" or new is None:
            return
        args.parquet = str(new)
        print(f"if this run is interrupted, continue with: python pipeline.py --parquet {new}")
    parquets = list_parquets(args.parquet or cfg["paths"]["input_parquet"])
    print(f"project root: {cfg['root']}\nparquet files: {len(parquets)}")

    run = {"extract": stage_extract, "transcribe": stage_transcribe, "fix": stage_fix, "labelstudio": stage_labelstudio,
           "dataset": stage_dataset}
    t0 = time.time()
    for name in (STAGES if args.stage in ("all", "next") else (args.stage,)):
        run[name](cfg, parquets, args)
    if args.stage in ("all", "next") and not args.no_ls_upload and not args.limit:
        stage_ls_upload(cfg, parquets, args)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
