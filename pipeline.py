"""Source parquet -> WAV + JSON -> Parakeet transcripts -> Claude correction -> new dataset -> Hugging Face.

  python pipeline.py next                  # download the next file, extract, transcribe, write the Claude batches,
                                           #   then STOP: Claude corrects them in a Claude Code session
  python pipeline.py next --00007          # the same for file 00007 instead of the next one (or: --index 7)
  python pipeline.py --parquet data/input_parquet/<file>.parquet
                                           # after Claude: read its answers, split (needs_manual clips ->
                                           #   data/manual_correction/), task file (data/labelstudio_import/, the
                                           #   same format as with the LLM), build the parquet parts, upload to HF
  python pipeline.py --parquet ... --no-upload   # the same, but stop after the parquet parts
  python pipeline.py download              # stage 0 only: next source parquet from Hugging Face -> data/input_parquet/
  python pipeline.py download --00007      # only download file 00007
  python pipeline.py extract --limit 20    # one stage only (quick test on the first 20 rows)
  python pipeline.py transcribe
  python pipeline.py claude                # write the Claude batches / read Claude's answers (data/claude_review/)
  python pipeline.py split                 # auto_ok clips stay, needs_manual clips -> data/manual_correction/
  python pipeline.py labelstudio           # the task file: llm_transcript = Claude's text, auto_transcript = Parakeet
  python pipeline.py dataset               # parquet parts: auto_ok clips with Claude's text
  python pipeline.py upload                # final parquet files -> Hugging Face (HF_TOKEN from .env)
  python pipeline.py upload --dry-run      # check the token and the repos, send nothing
  python pipeline.py manual                # AT THE END: every held-back clip -> one Label Studio project
  python pipeline.py dataset --manual      # after that review: <prefix>_manual-*.parquet
  python pipeline.py upload --manual       # upload only those

Disconnected for now (still work when run by name):
  python pipeline.py fix [--gemma ...]     # the old LLM clean-up (slow). In the chain only with config
                                           #   pipeline.llm_fix: true, or a --gemini/--groq/... option on all/next
  python pipeline.py dataset --export data/labelstudio_export/project-1.json   # use such a review

Every stage reads and updates the same JSON (data/metadata/<parquet stem>.json) and can be re-run safely:
finished work is skipped, so an interrupted run just continues.

Why one JSON per source file: it is the single place that holds everything about a clip (source metadata, raw
transcript, Claude's text, route). Stages only add fields to it, so any stage can be re-run or run later on its own,
and nothing depends on a program staying open.

Who does the work:  extract = CPU | transcribe = GPU | claude = a Claude Code session | split, dataset = CPU
                    upload = network | manual = a person in Label Studio, once at the end
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from modules.config import load_config
from modules.extract_parquet import extract_parquet, list_parquets, metadata_path_for

STAGES = ("extract", "transcribe", "fix", "claude", "split", "labelstudio", "dataset", "upload")  # 'all' / 'next'
OTHER_STAGES = ("manual",)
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
        print(f"[1 extract] {pq_path}")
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
        print(f"[2 transcribe] {js}")
        if model is None:
            model = load_model(model_id, t.get("device", "cuda"), t.get("bf16", True))
        transcribe_json(model, js, cfg["root"], model_name=model_id,
                        batch_size=args.batch_size or t.get("batch_size", 8), save_every=t.get("save_every", 10),
                        overwrite=args.overwrite)


def stage_fix(cfg, parquets, args):
    """Disconnected (config pipeline.llm_fix). "transcript" -> "fixed_transcript" with an LLM (English words in English, Tamil typos, punctuation).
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
            print(f"[fix{' --eval' if args.eval else ''}] {js}  ({llm.name})")
            if args.eval:
                evaluate(llm, js, cfg["root"] / "data" / "eval", batch_size=batch_size)
            else:
                fix_json(llm, js, batch_size=batch_size, limit=args.limit, overwrite=args.overwrite)
    finally:  # finished, out of quota, error or Ctrl+C: stop the Gemma server if this run started it
        llm.close()


def _manual_dir(cfg) -> Path:
    return cfg["root"] / (cfg.get("holdback") or {}).get("manual_dir", "data/manual_correction")


def _review_dir(cfg, js: Path) -> Path:
    return cfg["root"] / (cfg.get("claude_review") or {}).get("dir", "data/claude_review") / js.stem


def stage_claude(cfg, parquets, args):
    """3. Claude corrects the transcripts (in a Claude Code session - there is no API key):
    reads Claude's answers (out_NNN.json) into the metadata, and writes in_NNN.json for the clips still to do.
    Clips still to do -> args.stop with what to tell Claude, so nothing is split or published before that."""
    from modules import claude_review as cr

    c = cfg.get("claude_review") or {}
    for js in _existing_jsons(cfg, parquets, "claude"):
        folder = _review_dir(cfg, js)
        print(f"[3 claude] {js}")
        st = cr.apply(js, folder, model=c.get("model", "claude"))
        print(f"  answers read: {st['applied']} clips updated, {st['unchanged']} unchanged | reviewed: "
              f"auto_ok {st['auto_ok']}, needs_manual {st['needs_manual']} | still to do: {st['todo']}")
        for name, err in st["bad_files"].items():
            print(f"  NOT APPLIED {folder.relative_to(cfg['root'])}/{name}: {err} - ask Claude to redo this file")
        if not st["todo"]:
            continue
        todo = cr.prepare(js, folder, batch_size=c.get("batch_size", 100), context_clips=c.get("context_clips", 2))
        rel = folder.relative_to(cfg["root"])
        print(f"  {len(todo)} batch files for Claude: {rel}/{todo[0].name} ... {todo[-1].name}\n"
              "  next: in a Claude Code session, say:\n"
              f'    "Do the Claude review of {rel}: follow prompts/claude_review.txt and write out_NNN.json\n'
              '     for every in_NNN.json that has no answer yet (or whose answer was NOT APPLIED)."\n'
              "  Claude saves each batch into the metadata JSON with: "
              f"python pipeline.py claude --parquet {_parquet_of(cfg, js)}\n"
              f"  when all are done, continue with: python pipeline.py --parquet {_parquet_of(cfg, js)}")
        args.stop = True


def stage_split(cfg, parquets, args):
    """4. After the Claude review: auto_ok clips go on to the dataset, the needs_manual ones are copied
    (WAV + text) to data/manual_correction/<stem>/. Not every clip reviewed yet -> args.stop, nothing changed."""
    from modules.holdback import not_ready, split_json
    from modules.jsonio import read_json

    for js in _existing_jsons(cfg, parquets, "split"):
        print(f"[4 split] {js}")
        why = not_ready(read_json(js))
        if why:
            print(f"  not split yet: {why} - run: python pipeline.py claude --parquet {_parquet_of(cfg, js)}")
            args.stop = True
            continue
        split_json(js, cfg["root"], _manual_dir(cfg))


def _parquet_of(cfg, js: Path) -> str:
    """The source parquet of a metadata JSON, relative to the project root (for the printed commands)."""
    from modules.jsonio import rel_path
    folder = Path(cfg["paths"]["input_parquet"])
    return rel_path((folder.parent if folder.suffix == ".parquet" else folder) / f"{js.stem}.parquet", cfg["root"])


def stage_manual(cfg, args):
    """At the end: every held-back clip not reviewed yet -> one Label Studio import file -> Label Studio."""
    from modules.holdback import clip_files
    from modules.jsonio import read_json
    from modules.labelstudio import build_tasks

    p, ls = cfg["paths"], cfg["labelstudio"]
    files = clip_files(_manual_dir(cfg))
    if not files:
        sys.exit(f"manual: no clips.json in {_manual_dir(cfg)} - the split stage puts them there")
    records = [r for f in files for r in read_json(f)]
    task_file = p["labelstudio_import_dir"] / f"{ls.get('task_file_prefix', '')}manual_correction.json"
    print(f"[M manual] {len(records)} held-back clips from {len(files)} source files")
    build_tasks(None, task_file, cfg["root"], ls["document_root"], records=records,
                model_version=ls.get("model_version", "parakeet-tamil-kili"))
    if args.no_ls_upload:
        return
    import subprocess
    if subprocess.run([sys.executable, str(cfg["root"] / "labelstudio" / "ls_upload.py"), str(task_file)],
                      cwd=cfg["root"]).returncode:
        print(f"  Label Studio upload FAILED (see above). When Label Studio runs: "
              f"python3 labelstudio/ls_upload.py {task_file.relative_to(cfg['root'])}")


def stage_labelstudio(cfg, parquets, args):
    """4, after the split: metadata JSON -> data/labelstudio_import/<task_file_prefix><stem>.json (e.g.
    tanglish-dataset_zhagaram_train-00006-of-00097.json), the same task format as with the LLM: "llm_transcript" =
    Claude's text, "auto_transcript" = Parakeet. auto_ok clips only. It is not uploaded to Label Studio: it is there
    to read; the dataset is built from the metadata JSON. (A Label Studio review of it still works: ls_upload.py.)"""
    from modules.labelstudio import build_tasks

    p, ls = cfg["paths"], cfg["labelstudio"]
    prefix = ls.get("task_file_prefix", "")
    for js in _existing_jsons(cfg, parquets, "labelstudio"):
        print(f"[4 task file] {js}")
        build_tasks(js, p["labelstudio_import_dir"] / f"{prefix}{js.stem}.json", cfg["root"], ls["document_root"],
                    model_version=ls.get("model_version", "parakeet-tamil-kili"))


def stage_dataset(cfg, parquets, args):
    """5. Final parquet parts + NeMo manifest. A source file that went through the split: its auto_ok clips with
    Claude's text, no Label Studio. An older file (no split) or --export: the Label Studio export is applied first."""
    from modules.build_dataset import apply_export, build_dataset, write_summary
    from modules.holdback import route, split_json
    from modules.jsonio import read_json

    p = cfg["paths"]
    if args.limit:  # a test run on the first N rows must never become a published file
        print("[5 dataset] skipped: --limit (test run)")
        args.stop = True
        return
    results = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    if args.manual:
        export = Path(args.export) if args.export else _newest(p["labelstudio_export_dir"])
        print(f"[M dataset --manual] export: {export}")
        return stage_manual_dataset(cfg, export, {**results, "export": str(export)})
    for js in _existing_jsons(cfg, parquets, "dataset"):
        routed = any(route(r) for r in read_json(js))
        print(f"[5 dataset] {js}")
        stats = None
        if args.export or (not routed and args.stage == "dataset"):  # older file, by name: Label Studio review
            export = Path(args.export) if args.export else _newest(p["labelstudio_export_dir"])
            stats = apply_export(export, js)
            print(f"  export {export.name}: {stats['applied']} reviews applied, "
                  f"{stats['unreviewed']} tasks not reviewed yet")
            if routed:  # rejected in Label Studio -> data/manual_correction
                split_json(js, cfg["root"], _manual_dir(cfg))
        elif not all(route(r) for r in read_json(js) if r.get("transcript")):
            print(f"  skipped: Claude has not reviewed every clip yet - run: python pipeline.py --parquet {_parquet_of(cfg, js)}")
            args.stop = True
            continue
        d = cfg.get("dataset", {})
        results["files"][js.stem] = {"review": stats, "dataset": build_dataset(
            js, p["dataset_dir"], cfg["root"], parts_per_file=d.get("parts_per_file", 2),
            single_part_files=d.get("single_part_files"),
            max_parquet_mb=d.get("max_parquet_mb", 400), columns=d.get("columns"), created_by=d.get("created_by"),
            name_prefix=d.get("name_prefix"))}
    write_summary(p["dataset_dir"], results)


def stage_manual_dataset(cfg, export: Path, results: dict):
    """M, at the end: the final manual-correction review -> data/manual_correction/*/clips.json ->
    <prefix>_manual-NNNNNN-of-NNNNNN.parquet."""
    from modules.build_dataset import apply_export, build_manual_dataset, write_summary
    from modules.holdback import clip_files

    files = clip_files(_manual_dir(cfg))
    if not files:
        sys.exit(f"dataset --manual: no clips.json in {_manual_dir(cfg)}")
    for f in files:
        stats = apply_export(export, f)
        print(f"  {f.parent.name}: {stats['applied']} reviews applied, {stats['unreviewed']} not reviewed yet")
    d, folder = cfg.get("dataset", {}), Path(cfg["paths"]["dataset_dir"])
    results["manual"] = build_manual_dataset(
        files, folder, cfg["root"], d.get("name_prefix") or "dataset", max_parquet_mb=d.get("max_parquet_mb", 400),
        columns=d.get("columns"), created_by=d.get("created_by"))
    write_summary(folder, results)


def stage_upload_chain(cfg, parquets, args):
    """6, at the end of 'all' / 'next': upload the parts just built. A failure does not undo anything: the parts
    are ready in data/dataset/ and the printed command sends them later."""
    from modules.build_dataset import part_names

    if args.no_upload:
        print("[6 upload] skipped: --no-upload")
        return
    if not (cfg.get("pipeline") or {}).get("upload", True):
        print("[6 upload] skipped: config pipeline.upload is false")
        return
    d = cfg.get("dataset", {})
    names = [n for q in parquets for n in part_names(Path(q).stem, d.get("parts_per_file", 2), d.get("name_prefix"),
                                                   d.get("single_part_files"))]
    later = " ".join(f"--parquet {q}" for q in parquets[:1]) if len(parquets) == 1 else "(per file: --parquet ...)"
    try:
        stage_upload(cfg, args, files=[Path(cfg["paths"]["dataset_dir"]) / n for n in names])
    except SystemExit as e:
        print(f"{e}\n  upload not finished. The parquet files are ready; send them later with: "
              f"python pipeline.py upload {later}")


def stage_upload(cfg, args, files: list[Path] | None = None):
    """6. data/dataset/*.parquet -> the Hugging Face dataset repos in config.yaml upload.repos.
    --parquet: only that source's parts. --manual: only the <prefix>_manual-* parts."""
    from modules.build_dataset import part_names
    from modules.codeswitch import load_dotenv
    from modules.upload import upload_files

    u, d, folder = cfg.get("upload") or {}, cfg.get("dataset", {}), Path(cfg["paths"]["dataset_dir"])
    repos = [args.repo] if args.repo else u.get("repos") or []
    if not repos:
        sys.exit("upload: no repo - set upload.repos in config.yaml or pass --repo <user>/<repo>")
    if files is not None:
        pass
    elif args.manual:
        files = sorted(folder.glob(f"{d.get('name_prefix') or 'dataset'}_manual-*.parquet"))
    elif args.parquet:
        files = [folder / n for q in list_parquets(args.parquet)
                 for n in part_names(Path(q).stem, d.get("parts_per_file", 2), d.get("name_prefix"),
                                                   d.get("single_part_files"))]
    else:
        files = sorted(folder.glob("*.parquet"))
    missing = [f.name for f in files if not f.exists()]
    if missing or not files:
        sys.exit(f"upload: {', '.join(missing) or 'no .parquet files'} not in {folder} - run the dataset stage first")
    load_dotenv(cfg["root"] / ".env")  # HF_TOKEN
    print("[6 upload]")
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
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "download", "next", *STAGES, *OTHER_STAGES),
                    help="'all' = extract + transcribe + claude + split + dataset + upload (default); "
                         "'next' = download the next source file, then 'all' on it")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--parquet", help="a .parquet file or folder (overrides paths.input_parquet)")
    ap.add_argument("--index", type=int, metavar="N",
                    help="'download' / 'next': take source file number N instead of the next one; --00007 = --index 7")
    ap.add_argument("--limit", type=int, help="extract / fix only the first N rows of each parquet (for testing)")
    llm = ap.add_mutually_exclusive_group()
    llm.add_argument("--backend", choices=BACKENDS,
                     help="fix stage (disconnected): use only this backend instead of the codeswitch.chain "
                          "order; with all / next it also switches the LLM fix on for this run")
    for b in BACKENDS:
        llm.add_argument(f"--{b}", dest="backend", action="store_const", const=b,
                         help=f"fix stage: use only {b} (same as --backend {b})")
    ap.add_argument("--manual", action="store_true",
                    help="dataset / upload: the held-back clips (data/manual_correction), after their final review")
    ap.add_argument("--no-upload", action="store_true",
                    help="'all' / 'next': stop after the parquet parts, do not upload them to Hugging Face")
    ap.add_argument("--no-ls-upload", action="store_true",
                    help="manual: write the import file only, do not upload it to Label Studio")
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
    args.stop = False
    if args.stage == "upload":  # by name it always uploads (pipeline.upload / --no-upload are for the chain)
        return stage_upload(cfg, args)
    if args.stage == "manual":
        return stage_manual(cfg, args)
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

    run = {"extract": stage_extract, "transcribe": stage_transcribe, "fix": stage_fix, "claude": stage_claude,
           "split": stage_split, "labelstudio": stage_labelstudio, "dataset": stage_dataset,
           "upload": stage_upload_chain}
    chain = args.stage in ("all", "next")
    llm_fix = bool((cfg.get("pipeline") or {}).get("llm_fix", False) or args.backend)
    t0 = time.time()
    for name in (STAGES if chain else (args.stage,)):
        if chain and name == "fix" and not llm_fix:
            continue  # the LLM fix is disconnected: Claude corrects the raw transcripts
        if args.stop:  # Claude has not finished / not split yet / test run: nothing is split or published
            print(f"stopped before '{name}' (see the message above)")
            break
        run[name](cfg, parquets, args)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
