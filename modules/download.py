"""Stage 0 - download the next source parquet from Hugging Face into the input folder.

The source repo holds one numbered series (config.yaml download.path_in_repo, {index} = 00000 ... total-1). Each run
fetches one file and saves it under download.save_as. The last finished number is kept in download.state_file:

    {"last_index": 4, "last_file": "zhagaram_train-00004-of-00097.parquet", "downloaded_at": "..."}

The state is written only after the file is complete, so an interrupted download is tried again on the next run.
To fetch one particular file, pass its number (python pipeline.py download --00007). That leaves the state alone, so the
normal order is not disturbed, unless it is the file that was next anyway.
To move the whole series, edit last_index (the next run downloads last_index + 1).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .jsonio import read_json, write_json


def next_index(state_file: Path, start_index: int) -> int:
    """Number of the file to download now: the one after the last finished one, or start_index on the first run."""
    return int(read_json(state_file)["last_index"]) + 1 if state_file.exists() else start_index


def download_next(d: dict, input_dir: str | Path, root: str | Path, index: int | None = None) -> Path | None:
    """Download file number `index`, or the next one of the series when it is None. Returns its path, or None when the
    series is finished."""
    root, input_dir = Path(root), Path(input_dir)
    state_file, total = root / d["state_file"], int(d["total"])
    upcoming = next_index(state_file, int(d.get("start_index", 0)))
    i = upcoming if index is None else index
    if index is not None and not 0 <= index < total:
        raise SystemExit(f"  no file {index:05d}: the series is 00000 ... {total - 1:05d}")
    if i >= total:
        print(f"  all files are downloaded (last one is {total - 1:05d}-of-{total:05d})")
        return None

    numbers = {"index": f"{i:05d}", "total": f"{total:05d}"}
    remote = d["path_in_repo"].format(**numbers)
    target = input_dir / d["save_as"].format(**numbers)
    if target.exists():  # only complete files ever get this name
        print(f"  already there: {target}")
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError

        print(f"  {d['repo']}/{remote}\n  -> {target}")
        # Downloaded next to the input folder and renamed when complete: no stage can pick up a partial file.
        try:
            got = hf_hub_download(d["repo"], remote, repo_type="dataset", local_dir=input_dir.parent / "download_tmp",
                                  token=os.environ.get("HF_TOKEN") or None)  # None = the `hf auth login` token
        except GatedRepoError:
            raise SystemExit(f"  no access: {d['repo']} is a gated dataset.\n"
                             f"  1. accept its terms in the browser: https://huggingface.co/datasets/{d['repo']}\n"
                             "  2. put a token of that same account in .env as HF_TOKEN=hf_... (read access to gated repos)\n"
                             "  3. run this command again") from None
        input_dir.mkdir(parents=True, exist_ok=True)
        Path(got).replace(target)
    size = f"{target.stat().st_size / 2**20:.0f} MB"
    if i == upcoming:
        write_json(state_file, {"last_index": i, "last_file": target.name,
                                "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        print(f"  saved {target.name} ({size}); {total - 1 - i} files left")
    else:  # picked by number: the series continues where it was
        print(f"  saved {target.name} ({size}); the download order is unchanged")
    return target
