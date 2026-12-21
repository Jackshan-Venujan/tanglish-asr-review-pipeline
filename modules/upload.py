"""Stage 8 - upload the final parquet files to Hugging Face.

Only the .parquet files directly in data/dataset/ are sent; manifest.jsonl holds local paths and stays here.
A file that is already in the repo with the same content is not sent again; one with the same name is replaced.
The repos are listed in config.yaml (upload.repos) and must already exist. The token is HF_TOKEN from .env.
"""
from __future__ import annotations

import os
from pathlib import Path


def _can_write(who: dict, repo: str) -> bool:
    """Does the token (whoami answer) list write access to this repo or its owner?"""
    token = who.get("auth", {}).get("accessToken", {})
    if token.get("role") != "fineGrained":
        return token.get("role") != "read"
    return any("repo.write" in s.get("permissions", []) and s.get("entity", {}).get("name") in (repo, repo.split("/")[0])
               for s in token.get("fineGrained", {}).get("scoped", []))


def upload_files(files: list[Path], repos: list[str], path_in_repo: str = "", dry_run: bool = False) -> None:
    """Upload `files` to each dataset repo, one commit per file. A repo that fails does not
    stop the others; the run then ends with an error. dry_run: check token and repos, send nothing."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)  # None = the `hf auth login` token, if there is one
    try:
        who = api.whoami()
        print(f"  logged in as {who['name']}")
    except Exception as e:  # no token, wrong token, no network
        raise SystemExit(f"  Hugging Face login failed: {e}\n"
                         "  check HF_TOKEN=hf_... in .env (a token with WRITE access to the repos)") from None
    for f in files:
        print(f"  {f.name}  {f.stat().st_size / 2**20:.0f} MB")

    failed = []
    for repo in repos:
        url = f"https://huggingface.co/datasets/{repo}"
        if not _can_write(who, repo):  # only a warning: the server decides
            print(f"  WARNING: HF_TOKEN does not list WRITE access to {repo} - change it at "
                  "https://huggingface.co/settings/tokens")
        try:
            api.repo_info(repo, repo_type="dataset")  # a clear error before reading hundreds of MB
            if dry_run:
                print(f"  dry run: repo found, nothing sent: {url}")
                continue
            print(f"  -> {url}")
            for f in files:  # one commit per file, so each commit message names its own parquet
                api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=f,
                                path_in_repo="/".join(x for x in (path_in_repo.strip("/"), f.name) if x),
                                commit_message=f"Upload {f.name}")
            print(f"  uploaded {len(files)} files: {url}/tree/main")
        except HfHubHTTPError as e:
            failed.append(repo)
            print(f"  FAILED {repo}: {e}\n  the repo must exist and HF_TOKEN needs WRITE access to it")
    if failed:
        raise SystemExit(f"  not uploaded to: {', '.join(failed)}")
