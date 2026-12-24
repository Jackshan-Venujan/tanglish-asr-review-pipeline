#!/usr/bin/env python3
"""One command: Label Studio import file(s) -> ready-to-review Label Studio project(s).

For each data/labelstudio_import/<name>.json (e.g. tanglish-dataset_zhagaram_train-00003-of-00097.json) it:
  1. creates a project named <name>  (reuses it if it exists but is still empty)
  2. sets the labeling interface from labelstudio/label_config.xml
  3. turns on "Use predictions to prelabel tasks" (model version from config.yaml)
  4. adds Local files storage for the audio folder the tasks point to (no Sync - tasks come from the JSON)
  5. imports the tasks

A project that already has tasks is skipped, so running it again never duplicates work.

Usage (on the HPC, from Parakeet_Tamil_Kili, Label Studio running):
  python3 labelstudio/ls_upload.py                 # every file in data/labelstudio_import/
  python3 labelstudio/ls_upload.py 00003           # only files whose name contains 00003
  python3 labelstudio/ls_upload.py path/to/file.json

Needs in .env (once):
  LABEL_STUDIO_TOKEN=<Account & Settings > Personal Access Token>   (refreshed on every run: no expiry problem)
  LABEL_STUDIO_URL=http://localhost:8090                             (optional, this is the default)
A legacy token (no dots) also works if legacy tokens are enabled in the organization.

Standard library only: runs with any python3 (no venv needed).
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
IMPORT_DIR = ROOT / "data" / "labelstudio_import"
LABEL_CONFIG = ROOT / "labelstudio" / "label_config.xml"
TITLE_MAX = 50  # Label Studio's PROJECT_TITLE_MAX_LEN


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("'\"")
        if key and not os.environ.get(key):
            os.environ[key] = value


def config_value(key: str, default: str) -> str:
    """Read one 'key: value' line from config.yaml (no yaml package needed)."""
    m = re.search(rf"^\s*{key}:\s*([^\s#]+)", (ROOT / "config.yaml").read_text(), re.M)
    return m.group(1) if m else default


class LabelStudio:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        if token.count(".") == 2:  # Personal Access Token (JWT refresh token) -> fresh access token
            access = self._call("POST", "/api/token/refresh/", {"refresh": token}, auth=None)["access"]
            self.auth = f"Bearer {access}"
        else:  # legacy token
            self.auth = f"Token {token}"

    def _call(self, method: str, path: str, body=None, auth: str | None = "self"):
        headers = {"Content-Type": "application/json"}
        if auth == "self":
            headers["Authorization"] = self.auth
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:800]
            hint = ""
            if e.code == 401:
                hint = ("\n  -> token rejected: create a new Personal Access Token (Account & Settings) and put it "
                        "in .env as LABEL_STUDIO_TOKEN")
            sys.exit(f"Label Studio {method} {path} -> HTTP {e.code}: {detail}{hint}")
        except urllib.error.URLError as e:
            sys.exit(f"Cannot reach Label Studio at {self.url} ({e.reason}). Is it running? "
                     f"(tmux attach -t ls) Wrong port? Set LABEL_STUDIO_URL in .env")

    def get(self, path):
        return self._call("GET", path)

    def post(self, path, body):
        return self._call("POST", path, body)

    def patch(self, path, body):
        return self._call("PATCH", path, body)

    def projects(self) -> list[dict]:
        out = self.get("/api/projects/?page_size=10000")
        return out["results"] if isinstance(out, dict) else out


def audio_dirs(tasks: list[dict]) -> list[Path]:
    """The folder(s) the tasks' audio URLs (/data/local-files/?d=<rel path>) point to. One for a normal project;
    the final manual-correction project has one per source file."""
    doc_root = (ROOT / config_value("document_root", ".")).resolve()
    dirs = set()
    for t in tasks:
        q = parse_qs(urlparse(t["data"]["audio"]).query)
        dirs.add(str((doc_root / unquote(q["d"][0])).parent))
    missing = [d for d in dirs if not Path(d).is_dir()]
    if missing:
        sys.exit(f"Audio folder not found: {missing[0]}")
    return [Path(d) for d in sorted(dirs)]


def upload(ls: LabelStudio, file: Path, existing: dict[str, dict], label_config: str, model_version: str) -> None:
    title = file.stem
    print(f"\n== {title}")
    if len(title) > TITLE_MAX:
        sys.exit(f"Project name is {len(title)} chars, Label Studio allows {TITLE_MAX}: {title}")
    tasks = json.loads(file.read_text())
    if not tasks:
        print("  no tasks in the file - skipped")
        return
    folders = audio_dirs(tasks)

    project = existing.get(title)
    if project and project.get("task_number", 0) > 0:
        print(f"  project already has {project['task_number']} tasks - skipped (nothing changed)")
        print(f"  {ls.url}/projects/{project['id']}/")
        return
    # model_version is set only after the import: Label Studio refuses a version no prediction has yet
    settings = {"title": title, "label_config": label_config, "show_collab_predictions": True}
    if project:
        pid = project["id"]
        ls.patch(f"/api/projects/{pid}/", settings)
        print(f"  reusing empty project {pid}; labeling setup from {LABEL_CONFIG.name}")
    else:
        pid = ls.post("/api/projects/", settings)["id"]
        print(f"  project {pid} created; labeling setup from {LABEL_CONFIG.name}")

    storages = ls.get(f"/api/storages/localfiles/?project={pid}")
    for folder in folders:
        if any(Path(s.get("path") or "") == folder for s in storages):
            print(f"  audio storage already set: {folder}")
        else:
            ls.post("/api/storages/localfiles/", {"project": pid, "title": "audio", "path": str(folder),
                                                  "use_blob_urls": False})
            print(f"  audio storage added (no Sync): {folder}")

    result = ls.post(f"/api/projects/{pid}/import", tasks)
    n = result.get("task_count", "?")
    print(f"  imported {n} tasks ({result.get('prediction_count', '?')} pre-filled)")
    if result.get("prediction_count"):
        ls.patch(f"/api/projects/{pid}/", {"show_collab_predictions": True, "model_version": model_version})
        print(f"  'Use predictions to prelabel tasks' on, version '{model_version}'")
    print(f"  open: {ls.url}/projects/{pid}/")


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ.get("LABEL_STUDIO_TOKEN")
    if not token:
        sys.exit("Put LABEL_STUDIO_TOKEN=<Personal Access Token> in .env "
                 "(Label Studio > avatar > Account & Settings > Personal Access Token > Create)")
    url = os.environ.get("LABEL_STUDIO_URL", "http://localhost:8090")

    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg.endswith(".json"):
        files = [Path(arg).resolve()]
    else:
        files = sorted(f for f in IMPORT_DIR.glob("*.json") if arg in f.name)
    if not files:
        sys.exit(f"No import files{f' matching {arg!r}' if arg else ''} in {IMPORT_DIR} "
                 f"(run: python pipeline.py labelstudio)")

    ls = LabelStudio(url, token)
    existing = {p["title"]: p for p in ls.projects()}
    label_config = LABEL_CONFIG.read_text()
    model_version = config_value("model_version", "parakeet-tamil-kili")
    for f in files:
        upload(ls, f, existing, label_config, model_version)


if __name__ == "__main__":
    main()
