"""Stage 3 - LLM clean-up of the Parakeet transcript before review (prompt: prompts/codeswitch.txt).

The LLM gets the raw transcript ("transcript") and returns a corrected one:
  * English words written in Tamil script -> English (ஸோ -> so, பஸ்ல -> bus-ல)
  * clear Tamil spelling mistakes fixed, colloquial Tamil kept
  * punctuation added
It never replaces the raw text: the result goes into new fields of the metadata JSON
  "fixed_transcript"  corrected text (null when the result failed the checks below)
  "fix_status"        ok | fallback (failed a check - review starts from the raw text) | error (no answer; retried
                      on the next run)
  "fix_note"          why it fell back;  "fix_candidate"  the rejected LLM text (to tune the prompt)
  "fix_model"         backend/model that answered (with a fallback chain this can differ from clip to clip)

Safety checks on every answer (a failed check -> fallback to the raw text):
  word count within max(2, 20 %) of the raw text, length 0.6-1.6x, every English word of the raw text still there,
  no characters outside Tamil / Latin / digits / basic punctuation.

Backends, all through the OpenAI-compatible chat API, standard library only. config.yaml -> codeswitch.chain lists
them in order of preference; when one runs out of daily quota (or is down) the next takes over and stays in use,
the preferred one is re-checked with one quick request after a cooldown (see class LLM):
  gemini   Google AI Studio, key in .env as GEMINI_API_KEY
  groq     Groq cloud, key in .env as GROQ_API_KEY
  orcarouter  OrcaRouter (e.g. DeepSeek V4.1 Flash, free tier), key in .env as ORCAROUTER_API_KEY
  gemma    local Gemma 4 12B on this GPU via gemma_server.py (started and stopped automatically)
  ollama   local server on this machine, e.g. `ollama pull qwen3.5:4b`
Keys are read from <project root>/.env (a key exported in the terminal wins).

Clips go in batches of consecutive pieces of one conversation (fewer requests for the free-tier limits, and the
LLM sees the context). Progress is saved after every batch; an interrupted run just continues.

Evaluation (`python pipeline.py fix --eval`): runs the LLM on the clips you already reviewed (needs
`python pipeline.py dataset` first, which copies the reviews into the metadata) without touching the metadata,
and compares raw vs LLM text against your reviewed text. Results: data/eval/codeswitch_<model>.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

from .jsonio import read_json, write_json
from .local_server import LocalServer

BACKENDS = {
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "model": "gemini-2.5-flash", "api_key_env": "GEMINI_API_KEY", "min_interval_sec": 6.5},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions",
             "model": None, "api_key_env": "GROQ_API_KEY", "min_interval_sec": 2.0},
    "orcarouter": {"url": "https://api.orcarouter.ai/v1/chat/completions",
                   "model": None, "api_key_env": "ORCAROUTER_API_KEY", "min_interval_sec": 3.0},
    "gemma": {"url": "http://127.0.0.1:8790/v1/chat/completions",  # gemma_server.py (own venv: venvs/gemma)
              "model": "gemma-4-12B-it", "api_key_env": None, "min_interval_sec": 0, "retries": 1},
    "ollama": {"url": "http://localhost:11434/v1/chat/completions",
               "model": "qwen3.5:4b", "api_key_env": None, "min_interval_sec": 0, "retries": 1},
}
DAILY_QUOTA = re.compile(r"per\s*_?day|daily", re.I)  # Gemini: ...PerDay..., Groq: "tokens per day (TPD)"
LONG_WAIT_SEC = 300  # a 429 asking to wait longer than this is treated like a used-up daily quota

LATIN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
ALLOWED = re.compile(r"^[஀-௿A-Za-z0-9\s.,?!'\"\-:;()%&/‌‍]*$")
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def prefill_text(r: dict) -> str | None:
    """The text review starts from: Claude's text, or the LLM text when it passed the checks, else the raw text."""
    if (r.get("claude_status") or r.get("fix_status") == "ok") and r.get("fixed_transcript"):
        return r["fixed_transcript"]
    return r.get("transcript")


def load_dotenv(path: Path) -> None:
    """Read KEY=value lines from a .env file into os.environ (no extra package needed).

    A variable already set in the terminal wins over the file. Blank lines and # comments are ignored;
    an optional `export ` prefix and surrounding quotes around the value are stripped."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key and not os.environ.get(key):
            os.environ[key] = value


# ---------------------------------------------------------------- LLM client

class BackendConfigError(RuntimeError):
    """Bad key, unknown model, wrong URL...: stop the run instead of failing every batch."""


class BackendsExhausted(Exception):
    """Every backend in the chain is out of quota (or keeps failing): stop; finished clips are already saved."""


class RequestTooLarge(Exception):
    """A backend refused the request as too large for its limits (Groq free tier: tokens per minute).
    _run_batch splits the batch in half and tries again; a single clip that is still too large goes down the chain."""


class _Unavailable(Exception):
    """One backend could not answer this batch. daily=True: its daily quota is used up (skip it for this run).
    too_large=True: this request is bigger than the backend accepts - retrying the same request never helps.
    busy=True: overloaded / rate-limited / offline (503, 429, timeouts) - put it on a cooldown, try again later."""

    def __init__(self, msg: str, daily: bool = False, too_large: bool = False, busy: bool = False):
        super().__init__(msg)
        self.daily = daily
        self.too_large = too_large
        self.busy = busy


def _seconds(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None  # missing, or an HTTP date


class _Backend:
    """One entry of codeswitch.chain: an OpenAI-compatible chat endpoint with its own rate limit and retries."""

    def __init__(self, kind: str, base: dict, cfg: dict):
        self.kind, self.model, self.url = kind, base.get("model"), base["url"]
        self.key_env = base.get("api_key_env")
        self.key = os.environ.get(self.key_env) if self.key_env else None
        self.min_interval = float(base.get("min_interval_sec", 0))
        self.timeout = base.get("timeout_sec", cfg.get("timeout_sec", 180))
        self.retries = base.get("retries", cfg.get("retries", 5))
        # retries on 5xx / timeouts while another backend is still left to try (waiting rarely helps an overload)
        self.busy_retries = base.get("busy_retries", cfg.get("busy_retries", 1))
        self.extra = dict(base.get("extra_body") or {})
        if base.get("thinking") is not None:  # gemma_server.py: off | budget | full (YAML reads a bare off as false)
            mode = base["thinking"]
            self.extra["thinking"] = "off" if mode is False else str(mode).lower()
            if base.get("thinking_budget"):
                self.extra["thinking_budget"] = int(base["thinking_budget"])
        self.exhausted = False  # daily quota used up: skipped for the rest of this run
        self.cooldown_until = 0.0  # overloaded / down: skipped until this time.time()
        self.last = 0.0
        self.server: LocalServer | None = None  # gemma: started when the chain first needs it

    @property
    def name(self) -> str:
        # Gemma's thinking mode is part of the name: fix_model records it, and --eval keeps one cache per mode
        mode = self.extra.get("thinking")
        return f"{self.kind}/{self.model}" + (f"+{mode}" if mode and mode != "off" else "")


class LLM:
    """The chain of backends from config.yaml (codeswitch.chain), in order of preference.

    Sticky: every batch starts at the backend that answered the last one (not at the top of the chain).
    429 per-minute limit -> wait and retry (`retries`); 5xx / timeouts -> `busy_retries` while another backend is
      left, then that backend goes on a cooldown (`cooldown_sec`) and the next one answers.
    A preferred backend whose cooldown is over gets ONE quick try (no retries) on the next batch: it answers ->
      the run switches back to it; it fails -> another cooldown, the batch goes on to the current backend.
    429 daily quota (or a very long Retry-After) -> that backend is skipped for the rest of the run.
    Other 4xx (bad key, unknown model) -> BackendConfigError: the run stops, fix config.yaml / .env.
    All backends out of quota, or 3 batches in a row failed on all of them -> BackendsExhausted: the run stops."""

    def __init__(self, cfg: dict, root: Path):
        chain = cfg.get("chain") or [cfg.get("backend", "gemini")]
        chain = [chain] if isinstance(chain, str) else list(chain)
        unknown = [k for k in chain if k not in BACKENDS]
        if unknown:
            raise ValueError(f"codeswitch.chain: unknown backend(s) {unknown}, choose from {list(BACKENDS)}")
        load_dotenv(Path(root) / ".env")  # <project root>/.env; a key exported in the terminal still wins
        self.backends: list[_Backend] = []
        for kind in chain:
            base = {**BACKENDS[kind], **{k: v for k, v in (cfg.get(kind) or {}).items() if v is not None}}
            key_env = base.get("api_key_env")
            if key_env and not os.environ.get(key_env):
                msg = f"no API key - put {key_env}=... in {Path(root) / '.env'} (or export it in the terminal)"
                if len(chain) == 1:
                    raise SystemExit(f"codeswitch: {kind}: {msg}")
                print(f"  codeswitch: skipping {kind}: {msg}")
                continue
            # several models of one provider: each has its own daily quota, so each is its own step in the chain.
            # An entry is a model name, or {model: ..., min_interval_sec: ...} to override settings for that model.
            models = base.pop("models", None) or [base.get("model")]
            for m in models:
                b = _Backend(kind, {**base, **(m if isinstance(m, dict) else {"model": m})}, cfg)
                if not b.model:
                    raise SystemExit(f"codeswitch: set codeswitch.{kind}.model (or models) in config.yaml")
                server = base.get("server") or {}
                if server.get("auto_start"):
                    b.server = LocalServer(server, b.url, Path(root))
                self.backends.append(b)
        if not self.backends:
            raise SystemExit("codeswitch: no usable backend in codeswitch.chain (see the messages above)")
        self.current = self.backends[0]
        self.cooldown = float(cfg.get("cooldown_sec", 900))
        self.temperature = cfg.get("temperature", 0)
        prompt = Path(cfg.get("prompt", "prompts/codeswitch.txt"))
        self.system = (prompt if prompt.is_absolute() else root / prompt).read_text(encoding="utf-8")
        self._failed_batches = 0
        if len(self.backends) > 1:
            print("  LLM chain: " + " -> ".join(b.name for b in self.backends))

    @property
    def name(self) -> str:
        """The backend that answered last (recorded as fix_model on every clip)."""
        return self.current.name

    def close(self) -> None:
        """Stop the local server if this run started it (frees the GPU). Call it when the stage ends."""
        for b in self.backends:
            if b.server and b.server.stop():
                tqdm.write(f"  {b.name}: server stopped, GPU memory is free")

    def _order(self) -> list[tuple[_Backend, bool]]:
        """(backend, probe) in the order to try for this batch:
        1. preferred backends (before the current one) whose cooldown is over - probe=True: one quick try
        2. the current backend and the ones after it that are not cooling down
        3. only when 2 is empty: everything left, cooling down or not (last resort, full retries)."""
        now = time.time()
        cur = self.backends.index(self.current)
        ready = [b for b in self.backends if not b.exhausted and b.cooldown_until <= now]
        order = [(b, b in self.backends[:cur]) for b in ready]
        if not any(not probe for _, probe in order):  # no regular backend left: no point in quick tries
            order = [(b, False) for b in ready]
            order += [(b, False) for b in self.backends if not b.exhausted and b.cooldown_until > now]
        return order

    def chat(self, user: str, can_split: bool = False) -> str:
        """can_split: the caller can split this batch - a 'request too large' answer then raises RequestTooLarge
        (same backend, smaller requests) instead of moving on to the next backend."""
        errors = []
        order = self._order()
        for i, (b, probe) in enumerate(order):
            last = i == len(order) - 1  # nothing to fall back on: spend the full retries
            retries = 0 if probe else b.retries
            busy = 0 if probe else (b.retries if last else min(b.busy_retries, b.retries))
            try:
                answer = self._call(b, user, retries, busy)
            except _Unavailable as e:
                errors.append(f"{b.name}: {e}")
                if e.too_large and can_split:
                    tqdm.write(f"  {b.name}: request too large - splitting the batch in half")
                    raise RequestTooLarge(str(e)) from None
                if e.daily:
                    b.exhausted = True
                    tqdm.write(f"  {b.name}: daily quota used up - skipped for the rest of this run")
                elif e.busy:
                    b.cooldown_until = time.time() + self.cooldown
                    what = "still unavailable" if probe else "unavailable"
                    tqdm.write(f"  {b.name}: {what} ({e}) - not tried again for {self.cooldown / 60:.0f} min")
                else:
                    tqdm.write(f"  {b.name}: {e} - trying the next backend for this batch")
                continue
            if b is not self.current:
                tqdm.write(f"  {'back to' if probe else 'now using'} {b.name}")
                self.current = b
            b.cooldown_until = 0.0
            self._failed_batches = 0
            return answer
        if all(b.exhausted for b in self.backends):
            raise BackendsExhausted("every backend in codeswitch.chain is out of quota (" + "; ".join(errors) + ")")
        self._failed_batches += 1
        if self._failed_batches >= 3:
            raise BackendsExhausted("3 batches in a row failed on every backend (" + "; ".join(errors) + ")")
        raise RuntimeError("every backend failed for this batch (" + "; ".join(errors) + ")")

    def _call(self, b: _Backend, user: str, retries: int, busy_retries: int) -> str:
        """retries: for 429 (per-minute limit); busy_retries: for 5xx / timeouts / connection errors."""
        body = {"model": b.model, "temperature": self.temperature,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                **b.extra}
        # an explicit User-Agent: Groq's Cloudflare blocks urllib's default one (HTTP 403, error code 1010)
        headers = {"Content-Type": "application/json", "User-Agent": "parakeet-tamil-kili/1.0"}
        if b.key:
            headers["Authorization"] = f"Bearer {b.key}"
        delay, tries = 5.0, 0
        while True:
            wait = b.min_interval - (time.time() - b.last)
            if wait > 0:
                time.sleep(wait)
            b.last = time.time()
            if b.server:
                had = b.server.proc
                problem = b.server.ensure()
                if problem:
                    raise _Unavailable(problem, busy=True)
                if b.server.proc is not had:
                    tqdm.write(f"  {b.name}: server started (the first answer takes 1-2 min: the model is loading)")
            req = urllib.request.Request(b.url, json.dumps(body).encode(), headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=b.timeout) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")  # whole body: the quota type can be far down
                short = " ".join(detail.split())[:200]
                retry_after = _seconds(e.headers.get("Retry-After"))
                if e.code == 413 or "request too large" in detail.lower():  # waiting never helps: no retries
                    raise _Unavailable(f"HTTP {e.code} request too large", too_large=True) from None
                if e.code == 402:  # paid API out of credit: like a used-up quota, the next backend takes over
                    raise _Unavailable(f"HTTP 402 out of credit ({short})", daily=True) from None
                if e.code == 429 and (DAILY_QUOTA.search(detail) or (retry_after or 0) > LONG_WAIT_SEC):
                    raise _Unavailable(f"HTTP 429 daily quota ({short})", daily=True) from None
                if e.code in (429, 500, 502, 503, 504):
                    if tries < (retries if e.code == 429 else busy_retries):
                        tries += 1
                        pause = retry_after or delay
                        tqdm.write(f"  {b.name}: HTTP {e.code}, waiting {pause:.0f} s ({short[:120]})")
                        time.sleep(pause)
                        delay = min(delay * 2, 120)
                        continue
                    raise _Unavailable(f"HTTP {e.code} after {tries} retries", busy=True) from None
                if "json_validate_failed" in detail or "failed to generate json" in detail.lower():
                    raise _Unavailable(f"HTTP {e.code}: no valid JSON in the answer") from None  # Groq JSON mode
                raise BackendConfigError(f"{b.name}: HTTP {e.code}: {short}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if tries < busy_retries:
                    tries += 1
                    tqdm.write(f"  {b.name}: {e}, retrying in {delay:.0f} s")
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                hint = {"ollama": " (is Ollama running? `ollama serve`)",
                        "gemma": " (see data/gemma_server.log)"
                        }.get(b.kind, "")
                raise _Unavailable(f"{e}{hint}", busy=True) from None


def _parse(content: str) -> dict[str, str]:
    """LLM answer -> {id: text}. Tolerates ```json fences and text around the JSON object."""
    s = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()  # reasoning models that still "think"
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    if not s.startswith("{"):
        a, b = s.find("{"), s.rfind("}")
        s = s[a:b + 1] if a >= 0 < b else s
    items = json.loads(s).get("items", [])
    return {str(i.get("id")): i.get("text") for i in items if isinstance(i, dict) and isinstance(i.get("text"), str)}


# ---------------------------------------------------------------- checks

def check(raw: str, fixed: str) -> str | None:
    """None when the LLM text is acceptable, else the reason it is not."""
    fixed = fixed.strip()
    if not fixed:
        return "empty"
    bad = sorted({c for c in fixed if not ALLOWED.match(c) and c not in raw})
    if bad:
        return f"unexpected characters {''.join(bad)!r}"
    nr, nf = len(raw.split()), len(fixed.split())
    if abs(nf - nr) > max(2, 0.2 * nr):
        return f"word count {nr} -> {nf}"
    ratio = len(fixed) / max(1, len(raw))
    if not 0.6 <= ratio <= 1.6:
        return f"length ratio {ratio:.2f}"
    lost = {w.lower() for w in LATIN_WORD.findall(raw)} - {w.lower() for w in LATIN_WORD.findall(fixed)}
    if lost:
        return f"English words changed or dropped: {', '.join(sorted(lost)[:5])}"
    return None


# ---------------------------------------------------------------- batching

def _batches(records: list[dict], todo_ids: set, size: int):
    """Consecutive todo records of one conversation, at most `size`; with the raw text of the piece before."""
    batch, prev_text, prev_conv = [], "", None
    context = ""
    for r in records:
        conv = r.get("metadata", {}).get("conversation_id")
        if r["id"] in todo_ids:
            if batch and (conv != prev_conv or len(batch) >= size):
                yield context, batch
                batch = []
            if not batch:
                context = prev_text if conv == prev_conv else ""
            batch.append(r)
        elif batch:
            yield context, batch
            batch = []
        prev_text, prev_conv = r.get("transcript") or "", conv
    if batch:
        yield context, batch


def _run_batch(llm: LLM, context: str, batch: list[dict]) -> list[dict]:
    """-> one result dict per record: {fixed_transcript, fix_status, fix_note, fix_candidate}.
    A backend that finds the request too large gets the batch in two halves (recursively); a single clip that is
    still too large goes to the next backend in the chain (in the end the local model)."""
    payload = {"context_before": context,
               "items": [{"id": str(i + 1), "text": r["transcript"]} for i, r in enumerate(batch)]}
    try:
        answer = _parse(llm.chat(json.dumps(payload, ensure_ascii=False), can_split=len(batch) > 1))
    except RequestTooLarge:
        mid = len(batch) // 2  # the halves are consecutive clips: the right half's context is the clip before it
        return (_run_batch(llm, context, batch[:mid]) +
                _run_batch(llm, batch[mid - 1].get("transcript") or "", batch[mid:]))
    except BackendConfigError:
        raise  # bad key / bad model name: stop instead of failing every batch
    except (RuntimeError, ValueError) as e:  # ValueError covers bad JSON
        tqdm.write(f"  batch failed: {e}")
        return [{"fixed_transcript": None, "fix_status": "error", "fix_note": str(e)[:300], "fix_candidate": None}
                for _ in batch]
    out = []
    for i, r in enumerate(batch):
        text = answer.get(str(i + 1))
        if text is None:
            out.append({"fixed_transcript": None, "fix_status": "error", "fix_note": "missing in LLM answer",
                        "fix_candidate": None})
            continue
        text = " ".join(text.translate(QUOTES).split())
        why = check(r["transcript"], text)
        out.append({"fixed_transcript": None if why else text, "fix_status": "fallback" if why else "ok",
                    "fix_note": why, "fix_candidate": text if why else None})
    return out


# ---------------------------------------------------------------- stage

def fix_json(llm: LLM, metadata_path: str | Path, batch_size: int = 15, limit: int | None = None,
             overwrite: bool = False) -> dict:
    metadata_path = Path(metadata_path)
    records = read_json(metadata_path)
    todo = [r for r in records if r.get("transcript") and not r.get("review_status")  # reviewed: nothing to fix
            and not r.get("claude_status")  # never overwrite Claude's text
            and (overwrite or r.get("fix_status") in (None, "error"))]
    if limit:
        todo = todo[:limit]
    print(f"  {len(todo)} clips to correct with {llm.name} ({len(records) - len(todo)} done or skipped)")
    bar = tqdm(total=len(todo), unit="clip")
    stopped = None
    for context, batch in _batches(records, {r["id"] for r in todo}, batch_size):
        try:
            results = _run_batch(llm, context, batch)
        except BackendsExhausted as e:
            stopped = str(e)
            break
        for r, res in zip(batch, results):
            r.update(res, fix_model=llm.name)
        write_json(metadata_path, records)
        bar.update(len(batch))
    bar.close()
    stats = {s: sum(1 for r in records if r.get("fix_status") == s) for s in ("ok", "fallback", "error")}
    stats["changed"] = sum(1 for r in records if r.get("fix_status") == "ok"
                           and r["fixed_transcript"] != r.get("transcript"))
    print(f"  fix status: {stats}  (fallback = review starts from the raw text; error = retried on the next run)")
    if stopped:
        raise SystemExit(f"fix stopped: {stopped}\n"
                         f"  finished clips are saved - run the same command again later to continue")
    return stats


# ---------------------------------------------------------------- evaluation

def _norm(text: str) -> list[str]:
    text = re.sub(r"[.,?!;:\"()]", " ", (text or "").lower().replace("-", " "))
    return text.split()


def _dist(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def evaluate(llm: LLM, metadata_path: str | Path, eval_dir: str | Path, batch_size: int = 15) -> dict:
    """LLM on the reviewed clips (cached per model, metadata untouched); raw vs LLM text against the reviewed text."""
    metadata_path, eval_dir = Path(metadata_path), Path(eval_dir)
    records = read_json(metadata_path)
    gold = [r for r in records if r.get("review_status") in ("correct", "corrected")
            and (r.get("reviewed_transcript") or "").strip() and r.get("transcript")]
    if not gold:
        raise SystemExit("eval: no reviewed clips in the metadata - put the Label Studio export in "
                         "data/labelstudio_export/ and run `python pipeline.py dataset` first")
    safe = re.sub(r"[^A-Za-z0-9.]+", "_", llm.name)
    cache_path = eval_dir / f"codeswitch_{metadata_path.stem}_{safe}.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    todo = {r["id"] for r in gold if cache.get(r["id"], {}).get("fix_status") in (None, "error")}
    print(f"  eval: {len(gold)} reviewed clips, {len(todo)} to run with {llm.name} (cache {cache_path})")
    bar = tqdm(total=len(todo), unit="clip")
    for context, batch in _batches(records, todo, batch_size):
        try:
            results = _run_batch(llm, context, batch)
        except BackendsExhausted as e:
            raise SystemExit(f"eval stopped: {e}\n  results so far are cached - run it again later to continue")
        for r, res in zip(batch, results):
            cache[r["id"]] = res
        write_json(cache_path, cache)
        bar.update(len(batch))
    bar.close()

    tot = {"raw_w": 0, "fix_w": 0, "raw_c": 0, "fix_c": 0, "words": 0, "chars": 0}
    better = worse = same = 0
    rows = []
    for r in gold:
        res = cache.get(r["id"], {})
        fixed = res.get("fixed_transcript") if res.get("fix_status") == "ok" else r["transcript"]
        ref_w, raw_w, fix_w = _norm(r["reviewed_transcript"]), _norm(r["transcript"]), _norm(fixed)
        ref_c, raw_c, fix_c = " ".join(ref_w), " ".join(raw_w), " ".join(fix_w)
        dw_raw, dw_fix = _dist(raw_w, ref_w), _dist(fix_w, ref_w)
        dc_raw, dc_fix = _dist(raw_c, ref_c), _dist(fix_c, ref_c)
        tot["raw_w"] += dw_raw; tot["fix_w"] += dw_fix; tot["raw_c"] += dc_raw; tot["fix_c"] += dc_fix
        tot["words"] += len(ref_w); tot["chars"] += len(ref_c)
        better += dc_fix < dc_raw; worse += dc_fix > dc_raw; same += dc_fix == dc_raw
        rows.append({"id": r["id"], "fix_status": res.get("fix_status"), "fix_note": res.get("fix_note") or "",
                     "cer_raw": round(dc_raw / max(1, len(ref_c)), 4), "cer_llm": round(dc_fix / max(1, len(ref_c)), 4),
                     "raw": r["transcript"], "llm": res.get("fixed_transcript") or res.get("fix_candidate") or "",
                     "reviewed": r["reviewed_transcript"]})
    csv_path = cache_path.with_suffix(".csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel shows Tamil correctly
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    st = {s: sum(1 for r in gold if cache.get(r["id"], {}).get("fix_status") == s) for s in ("ok", "fallback", "error")}
    res = {"model": llm.name, "clips": len(gold), "fix_status": st,
           "wer_raw": tot["raw_w"] / max(1, tot["words"]), "wer_llm": tot["fix_w"] / max(1, tot["words"]),
           "cer_raw": tot["raw_c"] / max(1, tot["chars"]), "cer_llm": tot["fix_c"] / max(1, tot["chars"]),
           "clips_better": better, "clips_worse": worse, "clips_same": same, "csv": str(csv_path)}
    print(f"  {llm.name} on {len(gold)} reviewed clips (lowercase, punctuation ignored), against your reviewed text:")
    print(f"    WER  raw {res['wer_raw']:.1%}  ->  LLM {res['wer_llm']:.1%}")
    print(f"    CER  raw {res['cer_raw']:.1%}  ->  LLM {res['cer_llm']:.1%}")
    print(f"    clips closer to your text: {better}, further: {worse}, same: {same}   fix status: {st}")
    print(f"    side by side: {csv_path}")
    return res
