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
  "fix_model"         backend/model used

Safety checks on every answer (a failed check -> fallback to the raw text):
  word count within max(2, 20 %) of the raw text, length 0.6-1.6x, every English word of the raw text still there,
  no characters outside Tamil / Latin / digits / basic punctuation.

Backends (config.yaml -> codeswitch.backend), both through the OpenAI-compatible chat API, standard library only:
  gemini   Google AI Studio key in the env var named by api_key_env (default GEMINI_API_KEY)
  ollama   local server, e.g. `ollama pull gemma3:4b`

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

BACKENDS = {
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "model": "gemini-2.5-flash", "api_key_env": "GEMINI_API_KEY", "min_interval_sec": 6.5},
    "ollama": {"url": "http://localhost:11434/v1/chat/completions",
               "model": "gemma3:4b", "api_key_env": None, "min_interval_sec": 0},
}

LATIN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
ALLOWED = re.compile(r"^[஀-௿A-Za-z0-9\s.,?!'\"\-:;()%&/‌‍]*$")
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def prefill_text(r: dict) -> str | None:
    """The text review starts from: the LLM text when it passed the checks, else the raw Parakeet text."""
    if r.get("fix_status") == "ok" and r.get("fixed_transcript"):
        return r["fixed_transcript"]
    return r.get("transcript")


# ---------------------------------------------------------------- LLM client

class LLM:
    def __init__(self, cfg: dict, root: Path):
        backend = cfg.get("backend", "gemini")
        if backend not in BACKENDS:
            raise ValueError(f"codeswitch.backend must be one of {list(BACKENDS)}, got {backend!r}")
        base = {**BACKENDS[backend], **{k: v for k, v in cfg.get(backend, {}).items() if v is not None}}
        self.backend, self.model, self.url = backend, base["model"], base["url"]
        self.min_interval = float(base.get("min_interval_sec", 0))
        self.temperature = cfg.get("temperature", 0)
        self.timeout = cfg.get("timeout_sec", 180)
        self.retries = cfg.get("retries", 5)
        self.extra = base.get("extra_body") or {}
        self.key = None
        if base.get("api_key_env"):
            self.key = os.environ.get(base["api_key_env"])
            if not self.key:
                raise SystemExit(f"codeswitch: set your API key first:  export {base['api_key_env']}=...  "
                                 f"(Google AI Studio -> Get API key)")
        prompt = Path(cfg.get("prompt", "prompts/codeswitch.txt"))
        self.system = (prompt if prompt.is_absolute() else root / prompt).read_text(encoding="utf-8")
        self._last = 0.0

    @property
    def name(self) -> str:
        return f"{self.backend}/{self.model}"

    def chat(self, user: str) -> str:
        body = {"model": self.model, "temperature": self.temperature,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                **self.extra}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        delay = 5.0
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(self.url, json.dumps(body).encode(), headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    pause = float(e.headers.get("Retry-After") or delay)
                    tqdm.write(f"  {self.name}: HTTP {e.code}, waiting {pause:.0f} s ({detail[:120]})")
                    time.sleep(pause)
                    delay = min(delay * 2, 120)
                    continue
                raise RuntimeError(f"{self.name}: HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < self.retries:
                    tqdm.write(f"  {self.name}: {e}, retrying in {delay:.0f} s")
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                hint = "  (is `ollama serve` running?)" if self.backend == "ollama" else ""
                raise RuntimeError(f"{self.name}: {e}{hint}") from None
        raise RuntimeError("unreachable")


def _parse(content: str) -> dict[str, str]:
    """LLM answer -> {id: text}. Tolerates ```json fences and text around the JSON object."""
    s = content.strip()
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
    """-> one result dict per record: {fixed_transcript, fix_status, fix_note, fix_candidate}."""
    payload = {"context_before": context,
               "items": [{"id": str(i + 1), "text": r["transcript"]} for i, r in enumerate(batch)]}
    try:
        answer = _parse(llm.chat(json.dumps(payload, ensure_ascii=False)))
    except (RuntimeError, ValueError) as e:  # ValueError covers bad JSON
        if isinstance(e, RuntimeError) and "HTTP 4" in str(e) and "HTTP 429" not in str(e):
            raise  # bad key / bad model name: stop instead of failing every batch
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
            and (overwrite or r.get("fix_status") in (None, "error"))]
    if limit:
        todo = todo[:limit]
    print(f"  {len(todo)} clips to correct with {llm.name} ({len(records) - len(todo)} done or skipped)")
    bar = tqdm(total=len(todo), unit="clip")
    for context, batch in _batches(records, {r["id"] for r in todo}, batch_size):
        for r, res in zip(batch, _run_batch(llm, context, batch)):
            r.update(res, fix_model=llm.name)
        write_json(metadata_path, records)
        bar.update(len(batch))
    bar.close()
    stats = {s: sum(1 for r in records if r.get("fix_status") == s) for s in ("ok", "fallback", "error")}
    stats["changed"] = sum(1 for r in records if r.get("fix_status") == "ok"
                           and r["fixed_transcript"] != r.get("transcript"))
    print(f"  fix status: {stats}  (fallback = review starts from the raw text; error = retried on the next run)")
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
        for r, res in zip(batch, _run_batch(llm, context, batch)):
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
