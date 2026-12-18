"""Local Gemma 4 for the fix stage: a small OpenAI-compatible chat server (POST /v1/chat/completions).

The fix stage's fallback chain (config.yaml -> codeswitch.chain, backend "gemma") talks to it like to any cloud API.
It runs in its own venv (venvs/gemma: torch + transformers >= 5.27): the kili venv's transformers is too old for
gemma-4 ("gemma4_unified"), and upgrading it there could break NeMo.

  ~/venujan/tanglish-train-data/venvs/gemma/bin/python gemma_server.py            # leave it running in a terminal
  ~/venujan/tanglish-train-data/venvs/gemma/bin/python gemma_server.py --preload  # load the model right away

GPU memory: the model (~23 GB, bf16) is loaded on the FIRST request, not at start-up, and unloaded again after
--idle-min minutes without requests. So while Gemini / DeepSeek / Groq are answering, the server holds no GPU memory,
and transcription can use the GPU. Out of GPU memory -> HTTP 503 (the fix stage puts it on a cooldown, moves on).

Thinking, set per request ("thinking" / "thinking_budget": config.yaml -> codeswitch.gemma) or with --thinking:
  off     answers straight away (fastest, ~11 s per batch of 6)
  budget  thinks for at most --thinking-budget tokens (default 1000), then the thought is closed and it must answer
  full    thinks up to --full-thinking-max tokens (8000) - very slow (minutes per clip): use --batch-size 1
The thought is returned separately as reasoning_content, never mixed into the answer. Temperature 0 -> greedy decoding. response_format is ignored:
the prompt already asks for JSON and the fix stage's parser tolerates text around it.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # long outputs: less fragmentation

ANSWER_END = [1, 106, 50]  # <eos>, <turn|>, <|tool_response> (generation_config.json)
THOUGHT_END = 101          # <channel|>: closes the thought
FORCE_CLOSE = [107, 101]   # "\n<channel|>": appended when the thinking budget runs out
MODES = ("off", "budget", "full")
DEFAULT_MODEL = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-12B-it"


def resolve(path: Path) -> Path:
    """A Hugging Face cache folder (models--org--name) -> its current snapshot; any other folder as it is."""
    ref = path / "refs" / "main"
    return path / "snapshots" / ref.read_text().strip() if ref.is_file() else path


class Gemma:
    def __init__(self, path: Path, name: str, idle_sec: float, full_thinking_max: int):
        self.path, self.name, self.idle_sec = path, name, idle_sec
        self.full_thinking_max = full_thinking_max
        self.model = self.tokenizer = None
        self.lock = threading.Lock()  # one generation at a time (one GPU)
        self.last_used = time.time()
        threading.Thread(target=self._unload_when_idle, daemon=True).start()

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForMultimodalLM, AutoTokenizer
        t = time.time()
        print(f"loading {self.path} ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)  # text only: no image/audio processor needed
        self.model = AutoModelForMultimodalLM.from_pretrained(self.path, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        print(f"loaded in {time.time() - t:.0f} s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
              flush=True)

    def unload(self, why: str):
        if self.model is None:
            return
        import torch
        self.model = self.tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        print(f"model unloaded ({why})", flush=True)

    def _unload_when_idle(self):
        while True:
            time.sleep(30)
            if self.model is not None and time.time() - self.last_used > self.idle_sec:
                with self.lock:
                    if time.time() - self.last_used > self.idle_sec:
                        self.unload(f"idle {self.idle_sec / 60:.0f} min")

    def chat(self, messages: list[dict], temperature: float, answer_tokens: int, mode: str,
             budget: int) -> tuple[str, str, int, int, bool]:
        """mode off | budget | full -> (answer, thinking text, input tokens, output tokens, thought cut short).

        budget: the model thinks for at most `budget` tokens; if it has not finished by then, the thought is closed
        for it (<channel|>) and it must answer. full: up to --full-thinking-max tokens of thought."""
        import torch
        with self.lock:
            self.last_used = time.time()
            self.load()
            inputs = self.tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
                enable_thinking=mode != "off").to(self.model.device)
            n_in = inputs["input_ids"].shape[-1]
            sample = temperature > 0
            gen = {"do_sample": sample}
            gen.update({"temperature": temperature} if sample else {"top_p": None, "top_k": None, "temperature": None})
            cut = False
            with torch.inference_mode():
                if mode == "off":
                    out = self.model.generate(**inputs, max_new_tokens=answer_tokens, **gen)[0]
                else:
                    # phase 1: think, stopping at the end of the thought (or at the end of the turn)
                    think_max = budget if mode == "budget" else self.full_thinking_max
                    out = self.model.generate(**inputs, max_new_tokens=think_max,
                                              eos_token_id=ANSWER_END + [THOUGHT_END], **gen)[0]
                    if out[-1].item() not in ANSWER_END:  # the answer is still to come
                        if out[-1].item() != THOUGHT_END:  # thought cut short: close it for the model
                            cut = True
                            out = torch.cat([out, torch.tensor(FORCE_CLOSE, device=out.device)])
                        # phase 2: the answer
                        out = self.model.generate(input_ids=out[None], attention_mask=torch.ones_like(out)[None],
                                                  max_new_tokens=answer_tokens, eos_token_id=ANSWER_END, **gen)[0]
            # keep the special tokens: the thought is wrapped in <|channel>thought ... <channel|>, before the answer
            raw = self.tokenizer.decode(out[n_in:], skip_special_tokens=False)
            thought = ""
            if "<channel|>" in raw:
                head, raw = raw.rsplit("<channel|>", 1)
                thought = head.split("<|channel>thought", 1)[-1].strip()
            for end in ("<turn|>", "<eos>"):  # end of the answer
                raw = raw.split(end)[0]
            self.last_used = time.time()
            return raw.strip(), thought, n_in, out.shape[-1] - n_in, cut


def make_handler(gemma: Gemma, default_max_tokens: int, default_mode: str, default_budget: int):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, msg: str):
            self._send(code, {"error": {"message": msg, "code": code}})

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [{"id": gemma.name, "object": "model"}]})
            elif self.path.rstrip("/") == "/health":
                self._send(200, {"ok": True, "model": gemma.name, "loaded": gemma.model is not None})
            else:
                self._error(404, "not found")

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._error(404, "not found")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                messages = req["messages"]
            except (ValueError, KeyError) as e:
                return self._error(400, f"bad request: {e}")
            import torch
            # request fields "thinking": off | budget | full and "thinking_budget": tokens; else the server defaults
            mode = str(req.get("thinking") or default_mode).lower()
            if mode not in MODES:
                return self._error(400, f"thinking must be one of {MODES}, got {mode!r}")
            budget = int(req.get("thinking_budget") or default_budget)
            max_tokens = int(req.get("max_tokens") or default_max_tokens)  # the answer, not counting the thought
            t = time.time()
            try:
                text, thought, n_in, n_out, cut = gemma.chat(messages, float(req.get("temperature") or 0),
                                                             max_tokens, mode, budget)
            except torch.cuda.OutOfMemoryError:
                with gemma.lock:
                    gemma.unload("out of GPU memory")
                return self._error(503, "out of GPU memory - is something else using the GPU?")
            except Exception as e:  # noqa: BLE001 - report it to the client, keep serving
                return self._error(500, f"{type(e).__name__}: {e}")
            how = "" if mode == "off" else f" (thinking {mode}{' ' + str(budget) if mode == 'budget' else ''}" \
                                           f"{', cut short' if cut else ''})"
            print(f"  {n_in} -> {n_out} tokens{how} in {time.time() - t:.1f} s", flush=True)
            message = {"role": "assistant", "content": text}
            if thought:
                message["reasoning_content"] = thought
            self._send(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
                "model": gemma.name,
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "stop" if text.rstrip().endswith("}") else "length"}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}})

        def log_message(self, *args):  # the per-request line above is enough
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="model folder or Hugging Face cache folder")
    ap.add_argument("--name", default="gemma-4-12B-it", help="model name reported to clients")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)  # 8765 is live/server.py
    ap.add_argument("--idle-min", type=float, default=15, help="unload the model after this many idle minutes")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="answer length limit (after the thought) when the client sends none")
    ap.add_argument("--thinking", choices=MODES, default="off",
                    help="thinking for requests that do not say (they send \"thinking\": off | budget | full)")
    ap.add_argument("--thinking-budget", type=int, default=1000, help="thought tokens in budget mode")
    ap.add_argument("--full-thinking-max", type=int, default=8000,
                    help="thought token limit in full mode (16k ran out of GPU memory on the 32 GB card)")
    ap.add_argument("--preload", action="store_true", help="load the model at start-up instead of on first use")
    args = ap.parse_args()

    gemma = Gemma(resolve(args.model.expanduser()), args.name, args.idle_min * 60, args.full_thinking_max)
    if args.preload:
        gemma.load()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(gemma, args.max_tokens, args.thinking, args.thinking_budget))
    print(f"{args.name}: http://{args.host}:{args.port}/v1/chat/completions  (model loads on first request, "
          f"unloads after {args.idle_min:.0f} idle min; Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
