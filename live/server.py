"""Live Tamil transcription: microphone in the browser -> WebSocket -> Parakeet Tamil Kili on the GPU -> text.

  python live/server.py                         # then open http://localhost:8765 in the Windows browser
  python live/server.py --chunk 1 --right 1     # less lag, slightly lower accuracy

Same scheme as the kili browser demo's live mode (parakeet-tamil-kili/docs/try/try.js): every `chunk` seconds the
chunk is encoded together with `left` s of past and `right` s of future audio, only the chunk's own frames are decoded
(greedy TDT, kili.infer.onnx_run.tdt_greedy) and the decoder state is carried into the next chunk. Text is final the
moment it is shown, about chunk + right seconds behind the voice.

Measured on 16 test clips (RTX 3050, bf16), words that differ from the offline one-pass transcript:
2 s chunk / 2 s ahead 12.7 %, 3 / 3 9.8 %, 4 / 4 8.2 %, 1 / 1 17.5 % (one-pass bf16 vs fp32 alone: 2.5 %).
Each step takes 0.2-0.5 s, well inside the chunk length.

The encoder runs on the GPU (bf16); the mel front end and the TDT decoder are kili's numpy versions on the CPU,
with weights taken from the same model (the front end reproduces NeMo's preprocessor exactly).
Each finished session is also saved to live/transcripts/<date-time>.txt.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from kili.infer.onnx_run import HOP, SR, Frontend, NumpyDecoder, new_state, tdt_greedy

HERE = Path(__file__).resolve().parent
FRAME_S = HOP / SR  # 0.08 s per encoder frame


class LiveModel:
    """The NeMo model split into a GPU encoder and the numpy front end + decoder that the live loop needs."""

    def __init__(self, model: str, device: str = "cuda", bf16: bool = True):
        import torch
        from kili.infer.onnx_export import dec_weights, frontend_config
        from kili.infer.transcribe import load_model

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available - check `nvidia-smi` in WSL, or use --device cpu")
        t = time.time()
        m = load_model(model, device="cpu", bf16=False)  # fp32 first: decoder + front end weights at full precision
        cfg, arrays = frontend_config(m)
        self.front = Frontend(cfg, arrays["fb"], arrays["window"])
        self.dec = NumpyDecoder(dec_weights(m))
        self.pieces = m.tokenizer.ids_to_tokens(list(range(m.tokenizer.vocab_size)))
        self.blank = int(m.decoder.blank_idx)
        self.durations = [int(x) for x in m.cfg.model_defaults.get("tdt_durations", [0, 1, 2, 3, 4])]
        greedy = m.cfg.decoding.get("greedy", {}) or {}
        self.max_symbols = int(greedy.get("max_symbols", 10) or 10)

        use_bf16 = bf16 and device.startswith("cuda") and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.device = device
        self.m = m.to(device=device, dtype=self.dtype).eval()
        self.lock = threading.Lock()  # one GPU: windows from several browser tabs are encoded one at a time
        self.encode(np.zeros(SR, np.float32))  # warm-up: first CUDA call is slow
        print(f"model {model} ready on {device} ({self.dtype}) in {time.time() - t:.0f} s", flush=True)

    def encode(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        """float32 16 kHz audio -> joint-projected encoder frames [T, 640] (numpy fp32), T."""
        import torch

        feats, flen = self.front(audio)
        with self.lock, torch.inference_mode():
            x = torch.from_numpy(feats).to(self.device, self.dtype)
            n = torch.from_numpy(flen).to(self.device)
            enc, elen = self.m.encoder(audio_signal=x, length=n)
            f = self.m.joint.enc(enc.transpose(1, 2))
            return f[0].float().cpu().numpy(), int(elen[0])

    def text(self, ids: list[int]) -> str:
        return "".join(self.pieces[i] for i in ids).replace("▁", " ")


class Session:
    """One recording. Audio arrives at the browser's sample rate; frame k is always the same 80 ms of audio."""

    def __init__(self, lm: LiveModel, rate: int, chunk_s: float, left_s: float, right_s: float):
        self.lm, self.rate = lm, int(rate)
        self.chunk = max(1, round(chunk_s / FRAME_S))
        self.left, self.right = round(left_s / FRAME_S), round(right_s / FRAME_S)
        self.st = new_state(lm.dec, lm.blank)
        self.buf, self.buf0, self.n = np.zeros(0, np.float32), 0, 0  # kept audio, its first sample index, total
        self.t = self.c0 = 0  # next frame to decode, start of the next chunk
        self.finished = False
        self.parts: list[str] = []

    def add(self, x: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, x])
        self.n += len(x)

    def heard_s(self) -> float:
        return self.n / self.rate

    def next_window(self, stopped: bool):
        """-> (w0, w1, end, last) frames of the next window to decode, or None if it is not ready yet."""
        if self.finished:
            return None
        avail = int(self.n * SR / self.rate) // HOP
        c1 = self.c0 + self.chunk
        if avail >= c1 + self.right:
            return max(0, self.c0 - self.left), c1 + self.right, c1, False
        if not stopped:
            return None
        self.finished = True  # recording stopped: one last window with whatever is left
        w0 = max(0, self.c0 - self.left)
        if avail <= self.c0 or avail - w0 < 3:
            return None
        return w0, avail, avail, True

    def decode(self, w0: int, w1: int, end: int, last: bool) -> str:
        """Encode window [w0, w1), decode frames up to `end` (to the window's end if last). -> new text."""
        r = self.rate / SR
        a, b = int(w0 * HOP * r), int(w1 * HOP * r)
        x = self.buf[a - self.buf0: b - self.buf0]
        if self.rate != SR:
            from scipy.signal import resample_poly
            g = np.gcd(self.rate, SR)
            x = resample_poly(x, SR // g, self.rate // g).astype(np.float32)
        want = (w1 - w0) * HOP  # whole frames, so window frame i is global frame w0 + i
        x = x[:want] if len(x) >= want else np.pad(x, (0, want - len(x)))
        f, n = self.lm.encode(x)

        lm, st = self.lm, self.st
        st["f0"] = w0
        self.t = tdt_greedy(lm.dec, f, max(self.t, w0), w0 + n if last else end, st, lm.blank, lm.durations,
                            lm.max_symbols)
        new = lm.text(st["ids"])
        st["ids"].clear()  # the text is final: keep only the decoder state
        st["ts"].clear()
        self.c0 = end
        keep = int(max(0, self.c0 - self.left) * HOP * r)  # drop audio no future window needs
        if keep > self.buf0:
            self.buf = self.buf[keep - self.buf0:]
            self.buf0 = keep
        if new:
            self.parts.append(new)
        return new

    def transcript(self) -> str:
        return "".join(self.parts).strip()


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    lm: LiveModel = request.app["lm"]
    a = request.app["args"]
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    loop = asyncio.get_running_loop()
    sess: Session | None = None
    stopped = False

    async def pump() -> None:
        """Decode every window that is ready and send its text."""
        while sess is not None:
            w = sess.next_window(stopped)
            if w is None:
                return
            t0 = time.perf_counter()
            new = await loop.run_in_executor(None, sess.decode, *w)
            ms = (time.perf_counter() - t0) * 1000
            await ws.send_json({"type": "text", "delta": new, "lag": round(sess.heard_s() - sess.c0 * FRAME_S, 2),
                                "ms": round(ms)})

    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            d = json.loads(msg.data)
            if d.get("type") == "start":
                sess, stopped = Session(lm, d["rate"], a.chunk, a.left, a.right), False
                print(f"session start ({sess.rate} Hz)", flush=True)
                await ws.send_json({"type": "ready", "chunk": a.chunk, "left": a.left, "right": a.right,
                                    "device": f"{lm.device} {str(lm.dtype).replace('torch.', '')}"})
            elif d.get("type") == "stop" and sess is not None:
                stopped = True
                await pump()
                text = sess.transcript()
                saved = save(text) if text else None
                print(f"session end: {sess.heard_s():.1f} s\n{text}\n", flush=True)
                await ws.send_json({"type": "done", "saved": saved})
                sess = None
        elif msg.type == WSMsgType.BINARY and sess is not None and not stopped:
            sess.add(np.frombuffer(msg.data, np.float32).copy())
            await pump()
        elif msg.type == WSMsgType.ERROR:
            break
    return ws


def save(text: str) -> str:
    out = HERE / "transcripts"
    out.mkdir(exist_ok=True)
    p = out / f"{datetime.now():%Y%m%d-%H%M%S}.txt"
    p.write_text(text + "\n", encoding="utf-8")
    return str(p.relative_to(HERE.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="shrirajh/parakeet-tamil-kili", help="Hugging Face id or .nemo file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true", help="fp32 on the GPU (default bf16)")
    ap.add_argument("--chunk", type=float, default=2.0, help="seconds of new audio per step")
    ap.add_argument("--left", type=float, default=10.0, help="seconds of past context per window")
    ap.add_argument("--right", type=float, default=2.0, help="seconds of lookahead per window")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    lm = LiveModel(a.model, a.device, bf16=not a.fp32)
    app = web.Application()
    app["lm"], app["args"] = lm, a
    app.router.add_get("/", lambda r: web.FileResponse(HERE / "index.html"))
    app.router.add_get("/ws", ws_handler)
    print(f"open http://localhost:{a.port} in the browser (Ctrl+C to quit)", flush=True)
    web.run_app(app, host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
