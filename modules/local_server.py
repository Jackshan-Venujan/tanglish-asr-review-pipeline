"""Starts and stops the local Gemma server (gemma_server.py) for the fix stage.

The fix stage calls ensure() before every request to Gemma: nothing happens while the server answers; otherwise it is
started and stop() ends it when the fix stage ends. A server that was already running (started by hand) is used
and never stopped. Settings: config.yaml -> codeswitch.gemma.server.
"""
from __future__ import annotations

import ctypes
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


def _die_with_parent():
    """Linux: the server gets SIGTERM when the pipeline dies, even if it is killed or its terminal is closed."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG


class LocalServer:
    def __init__(self, cfg: dict, url: str, root: Path):
        u = urlsplit(url)
        self.health = f"{u.scheme}://{u.netloc}/health"
        self.python, self.script = root / cfg["python"], root / cfg.get("script", "gemma_server.py")
        self.cmd = [str(self.python), str(self.script), "--port", str(u.port or 80)]
        self.log, self.root = root / cfg.get("log", "data/gemma_server.log"), root
        self.start_timeout = float(cfg.get("start_timeout_sec", 120))
        self.proc: subprocess.Popen | None = None  # only set for a server started here

    def _answers(self) -> bool:
        try:
            with urllib.request.urlopen(self.health, timeout=5) as r:
                return r.status == 200
        except OSError:  # refused, timeout, HTTP error
            return False

    def ensure(self) -> str | None:
        """Make sure a server is running. -> None, or the reason it could not be started."""
        if self.proc and self.proc.poll() is None or self._answers():
            return None
        for p in (self.python, self.script):
            if not p.exists():
                return f"cannot start the Gemma server: {p} not found"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8") as log:
            # own session: Ctrl+C reaches only the pipeline, which then stops the server itself
            self.proc = subprocess.Popen(self.cmd, cwd=self.root, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                         start_new_session=True,
                                         preexec_fn=_die_with_parent if sys.platform == "linux" else None)
        end = time.time() + self.start_timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                self.proc = None
                return f"the Gemma server stopped while starting, see {self.log}"
            if self._answers():
                return None
            time.sleep(0.5)
        self.stop()
        return f"the Gemma server did not answer within {self.start_timeout:.0f} s, see {self.log}"

    def stop(self) -> bool:
        """Stop the server if it was started here. -> True when one was stopped."""
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return False
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return True
