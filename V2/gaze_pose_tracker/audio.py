"""
Non-blocking TTS via macOS 'say' command.
Each call kills any in-progress utterance so prompts don't pile up.
"""
from __future__ import annotations

import subprocess
import threading

_lock = threading.Lock()
_proc: subprocess.Popen | None = None


def speak(text: str, rate: int = 210) -> None:
    global _proc
    with _lock:
        if _proc is not None and _proc.poll() is None:
            _proc.terminate()
        _proc = subprocess.Popen(
            ["say", "-r", str(rate), text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
