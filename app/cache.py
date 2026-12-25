"""Content-addressed sentence cache.

The key is a hash of everything that determines the raw model output: model checkpoint,
sentence text, language, the exact speaker embedding after emotion arithmetic, the ICL
reference codes and transcript, sampling parameters, seed and take count. Renaming a voice
or editing its tags doesn't invalidate anything; changing its reference or emotion strength does.
Post-processing (fades, loudness, speed) happens after the cache, so changing those settings
reuses cached audio.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from .audio import read_wav, write_wav

log = logging.getLogger("voxlab.cache")


def cache_key(*, model: str, text: str, language: str, xvec: np.ndarray, ref_code: np.ndarray | None,
              ref_text: str | None, params: dict, seed: int | None, takes: int) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\0" + text.encode())
    h.update(b"\0" + (language or "").lower().encode())
    h.update(b"\0" + np.ascontiguousarray(np.asarray(xvec, dtype=np.float32)).tobytes())
    if ref_code is not None:
        h.update(b"\0" + np.ascontiguousarray(np.asarray(ref_code, dtype=np.int64)).tobytes())
    h.update(b"\0" + (ref_text or "").encode())
    h.update(b"\0" + json.dumps(params, sort_keys=True).encode())
    h.update(b"\0" + str(seed).encode() + b"\0" + str(takes).encode())
    return h.hexdigest()[:40]


class RenderCache:
    def __init__(self, directory: Path, max_mb_getter):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._max_mb = max_mb_getter
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> tuple[np.ndarray, dict] | None:
        wav_path = self.dir / f"{key}.wav"
        if not wav_path.exists():
            self.misses += 1
            return None
        try:
            meta = json.loads((self.dir / f"{key}.json").read_text())
            wav = read_wav(wav_path)
            now = time.time()
            os.utime(wav_path, (now, now))
            self.hits += 1
            return wav, meta
        except (OSError, ValueError):
            self.misses += 1
            return None

    def put(self, key: str, wav: np.ndarray, meta: dict) -> None:
        with self._lock:
            write_wav(self.dir / f"{key}.wav", wav)
            (self.dir / f"{key}.json").write_text(json.dumps(meta))
            self._evict()

    def _evict(self) -> None:
        limit = int(self._max_mb()) * 1024 * 1024
        files = [(p, p.stat()) for p in self.dir.glob("*.wav")]
        total = sum(st.st_size for _, st in files)
        if total <= limit:
            return
        for p, st in sorted(files, key=lambda x: x[1].st_mtime):
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)
            total -= st.st_size
            if total <= limit * 0.9:
                break

    def clear(self) -> int:
        n = 0
        with self._lock:
            for p in self.dir.glob("*"):
                p.unlink(missing_ok=True)
                n += 1
        return n // 2

    def stats(self) -> dict:
        files = list(self.dir.glob("*.wav"))
        size = sum(p.stat().st_size for p in files)
        return {"entries": len(files), "mb": round(size / 1048576, 1), "max_mb": int(self._max_mb()),
                "hits": self.hits, "misses": self.misses}
