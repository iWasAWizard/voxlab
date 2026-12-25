"""Hugging Face model management: resolve, check and pull the Qwen3-TTS checkpoints.

Each configured model path is either a local directory (used as-is, never touched) or a
Hugging Face repo id, which is mirrored into <models.dir>/<repo name> with a marker file
recording the commit it came from. On start, and on demand, the store compares that commit
to the remote one and pulls changes according to models.download:

  update   pull when missing or when the remote commit differs (default)
  missing  pull only when the local copy doesn't exist
  never    never touch the network; fail loudly if the files aren't there

The token comes from HF_TOKEN or VOXLAB_HF_TOKEN and is never written to config.yaml.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import Settings

log = logging.getLogger("voxlab.models")

TTS_KINDS = ("base", "customvoice", "voicedesign")
MARKER = ".voxlab_revision.json"


def hf_token() -> str | None:
    return os.environ.get("VOXLAB_HF_TOKEN") or os.environ.get("HF_TOKEN") or None


def prepare_env(settings: Settings) -> None:
    """Point the HF cache inside the models volume before huggingface_hub is imported anywhere."""
    models_dir = Path(settings.models.dir)
    os.environ.setdefault("HF_HOME", str(models_dir / ".hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    tok = hf_token()
    if tok:
        os.environ.setdefault("HF_TOKEN", tok)


@dataclass
class ModelState:
    kind: str
    source: str
    local_dir: str
    managed: bool
    status: str = "unknown"
    local_sha: str | None = None
    remote_sha: str | None = None
    checked_at: float | None = None
    error: str | None = None
    downloaded_bytes: int = 0
    events: list[str] = field(default_factory=list)


def _is_repo_id(path: str) -> bool:
    return "/" in path and not path.startswith(("/", ".", "~")) and path.count("/") == 1


def _dir_bytes(p: Path) -> int:
    total = 0
    if p.exists():
        for f in p.rglob("*"):
            if f.is_file() and ".cache" not in f.parts:
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
    return total


class ModelStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = Path(settings.models.dir)
        self.states: dict[str, ModelState] = {}
        self._locks = {k: threading.Lock() for k in TTS_KINDS}
        self._refresh_states()

    def _refresh_states(self) -> None:
        for kind in TTS_KINDS:
            src = getattr(self.settings.models.paths, kind)
            if _is_repo_id(src):
                local = self.root / src.split("/")[-1]
                st = self.states.get(kind)
                if st is None or st.source != src:
                    st = ModelState(kind, src, str(local), managed=True)
                    self.states[kind] = st
                st.local_sha = self._read_marker(local).get("sha")
                if st.status == "unknown":
                    st.status = "present" if self._complete(local) else "missing"
            else:
                local = Path(src).expanduser()
                self.states[kind] = ModelState(kind, src, str(local), managed=False,
                                               status="local" if self._complete(local) else "missing")

    @staticmethod
    def _complete(d: Path) -> bool:
        return (d / "config.json").exists() and (d / "speech_tokenizer" / "config.json").exists() and any(
            d.glob("*.safetensors"))

    @staticmethod
    def _read_marker(d: Path) -> dict:
        p = d / MARKER
        try:
            return json.loads(p.read_text()) if p.exists() else {}
        except (OSError, ValueError):
            return {}

    def revision(self, kind: str) -> str:
        return self.settings.models.revisions.get(kind) or "main"

    # ---------------------------------------------------------------- sync

    def sync(self, kind: str, force: bool = False) -> ModelState:
        """Make sure one model is present (and current, per policy). Blocking; call from a thread."""
        self._refresh_states()
        st = self.states[kind]
        if not st.managed:
            if not self._complete(Path(st.local_dir)):
                st.status, st.error = "missing", f"{st.local_dir} has no complete model (config.json, *.safetensors, speech_tokenizer/)"
            return st
        policy = self.settings.models.download
        local = Path(st.local_dir)
        with self._locks[kind]:
            present = self._complete(local)
            if policy == "never" and not force:
                st.status = "present" if present else "missing"
                st.error = None if present else "missing and models.download is 'never'"
                return st
            if policy == "missing" and present and not force:
                st.status = "present"
                return st
            try:
                from huggingface_hub import HfApi
                info = HfApi().model_info(st.source, revision=self.revision(kind), token=hf_token())
                st.remote_sha = info.sha
                st.checked_at = time.time()
            except Exception as e:
                if present:
                    st.status, st.error = "offline", f"couldn't reach Hugging Face, using local copy: {e}"
                    log.warning("%s: %s", kind, st.error)
                    return st
                st.status, st.error = "error", f"not downloaded and couldn't reach Hugging Face: {e}"
                log.error("%s: %s", kind, st.error)
                return st
            if present and st.local_sha == st.remote_sha:
                st.status, st.error = "current", None
                return st
            st.status, st.error = "downloading", None
            st.events.append(f"{time.strftime('%H:%M:%S')} pulling {st.source}@{(st.remote_sha or '')[:10]}")
            log.info("%s: downloading %s (%s) into %s", kind, st.source, (st.remote_sha or "")[:10], local)
            try:
                from huggingface_hub import snapshot_download
                local.mkdir(parents=True, exist_ok=True)
                snapshot_download(repo_id=st.source, revision=st.remote_sha or self.revision(kind),
                                  local_dir=str(local), token=hf_token(), max_workers=8)
                (local / MARKER).write_text(json.dumps({"repo": st.source, "sha": st.remote_sha,
                                                        "downloaded_at": time.time()}))
                st.local_sha = st.remote_sha
                st.status = "current" if self._complete(local) else "error"
                if st.status == "error":
                    st.error = "download finished but the model looks incomplete"
            except Exception as e:
                st.status, st.error = "error", f"download failed: {e}"
                log.exception("%s download failed", kind)
            return st

    def sync_all(self, force: bool = False) -> None:
        for kind in TTS_KINDS:
            self.sync(kind, force=force)

    def resolve(self, kind: str) -> str:
        """Local path to load from, syncing first if the model isn't on disk yet."""
        self._refresh_states()
        st = self.states[kind]
        if not self._complete(Path(st.local_dir)):
            st = self.sync(kind)
        if not self._complete(Path(st.local_dir)):
            raise RuntimeError(f"{kind} model unavailable: {st.error or 'not downloaded'}")
        return st.local_dir

    def status(self) -> dict:
        self._refresh_states()
        out = {}
        for kind, st in self.states.items():
            d = asdict(st)
            d["events"] = st.events[-5:]
            if st.status == "downloading":
                d["downloaded_bytes"] = _dir_bytes(Path(st.local_dir))
            d["outdated"] = bool(st.managed and st.remote_sha and st.local_sha and st.remote_sha != st.local_sha)
            out[kind] = d
        return {"dir": str(self.root), "policy": self.settings.models.download,
                "token": bool(hf_token()), "models": out}

    def separator_dir(self) -> str:
        return self.settings.separator.model_dir or str(self.root / "separator")
