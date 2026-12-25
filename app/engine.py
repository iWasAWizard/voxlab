"""GPU engine: on-demand loading of the three Qwen3-TTS checkpoints plus the vocal separator.

All GPU work runs on one dedicated worker thread, so loads, unloads and generations never
race each other and the event loop stays free for HTTP and Wyoming traffic.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .audio import SAMPLE_RATE, resample, to_mono_float
from .config import Settings

log = logging.getLogger("voxlab.engine")

MODEL_KINDS = ("base", "customvoice", "voicedesign", "separator")


@dataclass
class GenParams:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    seed: int | None = None

    def kwargs(self, text: str) -> dict[str, Any]:
        out: dict[str, Any] = {"max_new_tokens": max_tokens_for(text)}
        if self.temperature is not None:
            out["temperature"] = float(self.temperature)
            out["subtalker_temperature"] = float(self.temperature)
        if self.top_p is not None:
            out["top_p"] = float(self.top_p)
        if self.top_k is not None:
            out["top_k"] = int(self.top_k)
        if self.repetition_penalty is not None:
            out["repetition_penalty"] = float(self.repetition_penalty)
        return out


def max_tokens_for(text: str) -> int:
    """12 Hz codec: a generous budget per character that still stops runaway loops."""
    return int(min(2048, 60 + 1.6 * len(text)))


@dataclass
class _Loaded:
    obj: Any
    last_used: float = field(default_factory=time.monotonic)


class Engine:
    """Base class holding the scheduling, residency and idle-unload logic."""

    def __init__(self, settings: Settings, store=None):
        self.settings = settings
        self.store = store
        self.syncing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
        self._loaded: dict[str, _Loaded] = {}
        self._lock = threading.Lock()
        self._reaper: asyncio.Task | None = None
        self.busy_since: float | None = None
        self.current_job: str = ""

    async def run(self, label: str, fn: Callable, *args, **kwargs):
        loop = asyncio.get_running_loop()

        def wrapped():
            self.busy_since = time.monotonic()
            self.current_job = label
            try:
                return fn(*args, **kwargs)
            finally:
                self.busy_since = None
                self.current_job = ""

        return await loop.run_in_executor(self._executor, wrapped)

    async def start(self) -> None:
        if self.store is not None and not isinstance(self, FakeEngine):
            self.syncing = True
            try:
                await asyncio.to_thread(self.store.sync_all)
            except Exception:
                log.exception("model sync failed")
            finally:
                self.syncing = False
        for kind in self.settings.models.preload:
            try:
                await self.run(f"preload {kind}", self.ensure, kind)
            except Exception:
                log.exception("preload of %s failed", kind)
        self._reaper = asyncio.create_task(self._reap_loop())

    async def stop(self) -> None:
        if self._reaper:
            self._reaper.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(15)
            try:
                await self.run("idle unload", self._reap)
            except Exception:
                log.exception("idle unload failed")

    def _idle_limit(self, kind: str) -> float:
        if kind == "separator":
            return self.settings.separator.idle_unload_seconds
        return self.settings.models.idle_unload_seconds

    def _reap(self) -> None:
        now = time.monotonic()
        for kind in list(self._loaded):
            if kind in self.settings.models.keep_resident:
                continue
            if now - self._loaded[kind].last_used > self._idle_limit(kind):
                log.info("unloading idle model %s", kind)
                self._unload(kind)

    def ensure(self, kind: str):
        if kind not in MODEL_KINDS:
            raise ValueError(f"unknown model kind {kind}")
        if kind in self._loaded:
            self._loaded[kind].last_used = time.monotonic()
            return self._loaded[kind].obj
        tts_loaded = [k for k in self._loaded if k != "separator"]
        if kind != "separator" and len(tts_loaded) >= self.settings.models.max_resident:
            evictable = sorted(
                (k for k in tts_loaded if k not in self.settings.models.keep_resident),
                key=lambda k: self._loaded[k].last_used,
            )
            if evictable:
                log.info("evicting %s to make room for %s", evictable[0], kind)
                self._unload(evictable[0])
        log.info("loading %s", kind)
        t0 = time.monotonic()
        obj = self._load(kind)
        self._loaded[kind] = _Loaded(obj)
        log.info("loaded %s in %.1fs", kind, time.monotonic() - t0)
        return obj

    def unload(self, kind: str) -> None:
        self._unload(kind)

    def _unload(self, kind: str) -> None:
        item = self._loaded.pop(kind, None)
        if item is None:
            return
        del item
        gc.collect()
        self._free_cache()

    def status(self) -> dict:
        now = time.monotonic()
        return {
            "engine": type(self).__name__,
            "loaded": {k: {"idle_seconds": round(now - v.last_used, 1)} for k, v in self._loaded.items()},
            "busy": self.current_job or ("syncing models" if self.syncing else None),
            "busy_seconds": round(now - self.busy_since, 1) if self.busy_since else None,
            "memory": self._memory(),
        }

    def _load(self, kind: str):
        raise NotImplementedError

    def _free_cache(self) -> None:
        pass

    def _memory(self) -> dict | None:
        return None

    def speaker_embedding(self, wav: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def encode_reference(self, wav: np.ndarray, text: str | None) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    def synth_clone(self, text: str, language: str, xvec: np.ndarray, ref_code: np.ndarray | None,
                    ref_text: str | None, params: GenParams) -> np.ndarray:
        raise NotImplementedError

    def synth_design(self, text: str, language: str, instruct: str, params: GenParams) -> np.ndarray:
        raise NotImplementedError

    def synth_custom(self, text: str, language: str, speaker: str, instruct: str, params: GenParams) -> np.ndarray:
        raise NotImplementedError

    def custom_speakers(self) -> list[str]:
        raise NotImplementedError

    def separate_vocals(self, wav: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class QwenEngine(Engine):
    """Real engine backed by qwen_tts on CUDA."""

    def _torch(self):
        import torch
        return torch

    _logged_env = False

    def _log_env(self, torch) -> None:
        if QwenEngine._logged_env:
            return
        QwenEngine._logged_env = True
        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            log.info("torch %s, CUDA %s, devices: %s", torch.__version__, torch.version.cuda, names)
        else:
            log.error("torch %s sees no CUDA device; check NVIDIA_VISIBLE_DEVICES and --runtime=nvidia",
                      torch.__version__)

    def _load(self, kind: str):
        torch = self._torch()
        self._log_env(torch)
        if kind == "separator":
            from audio_separator.separator import Separator
            sep = Separator(
                model_file_dir=self.store.separator_dir(),
                output_single_stem="Vocals",
                sample_rate=44100,
                log_level=logging.WARNING,
            )
            sep.load_model(model_filename=self.settings.separator.model_filename)
            return sep
        from qwen_tts import Qwen3TTSModel
        path = self.store.resolve(kind)
        dtype = getattr(torch, self.settings.models.dtype)
        return Qwen3TTSModel.from_pretrained(
            path,
            device_map=self.settings.models.device,
            dtype=dtype,
            attn_implementation=self.settings.models.attn_implementation,
        )

    def _free_cache(self) -> None:
        torch = self._torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _memory(self) -> dict | None:
        torch = self._torch()
        if not torch.cuda.is_available():
            return None
        dev = torch.device(self.settings.models.device)
        free, total = torch.cuda.mem_get_info(dev)
        return {
            "device": str(dev),
            "free_gb": round(free / 1e9, 2),
            "total_gb": round(total / 1e9, 2),
            "allocated_by_voxlab_gb": round(torch.cuda.memory_allocated(dev) / 1e9, 2),
            "reserved_by_voxlab_gb": round(torch.cuda.memory_reserved(dev) / 1e9, 2),
        }

    def _seed(self, params: GenParams) -> None:
        if params.seed is None or params.seed < 0:
            return
        torch = self._torch()
        torch.manual_seed(int(params.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(params.seed))

    def _wav_out(self, wavs, sr) -> np.ndarray:
        wav = to_mono_float(np.asarray(wavs[0]))
        return resample(wav, int(sr), SAMPLE_RATE)

    def speaker_embedding(self, wav: np.ndarray) -> np.ndarray:
        m = self.ensure("base")
        target = m.model.speaker_encoder_sample_rate
        w = resample(wav, SAMPLE_RATE, target)
        emb = m.model.extract_speaker_embedding(audio=w.astype(np.float32), sr=target)
        return emb.detach().float().cpu().numpy().reshape(-1)

    def encode_reference(self, wav: np.ndarray, text: str | None) -> tuple[np.ndarray, np.ndarray | None]:
        m = self.ensure("base")
        xvec_only = not text
        items = m.create_voice_clone_prompt(
            ref_audio=(wav.astype(np.float32), SAMPLE_RATE),
            ref_text=text or None,
            x_vector_only_mode=xvec_only,
        )
        item = items[0]
        xvec = item.ref_spk_embedding.detach().float().cpu().numpy().reshape(-1)
        code = None if item.ref_code is None else item.ref_code.detach().cpu().numpy().astype(np.int64)
        return xvec, code

    def synth_clone(self, text, language, xvec, ref_code, ref_text, params):
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
        torch = self._torch()
        m = self.ensure("base")
        dev = m.device
        use_icl = ref_code is not None and bool(ref_text)
        item = VoiceClonePromptItem(
            ref_code=torch.from_numpy(np.asarray(ref_code)).to(dev) if use_icl else None,
            ref_spk_embedding=torch.from_numpy(np.asarray(xvec, dtype=np.float32)).to(dev),
            x_vector_only_mode=not use_icl,
            icl_mode=use_icl,
            ref_text=ref_text if use_icl else None,
        )
        self._seed(params)
        wavs, sr = m.generate_voice_clone(
            text=text, language=language or "Auto", voice_clone_prompt=[item], **params.kwargs(text)
        )
        return self._wav_out(wavs, sr)

    def synth_design(self, text, language, instruct, params):
        m = self.ensure("voicedesign")
        self._seed(params)
        wavs, sr = m.generate_voice_design(
            text=text, instruct=instruct, language=language or "Auto", **params.kwargs(text)
        )
        return self._wav_out(wavs, sr)

    def synth_custom(self, text, language, speaker, instruct, params):
        m = self.ensure("customvoice")
        self._seed(params)
        wavs, sr = m.generate_custom_voice(
            text=text, speaker=speaker, instruct=instruct or None, language=language or "Auto",
            **params.kwargs(text)
        )
        return self._wav_out(wavs, sr)

    def custom_speakers(self) -> list[str]:
        m = self.ensure("customvoice")
        return m.get_supported_speakers() or []

    def separate_vocals(self, wav: np.ndarray) -> np.ndarray:
        sep = self.ensure("separator")
        stems = sep.separate_numpy(wav.astype(np.float32), SAMPLE_RATE)
        key = next((k for k in stems if "vocal" in k.lower()), None)
        if key is None:
            raise RuntimeError(f"separator returned no vocal stem (got {list(stems)})")
        return resample(to_mono_float(stems[key]), sep.sample_rate, SAMPLE_RATE)


class FakeEngine(Engine):
    """CPU stand-in for UI development and tests: tones whose pitch follows the x-vector."""

    DIM = 2048
    SPEAKERS = ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]

    def _load(self, kind: str):
        time.sleep(0.05)
        return object()

    def _vec_from_bytes(self, data: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        return (rng.standard_normal(self.DIM) * 0.5).astype(np.float32)

    def _tone(self, text: str, vec: np.ndarray, wobble: float = 0.0) -> np.ndarray:
        dur = max(0.4, len(text) / 15.0)
        t = np.arange(int(SAMPLE_RATE * dur)) / SAMPLE_RATE
        f0 = 110 + (float(np.tanh(vec[:64].mean() * 8)) + 1) * 110
        vib = 1 + (0.02 + wobble) * np.sin(2 * np.pi * 5 * t)
        sig = 0.25 * np.sin(2 * np.pi * f0 * vib * t) + 0.08 * np.sin(4 * np.pi * f0 * vib * t)
        env = np.clip(np.minimum(t / 0.05, (dur - t) / 0.05), 0, 1)
        return (sig * env).astype(np.float32)

    def speaker_embedding(self, wav):
        self.ensure("base")
        return self._vec_from_bytes(np.asarray(wav, dtype=np.float32).tobytes()[:48000])

    def encode_reference(self, wav, text):
        xvec = self.speaker_embedding(wav)
        code = None if not text else np.zeros((max(1, int(len(wav) / SAMPLE_RATE * 12)), 16), dtype=np.int64)
        return xvec, code

    def synth_clone(self, text, language, xvec, ref_code, ref_text, params):
        self.ensure("base")
        return self._tone(text, np.asarray(xvec))

    def synth_design(self, text, language, instruct, params):
        self.ensure("voicedesign")
        seed = b"" if params.seed is None else str(params.seed).encode()
        return self._tone(text, self._vec_from_bytes(instruct.encode() + seed))

    def synth_custom(self, text, language, speaker, instruct, params):
        self.ensure("customvoice")
        vec = self._vec_from_bytes(speaker.encode())
        if instruct:
            vec = vec + self._vec_from_bytes(instruct.encode()) * 0.3
        return self._tone(text, vec, wobble=0.03 if instruct else 0.0)

    def custom_speakers(self):
        self.ensure("customvoice")
        return list(self.SPEAKERS)

    def separate_vocals(self, wav):
        self.ensure("separator")
        return np.asarray(wav, dtype=np.float32)


def make_engine(settings: Settings, store=None) -> Engine:
    return FakeEngine(settings, store) if settings.fake_engine else QwenEngine(settings, store)
