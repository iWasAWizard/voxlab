"""The orchestration layer: voice creation operations, emotion sets and the render pipeline."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

import numpy as np

from . import audio, vectors
from .cache import RenderCache, cache_key
from .config import Settings
from .engine import Engine, GenParams
from .library import Library
from .services import Tagger, Transcriber
from .text import (Segment, SplitOptions, apply_pronunciation, new_state, parse,
                   split_sentences)

log = logging.getLogger("voxlab.studio")

ESD_EMOTION_DIRS = {"neutral": "Neutral", "angry": "Angry", "happy": "Happy", "sad": "Sad", "surprised": "Surprise"}


class StudioError(Exception):
    """Errors that should surface to the user as a 400."""


@dataclass
class RenderOptions:
    voice: str = ""
    language: str | None = None
    emotion_set: str | None = None
    llm_tagging: bool | None = None
    roleplay: bool | None = None
    default_emotion: str | None = None
    default_intensity: float | None = None
    speed: float = 1.0
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    context: str = ""
    use_cache: bool | None = None
    takes: int | None = None


@dataclass
class SentenceStats:
    segment: int
    text: str
    similarity: float | None
    takes: int
    cached: bool
    seconds: float
    drift: bool = False

    def to_dict(self) -> dict:
        return {"segment": self.segment, "text": self.text,
                "similarity": None if self.similarity is None else round(self.similarity, 4),
                "takes": self.takes, "cached": self.cached, "seconds": round(self.seconds, 2), "drift": self.drift}


@dataclass
class Context:
    default_voice: str | None
    narrator_voice: str | None
    narration: str
    characters: dict[str, str]
    roleplay: bool
    llm_tagging: bool
    emotion_set: str | None
    plain_text_is: str
    cast_name: str | None = None


@dataclass
class PlannedSegment:
    seg: Segment
    voice_id: str | None
    emotion: str | None
    alpha: float
    source: str
    sentences: list[str] = field(default_factory=list)
    set_id: str | None = None

    def to_dict(self) -> dict:
        d = self.seg.to_dict()
        d.update(voice_id=self.voice_id, resolved_emotion=self.emotion, alpha=round(self.alpha, 3),
                 emotion_source=self.source, sentences=self.sentences)
        return d


@dataclass
class Job:
    id: str
    kind: str
    status: str = "running"
    progress: int = 0
    total: int = 0
    message: str = ""
    result: dict | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("id", "kind", "status", "progress", "total", "message", "result", "error", "started_at")}


class Studio:
    def __init__(self, settings: Settings, engine: Engine, library: Library):
        self.settings = settings
        self.engine = engine
        self.lib = library
        self.tagger = Tagger(settings.llm)
        self.asr = Transcriber(settings.asr)
        self.jobs: dict[str, Job] = {}
        self._set_cache: dict[str, dict[str, np.ndarray]] = {}
        self.cache = RenderCache(library.root / "cache", lambda: settings.cache.max_mb)

    # ================================================================ helpers

    def engine_model_id(self) -> str:
        return self.settings.models.paths.base

    def known_emotions(self) -> set[str]:
        names = set(self.settings.emotions.emotions) | {"neutral"} | set(ESD_EMOTION_DIRS)
        for s in self.lib.list_sets():
            names.update(s["emotions"])
        return names

    def aliases(self) -> dict[str, tuple[str, float]]:
        out = {}
        for k, v in self.settings.emotions.aliases.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                out[k.lower()] = (str(v[0]).lower(), float(v[1]))
        return out

    def gen_params(self, opts: RenderOptions, voice_meta: dict | None) -> GenParams:
        vs = (voice_meta or {}).get("settings", {})
        sy = self.settings.synth

        def pick(name, default):
            val = getattr(opts, name)
            if val is not None:
                return val
            if vs.get(name) is not None:
                return vs[name]
            return default

        return GenParams(
            temperature=pick("temperature", sy.temperature),
            top_p=pick("top_p", sy.top_p),
            top_k=pick("top_k", sy.top_k),
            repetition_penalty=pick("repetition_penalty", sy.repetition_penalty),
            seed=opts.seed,
        )

    def active_set_id(self, requested: str | None) -> str | None:
        sets = self.lib.list_sets()
        ids = {s["id"] for s in sets}
        by_name = {s["name"].lower(): s["id"] for s in sets}
        for cand in (requested, self.settings.emotions.active_set):
            if not cand:
                continue
            if cand in ids:
                return cand
            if cand.lower() in by_name:
                return by_name[cand.lower()]
        return sets[0]["id"] if sets else None

    def set_vectors(self, set_id: str) -> dict[str, np.ndarray]:
        if set_id not in self._set_cache:
            self._set_cache[set_id] = self.lib.load_set_vectors(set_id)
        return self._set_cache[set_id]

    def invalidate_set(self, set_id: str) -> None:
        self._set_cache.pop(set_id, None)

    def new_job(self, kind: str, total: int = 0) -> Job:
        job = Job(id=secrets.token_hex(6), kind=kind, total=total)
        self.jobs[job.id] = job
        if len(self.jobs) > 50:
            for old in sorted(self.jobs.values(), key=lambda j: j.started_at)[:-50]:
                self.jobs.pop(old.id, None)
        return job

    # ===================================================== clip preparation

    async def prepare_clip(self, data: bytes, *, isolate_vocals: bool, cleanup: bool,
                           transcribe: bool, transcript: str | None = None) -> dict:
        wav = await asyncio.to_thread(audio.decode_any, data)
        warnings: list[str] = []
        steps: list[str] = []
        if isolate_vocals:
            if not self.settings.separator.enabled:
                warnings.append("vocal isolation is disabled in config")
            else:
                wav = await self.engine.run("vocal isolation", self.engine.separate_vocals, wav)
                steps.append("vocal isolation")
        if cleanup:
            wav = await asyncio.to_thread(audio.highpass, wav)
            wav = await asyncio.to_thread(audio.trim_silence, wav)
            wav = await asyncio.to_thread(audio.normalize_loudness, wav)
            steps += ["high-pass", "trim", "loudness"]
        dur = audio.duration(wav)
        if dur < 3.0:
            warnings.append(f"clip is only {dur:.1f}s; 5 to 15 seconds of clean speech works best")
        if dur > self.settings.synth.max_ref_seconds:
            if transcript:
                warnings.append(f"clip is {dur:.1f}s; long references slow every render. Consider trimming.")
            else:
                wav = wav[: int(self.settings.synth.max_ref_seconds * audio.SAMPLE_RATE)]
                wav = audio.trim_silence(wav, pad_ms=60)
                warnings.append(f"clip trimmed to {audio.duration(wav):.1f}s (max_ref_seconds)")
        text = transcript or ""
        if transcribe and not transcript:
            try:
                text = await self.asr.transcribe(wav)
                steps.append("transcribed")
            except Exception as e:
                warnings.append(f"transcription failed: {e}")
        return self.lib.save_clip(wav, {"text": text, "source": "upload", "steps": steps, "warnings": warnings})

    # ==================================================== voice creation

    async def create_from_clip(self, clip_id: str, *, name: str, transcript: str | None, kind: str,
                               language: str = "Auto", description: str = "", use_icl: bool = True,
                               lineage: dict | None = None, xvec_override: np.ndarray | None = None,
                               tags: list[str] | None = None) -> dict:
        wav, info = self.lib.get_clip(clip_id)
        text = (transcript if transcript is not None else info.get("text", "")).strip()
        if use_icl and not text:
            raise StudioError("ICL cloning needs a transcript; add one or turn off ICL (x-vector only)")
        xvec, code = await self.engine.run(
            "encode reference", self.engine.encode_reference, wav, text if use_icl else None)
        if xvec_override is not None:
            xvec = xvec_override
        return self.lib.create_voice(
            name=name, kind=kind, xvec=xvec, ref_wav=wav, ref_text=text, ref_code=code,
            language=language, description=description, lineage=lineage, tags=tags,
            engine_model=self.engine_model_id(),
        )

    async def design_candidates(self, description: str, text: str, language: str, count: int,
                                seed: int | None) -> list[dict]:
        if not description.strip():
            raise StudioError("describe the voice first")
        out = []
        base_seed = seed if seed is not None and seed >= 0 else secrets.randbelow(2**31)
        for i in range(max(1, min(count, 6))):
            params = GenParams(seed=base_seed + i)
            wav = await self.engine.run("voice design", self.engine.synth_design, text, language,
                                        description, params)
            wav = audio.normalize_loudness(audio.trim_silence(wav, pad_ms=80))
            out.append(self.lib.save_clip(wav, {"text": text, "source": "design", "instruct": description,
                                                "seed": base_seed + i, "language": language}))
        return out

    async def preset_candidates(self, speaker: str, text: str, language: str, instruct: str,
                                count: int, seed: int | None) -> list[dict]:
        out = []
        base_seed = seed if seed is not None and seed >= 0 else secrets.randbelow(2**31)
        for i in range(max(1, min(count, 6))):
            wav = await self.engine.run("preset render", self.engine.synth_custom, text, language, speaker,
                                        instruct, GenParams(seed=base_seed + i))
            wav = audio.normalize_loudness(audio.trim_silence(wav, pad_ms=80))
            out.append(self.lib.save_clip(wav, {"text": text, "source": "preset", "speaker": speaker,
                                                "instruct": instruct, "seed": base_seed + i}))
        return out

    async def preview_vector(self, xvec: np.ndarray, text: str, language: str, info: dict,
                             ref_code: np.ndarray | None = None, ref_text: str | None = None,
                             seed: int | None = None) -> dict:
        params = GenParams(seed=seed, temperature=self.settings.synth.temperature)
        wav = await self.engine.run("preview", self.engine.synth_clone, text, language, xvec, ref_code,
                                    ref_text, params)
        render = self.lib.save_render(wav, {**info, "text": text, "language": language})
        np.save(self.lib.renders_dir / f"{render['id']}.xvec.npy", np.asarray(xvec, dtype=np.float32))
        return render

    def _render_xvec(self, render_id: str) -> np.ndarray:
        p = self.lib.renders_dir / f"{render_id}.xvec.npy"
        if not p.exists():
            raise StudioError("that render has no stored voice vector; only previews and renders can be promoted")
        return np.load(p)

    async def voice_from_render(self, render_id: str, name: str, description: str = "") -> dict:
        wav, info = self.lib.get_render(render_id)
        xvec = self._render_xvec(render_id)
        text = info.get("text", "")
        _, code = await self.engine.run("encode reference", self.engine.encode_reference, wav, text)
        return self.lib.create_voice(
            name=name, kind=info.get("op_kind", "mutation"), xvec=xvec, ref_wav=wav, ref_text=text, ref_code=code,
            language=info.get("language", "Auto"), description=description or info.get("description", ""),
            lineage=info.get("lineage", {}), engine_model=self.engine_model_id(),
        )

    def _parent(self, ref: str) -> tuple[str, dict, np.ndarray]:
        vid = self.lib.resolve_voice_id(ref)
        data = self.lib.load_voice(vid)
        return vid, data.meta, data.xvec

    async def blend_preview(self, parents: list[dict], text: str, language: str, seed: int | None) -> dict:
        if len(parents) < 2:
            raise StudioError("pick at least two voices to blend")
        vecs, weights, lineage_parents = [], [], []
        for p in parents:
            vid, meta, xv = self._parent(p["voice"])
            vecs.append(xv)
            weights.append(float(p.get("weight", 1.0)))
            lineage_parents.append({"id": vid, "name": meta["name"], "weight": float(p.get("weight", 1.0))})
        self._check_dims(vecs)
        try:
            xvec = vectors.blend(vecs, weights)
        except ValueError as e:
            raise StudioError(str(e)) from e
        lineage = {"op": "blend", "parents": lineage_parents, "params": {}}
        return await self.preview_vector(xvec, text, language,
                                         {"op_kind": "blend", "lineage": lineage}, seed=seed)

    async def mutate_preview(self, voice: str, op: str, params: dict, text: str, language: str,
                             seed: int | None) -> list[dict]:
        vid, meta, xv = self._parent(voice)
        lineage_base = {"parents": [{"id": vid, "name": meta["name"], "weight": 1.0}]}
        renders = []
        if op == "perturb":
            strength = float(params.get("strength", 0.08))
            count = max(1, min(int(params.get("count", 3)), 6))
            base_seed = seed if seed is not None and seed >= 0 else secrets.randbelow(2**31)
            for i in range(count):
                s = base_seed + i
                new = vectors.perturb(xv, strength, s)
                lineage = {**lineage_base, "op": "perturb", "params": {"strength": strength, "seed": s}}
                renders.append(await self.preview_vector(
                    new, text, language, {"op_kind": "mutation", "lineage": lineage,
                                          "similarity": round(vectors.cosine(xv, new), 4)}))
            return renders
        if op == "direction":
            _, smeta, sx = self._parent(params["source"])
            _, tmeta, tx = self._parent(params["target"])
            self._check_dims([xv, sx, tx])
            alpha = float(params.get("alpha", 0.5))
            new = vectors.direction_shift(xv, sx, tx, alpha)
            lineage = {**lineage_base, "op": "direction",
                       "params": {"source": smeta["name"], "target": tmeta["name"], "alpha": alpha}}
        elif op == "emotion_bake":
            set_id = self.active_set_id(params.get("emotion_set"))
            if not set_id:
                raise StudioError("no emotion sets exist yet; compute one on the Emotions tab")
            emo = params["emotion"]
            vecs = self.set_vectors(set_id)
            if emo not in vecs:
                raise StudioError(f"emotion set has no {emo!r}")
            alpha = float(params.get("alpha", 1.0))
            new = vectors.apply_emotion(xv, vecs[emo], alpha)
            lineage = {**lineage_base, "op": "emotion_bake",
                       "params": {"emotion": emo, "alpha": alpha, "set": set_id}}
        elif op == "prosody_swap":
            pid, pmeta, _ = self._parent(params["prosody_from"])
            pdata = self.lib.load_voice(pid)
            if pdata.ref_code is None or not pdata.ref_text:
                raise StudioError("the prosody source voice has no ICL reference")
            lineage = {**lineage_base, "op": "prosody_swap", "params": {"prosody_from": pmeta["name"]}}
            renders.append(await self.preview_vector(
                xv, text, language, {"op_kind": "mutation", "lineage": lineage, "experimental": True},
                ref_code=pdata.ref_code, ref_text=pdata.ref_text, seed=seed))
            return renders
        else:
            raise StudioError(f"unknown mutation {op!r}")
        renders.append(await self.preview_vector(
            new, text, language, {"op_kind": "mutation", "lineage": lineage,
                                  "similarity": round(vectors.cosine(xv, new), 4)}, seed=seed))
        return renders

    async def bake_reference(self, voice_id: str, text: str, seed: int | None) -> dict:
        """Render the voice x-vector-only, then use that render as its ICL reference to lock it in."""
        data = self.lib.load_voice(voice_id)
        params = self.gen_params(RenderOptions(seed=seed), data.meta)
        wav = await self.engine.run("bake", self.engine.synth_clone, text, data.meta.get("language", "Auto"),
                                    data.xvec, None, None, params)
        wav = audio.normalize_loudness(audio.trim_silence(wav, pad_ms=80))
        _, code = await self.engine.run("encode reference", self.engine.encode_reference, wav, text)
        return self.lib.set_reference(voice_id, wav, text, code)

    async def replace_reference(self, voice_id: str, clip_id: str, transcript: str | None,
                                keep_xvec: bool) -> dict:
        wav, info = self.lib.get_clip(clip_id)
        text = (transcript if transcript is not None else info.get("text", "")).strip()
        xvec, code = await self.engine.run("encode reference", self.engine.encode_reference, wav, text or None)
        return self.lib.set_reference(voice_id, wav, text, code, None if keep_xvec else xvec)

    # ================================================== emotion clip bank

    async def emotion_clip_from_clip(self, voice_id: str, emotion: str, clip_id: str,
                                     transcript: str | None, source: str = "upload") -> dict:
        wav, info = self.lib.get_clip(clip_id)
        text = (transcript if transcript is not None else info.get("text", "")).strip()
        xvec, code = await self.engine.run("encode reference", self.engine.encode_reference, wav, text or None)
        return self.lib.add_emotion_clip(voice_id, emotion, wav, text, xvec, code, source)

    async def emotion_clip_from_render(self, voice_id: str, emotion: str, render_id: str) -> dict:
        wav, info = self.lib.get_render(render_id)
        text = info.get("text", "")
        xvec, code = await self.engine.run("encode reference", self.engine.encode_reference, wav, text or None)
        return self.lib.add_emotion_clip(voice_id, emotion, wav, text, xvec, code, "render")

    async def design_emotion_candidates(self, voice_id: str, emotion: str, text: str, count: int) -> list[dict]:
        meta = self.lib.get_meta(voice_id)
        desc = meta.get("description", "").strip()
        if meta.get("kind") != "design" or not desc:
            raise StudioError("VoiceDesign emotion clips only work for designed voices with a description")
        instruct = self.settings.emotions.emotions.get(emotion, f"Speak in a {emotion} tone.")
        full = f"{desc.rstrip('.')}. {instruct}"
        return await self.design_candidates(full, text, meta.get("language", "Auto"), count, None)

    # ===================================================== emotion sets

    def _check_dims(self, vecs: list[np.ndarray]) -> None:
        dims = {int(np.asarray(v).size) for v in vecs}
        if len(dims) > 1:
            raise StudioError(f"voice vectors have different sizes {sorted(dims)}; they came from different models")

    def start_set_from_customvoice(self, name: str, speakers: list[str] | None, emotions: list[str] | None,
                                   sentences: list[str] | None, language: str = "English") -> Job:
        emo_cfg = self.settings.emotions
        emos = [e for e in (emotions or list(emo_cfg.emotions)) if e in emo_cfg.emotions]
        sents = sentences or emo_cfg.customvoice_sentences
        job = self.new_job("emotion_set:customvoice")

        async def run():
            try:
                spk = speakers or await self.engine.run("list speakers", self.engine.custom_speakers)
                plan = [(s, e) for s in spk for e in ["neutral", *emos]]
                job.total = len(plan) * len(sents)
                per: dict[str, dict[str, list]] = {}
                for s, e in plan:
                    instruct = emo_cfg.neutral_instruct if e == "neutral" else emo_cfg.emotions[e]
                    for sentence in sents:
                        job.message = f"{s} / {e}"
                        wav = await self.engine.run("emotion synth", self.engine.synth_custom, sentence, language,
                                                    s, instruct, GenParams())
                        xv = await self.engine.run("embed", self.engine.speaker_embedding, wav)
                        per.setdefault(s, {}).setdefault(e, []).append(xv)
                        job.progress += 1
                vecs = vectors.centroid_difference(per)
                info = self.lib.save_set(name, "customvoice", vecs, {
                    "speakers": spk, "sentences": len(sents), "language": language,
                    "instructs": {e: emo_cfg.emotions[e] for e in emos}})
                job.result, job.status, job.message = info, "done", "done"
            except Exception as e:
                log.exception("customvoice emotion set failed")
                job.status, job.error = "error", str(e)

        asyncio.create_task(run())
        return job

    def start_set_from_esd(self, name: str, path: str, speakers: list[str] | None, per_emotion: int | None) -> Job:
        root = Path(path)
        spk = speakers or self.settings.emotions.esd_speakers
        n = per_emotion or self.settings.emotions.esd_utterances_per_emotion
        job = self.new_job("emotion_set:esd")
        files: list[tuple[str, str, Path]] = []
        for s in spk:
            for emo, dirname in ESD_EMOTION_DIRS.items():
                d = root / s / dirname
                if not d.exists():
                    hits = [p for p in (root / s).glob("*") if p.is_dir() and p.name.lower() == dirname.lower()] \
                        if (root / s).exists() else []
                    d = hits[0] if hits else d
                wavs = sorted(d.glob("*.wav"))[:n] if d.exists() else []
                files += [(s, emo, p) for p in wavs]
        if not files:
            raise StudioError(f"no ESD wavs found under {root} for speakers {spk}; expected <root>/<speaker>/<Emotion>/*.wav")
        job.total = len(files)

        async def run():
            try:
                per: dict[str, dict[str, list]] = {}
                for s, emo, p in files:
                    job.message = f"{s} / {emo}"
                    wav = await asyncio.to_thread(audio.read_wav, p)
                    xv = await self.engine.run("embed", self.engine.speaker_embedding, wav)
                    per.setdefault(s, {}).setdefault(emo, []).append(xv)
                    job.progress += 1
                vecs = vectors.centroid_difference(per)
                info = self.lib.save_set(name, "esd", vecs, {"speakers": spk, "per_emotion": n, "path": str(root)})
                job.result, job.status, job.message = info, "done", "done"
            except Exception as e:
                log.exception("ESD emotion set failed")
                job.status, job.error = "error", str(e)

        asyncio.create_task(run())
        return job

    def set_from_bank(self, name: str) -> dict:
        """Learn emotion vectors from your own voices' recorded emotion clips vs. their neutral references."""
        per: dict[str, dict[str, list]] = {}
        for meta in self.lib.list_voices():
            clips = meta.get("emotion_clips", {})
            if not clips:
                continue
            data = self.lib.load_voice(meta["id"])
            per[meta["id"]] = {"neutral": [data.xvec]}
            for emo in clips:
                loaded = self.lib.load_emotion_clip(meta["id"], emo)
                if loaded:
                    per[meta["id"]].setdefault(emo, []).append(loaded[0])
        vecs = vectors.centroid_difference(per)
        if not vecs:
            raise StudioError("no voices have emotion clips yet")
        return self.lib.save_set(name, "bank", vecs, {"voices": len(per)})

    # ======================================================== rendering

    def resolve_context(self, opts: RenderOptions) -> Context:
        cast = self.lib.get_cast(opts.voice) if opts.voice else None
        if cast:
            ctx = Context(
                default_voice=cast.get("default_voice"),
                narrator_voice=cast.get("narrator_voice"),
                narration=cast.get("narration", "voice"),
                characters={k.lower(): v for k, v in (cast.get("characters") or {}).items()},
                roleplay=bool(cast.get("roleplay", True)),
                llm_tagging=bool(cast.get("llm_tagging", False)),
                emotion_set=cast.get("emotion_set") or None,
                plain_text_is=cast.get("plain_text_is", "auto"),
                cast_name=cast["name"],
            )
        else:
            vid = None
            if opts.voice:
                try:
                    vid = self.lib.resolve_voice_id(opts.voice)
                except KeyError as e:
                    raise StudioError(f"no voice or cast named {opts.voice!r}") from e
            else:
                voices = self.lib.list_voices()
                vid = voices[0]["id"] if voices else None
            ctx = Context(default_voice=vid, narrator_voice=None, narration="character", characters={},
                          roleplay=False, llm_tagging=False, emotion_set=None, plain_text_is="auto")
        if opts.roleplay is not None:
            ctx.roleplay = opts.roleplay
        if opts.llm_tagging is not None:
            ctx.llm_tagging = opts.llm_tagging
        if opts.emotion_set:
            ctx.emotion_set = opts.emotion_set
        if ctx.default_voice is None:
            raise StudioError("no voices exist yet; create one first")
        return ctx

    def _voice_for(self, seg: Segment, ctx: Context) -> str | None:
        def lookup(name: str) -> str | None:
            if name.lower() in ctx.characters:
                ref = ctx.characters[name.lower()]
            else:
                ref = name
            try:
                return self.lib.resolve_voice_id(ref)
            except KeyError:
                return None

        if seg.voice:
            return lookup(seg.voice) or self._safe_id(ctx.default_voice)
        if seg.kind == "narration":
            if ctx.narration == "skip":
                return None
            if ctx.narration == "voice" and ctx.narrator_voice:
                return self._safe_id(ctx.narrator_voice)
            return self._safe_id(ctx.default_voice)
        if seg.kind == "dialogue" and seg.speaker:
            return lookup(seg.speaker) or self._safe_id(ctx.default_voice)
        return self._safe_id(ctx.default_voice)

    def _safe_id(self, ref: str | None) -> str | None:
        if not ref:
            return None
        try:
            return self.lib.resolve_voice_id(ref)
        except KeyError:
            return None

    async def plan(self, text: str, opts: RenderOptions, state: dict | None = None,
                   allow_llm: bool = True) -> tuple[list[PlannedSegment], dict]:
        ctx = self.resolve_context(opts)
        text = apply_pronunciation(text, self.lib.get_pronunciation())
        aliases = self.aliases()
        split = SplitOptions(
            roleplay=ctx.roleplay,
            plain_text_is=ctx.plain_text_is,  # type: ignore[arg-type]
            known_characters=list(ctx.characters) if ctx.characters else [],
        )
        segs = parse(text, known_emotions=self.known_emotions(), aliases=aliases, opts=split,
                     state=state if state is not None else new_state())
        if opts.default_emotion:
            emo = opts.default_emotion.strip().lower()
            emo, inten = aliases.get(emo, (emo, None))
            for s in segs:
                if not s.explicit_emotion and s.kind != "pause":
                    s.emotion = None if emo == "neutral" else emo
                    s.intensity = s.intensity or inten
        set_id = self.active_set_id(ctx.emotion_set)
        set_vecs = self.set_vectors(set_id) if set_id else {}
        info: dict = {"cast": ctx.cast_name, "emotion_set": set_id, "roleplay": ctx.roleplay, "llm": None}
        if ctx.llm_tagging and allow_llm:
            characters = [k for k in ctx.characters] or []
            emotions = sorted(set(set_vecs) | set(self.settings.emotions.emotions))
            segs, info["llm"] = await self.tagger.label(segs, emotions, characters, opts.context)

        planned: list[PlannedSegment] = []
        default_alpha = opts.default_intensity or self.settings.synth.default_intensity
        warnings: list[str] = []
        for s in segs:
            if s.kind == "pause":
                planned.append(PlannedSegment(s, None, None, 0.0, "pause"))
                continue
            vid = self._voice_for(s, ctx)
            if vid is None:
                planned.append(PlannedSegment(s, None, None, 0.0, "skipped"))
                continue
            meta = self.lib.get_meta(vid)
            emo = s.emotion
            source = "neutral"
            alpha = 0.0
            if emo:
                if emo in meta.get("emotion_clips", {}):
                    source = "clip"
                elif emo in set_vecs:
                    source = "vector"
                    vs = meta.get("settings", {})
                    alpha = (s.intensity if s.intensity is not None else default_alpha) \
                        * float(vs.get("intensity_scale", 1.0)) \
                        * float((vs.get("emotion_scale") or {}).get(emo, 1.0))
                else:
                    warnings.append(f"no clip or vector for {emo!r} on {meta['name']}; using neutral")
                    emo = None
            ps = PlannedSegment(s, vid, emo, alpha, source,
                                split_sentences(s.text, self.settings.synth.sentence_max_chars), set_id)
            planned.append(ps)
        info["warnings"] = warnings
        return planned, info

    def _prompt_for(self, ps: PlannedSegment) -> tuple[np.ndarray, np.ndarray | None, str | None, dict]:
        data = self.lib.load_voice(ps.voice_id)  # type: ignore[arg-type]
        use_icl = bool(data.meta.get("settings", {}).get("use_icl", True))
        if ps.source == "clip" and ps.emotion:
            loaded = self.lib.load_emotion_clip(ps.voice_id, ps.emotion)  # type: ignore[arg-type]
            if loaded:
                xv, code, text = loaded
                return xv, (code if use_icl else None), (text if use_icl else None), data.meta
        xv = data.xvec
        if ps.source == "vector" and ps.emotion:
            vecs = self.set_vectors(ps.set_id) if ps.set_id else {}
            if ps.emotion in vecs:
                if vecs[ps.emotion].size != xv.size:
                    raise StudioError("emotion set and voice come from different models (dimension mismatch)")
                xv = vectors.apply_emotion(xv, vecs[ps.emotion], ps.alpha)
        return xv, (data.ref_code if use_icl else None), (data.ref_text if use_icl else None), data.meta

    def _model_tag(self) -> str:
        st = self.engine.store.states.get("base") if self.engine.store else None
        sha = (st.local_sha if st else None) or ""
        return f"{self.settings.models.paths.base}@{sha}"

    async def synth_sentence(self, text: str, lang: str, xv: np.ndarray, code: np.ndarray | None,
                             ref_text: str | None, params: GenParams, identity: np.ndarray | None,
                             use_cache: bool, takes: int) -> tuple[np.ndarray, float | None, bool]:
        """One sentence through cache, best-of-N and the identity check. Returns (raw wav, similarity, cached)."""
        cfg = self.settings
        cacheable = use_cache and cfg.cache.enabled and (params.seed is not None or cfg.cache.include_unseeded)
        key = None
        if cacheable:
            key = cache_key(model=self._model_tag(), text=text, language=lang, xvec=xv, ref_code=code,
                            ref_text=ref_text, params={k: v for k, v in params.__dict__.items() if k != "seed"},
                            seed=params.seed, takes=takes)
            hit = await asyncio.to_thread(self.cache.get, key)
            if hit:
                return hit[0], hit[1].get("similarity"), True
        measure = identity is not None and (cfg.synth.quality_check or takes > 1)
        best_wav, best_sim = None, None
        base_seed = params.seed if params.seed is not None and params.seed >= 0 else None
        for i in range(takes):
            p = GenParams(**{**params.__dict__, "seed": None if base_seed is None else base_seed + i})
            wav = await self.engine.run("synth", self.engine.synth_clone, text, lang, xv, code, ref_text, p)
            sim = None
            if measure and wav.size > audio.SAMPLE_RATE // 4:
                emb = await self.engine.run("similarity", self.engine.speaker_embedding, wav)
                sim = vectors.cosine(emb, identity)
            if best_wav is None or (sim is not None and (best_sim is None or sim > best_sim)):
                best_wav, best_sim = wav, sim
        if key:
            await asyncio.to_thread(self.cache.put, key, best_wav, {"similarity": best_sim, "text": text})
        return best_wav, best_sim, False

    def postprocess(self, wav: np.ndarray, speed: float) -> np.ndarray:
        wav = audio.fade_edges(wav)
        if self.settings.synth.output_lufs:
            wav = audio.normalize_output(wav, self.settings.synth.output_lufs)
        if abs(speed - 1.0) > 1e-3:
            wav = audio.change_speed(wav, speed)
        return wav

    async def render_stream(self, planned: list[PlannedSegment], opts: RenderOptions,
                            stats: list[SentenceStats] | None = None) -> AsyncIterator[np.ndarray]:
        """Yield audio per sentence, with pauses between sentences and segments."""
        sy = self.settings.synth
        use_cache = True if opts.use_cache is None else opts.use_cache
        takes = max(1, min(int(opts.takes or sy.takes), 8))
        first = True
        for idx, ps in enumerate(planned):
            if ps.source == "pause":
                yield audio.silence(ps.seg.pause_ms)
                continue
            if ps.voice_id is None:
                continue
            xv, code, ref_text, meta = self._prompt_for(ps)
            identity = self.lib.load_voice(ps.voice_id).xvec
            lang = opts.language or meta.get("language") or sy.default_language
            params = self.gen_params(opts, meta)
            for j, sentence in enumerate(ps.sentences):
                if not first:
                    yield audio.silence(sy.pause_between_sentences_ms if j else sy.pause_between_segments_ms)
                first = False
                raw, sim, cached = await self.synth_sentence(sentence, lang, xv, code, ref_text, params,
                                                             identity, use_cache, takes)
                if stats is not None:
                    stats.append(SentenceStats(idx, sentence, sim, takes, cached, audio.duration(raw),
                                               drift=sim is not None and sim < sy.drift_warn))
                yield await asyncio.to_thread(self.postprocess, raw, opts.speed)

    async def render(self, text: str, opts: RenderOptions, save: bool = True) -> tuple[np.ndarray, dict]:
        planned, info = await self.plan(text, opts)
        stats: list[SentenceStats] = []
        parts = [w async for w in self.render_stream(planned, opts, stats)]
        wav = audio.concat(parts)
        info["plan"] = [p.to_dict() for p in planned]
        info["sentences"] = [x.to_dict() for x in stats]
        sims = [x.similarity for x in stats if x.similarity is not None]
        info["quality"] = {
            "similarity": round(float(np.mean(sims)), 4) if sims else None,
            "min_similarity": round(float(np.min(sims)), 4) if sims else None,
            "cached": sum(x.cached for x in stats), "sentences": len(stats),
            "drift": any(x.drift for x in stats),
        }
        if info["quality"]["drift"]:
            info.setdefault("warnings", []).append(
                f"some sentences drifted from the voice (similarity below {self.settings.synth.drift_warn})")
        if save:
            render = self.lib.save_render(wav, {"text": text, "voice": opts.voice, "options": opts.__dict__,
                                                "emotion_set": info.get("emotion_set")})
            single = [p for p in planned if p.voice_id]
            if len({p.voice_id for p in single}) == 1 and single:
                xv, *_ = self._prompt_for(single[0])
                np.save(self.lib.renders_dir / f"{render['id']}.xvec.npy", xv)
            info["render"] = render
        return wav, info

    # ================================================ emotion calibration

    def start_calibration(self, voice_id: str, text: str, emotions: list[str] | None,
                          alphas: list[float], seed: int, set_id: str | None) -> Job:
        sid = self.active_set_id(set_id)
        if not sid:
            raise StudioError("no emotion sets exist yet; compute one on the Emotions tab")
        vecs = self.set_vectors(sid)
        emos = [e for e in (emotions or sorted(vecs)) if e in vecs]
        if not emos:
            raise StudioError("none of those emotions are in the emotion set")
        alphas = sorted({round(float(a), 3) for a in alphas if 0 < float(a) <= 5})
        if not alphas:
            raise StudioError("give at least one intensity between 0 and 5")
        data = self.lib.load_voice(voice_id)
        if vecs[emos[0]].size != data.xvec.size:
            raise StudioError("emotion set and voice come from different models (dimension mismatch)")
        job = self.new_job("calibrate", total=1 + len(emos) * len(alphas))
        result: dict = {"voice_id": voice_id, "set_id": sid, "text": text, "seed": seed,
                        "alphas": alphas, "emotions": emos, "baseline": None, "cells": {e: [] for e in emos},
                        "current": dict((data.meta.get("settings") or {}).get("emotion_scale") or {})}
        job.result = result

        async def run():
            try:
                use_icl = bool(data.meta.get("settings", {}).get("use_icl", True))
                code = data.ref_code if use_icl else None
                ref_text = data.ref_text if use_icl else None
                lang = data.meta.get("language") or self.settings.synth.default_language
                params = self.gen_params(RenderOptions(seed=seed), data.meta)

                async def cell(xv, label):
                    raw, sim, cached = await self.synth_sentence(text, lang, xv, code, ref_text, params,
                                                                 data.xvec, True, 1)
                    wav = await asyncio.to_thread(self.postprocess, raw, 1.0)
                    r = self.lib.save_render(wav, {"text": text, "language": lang, "calibration": label})
                    np.save(self.lib.renders_dir / f"{r['id']}.xvec.npy", xv)
                    job.progress += 1
                    return {"render_id": r["id"], "similarity": None if sim is None else round(sim, 4),
                            "cached": cached}

                job.message = "baseline"
                result["baseline"] = await cell(data.xvec, "neutral")
                for e in emos:
                    for a in alphas:
                        job.message = f"{e} α{a}"
                        c = await cell(vectors.apply_emotion(data.xvec, vecs[e], a), f"{e}:{a}")
                        result["cells"][e].append({"alpha": a, **c})
                job.status, job.message = "done", "done"
            except Exception as e:
                log.exception("calibration failed")
                job.status, job.error = "error", str(e)

        asyncio.create_task(run())
        return job

    def apply_calibration(self, voice_id: str, emotion: str, alpha: float | None) -> dict:
        """Store a per-voice, per-emotion multiplier so a plain [emotion] tag lands on `alpha`."""
        meta = self.lib.get_meta(voice_id)
        st = meta.setdefault("settings", {})
        scales = dict(st.get("emotion_scale") or {})
        if alpha is None:
            scales.pop(emotion, None)
        else:
            base = self.settings.synth.default_intensity * float(st.get("intensity_scale", 1.0))
            if base <= 0:
                raise StudioError("default intensity and voice emotion scale must be above zero")
            scales[emotion] = round(float(alpha) / base, 4)
        st["emotion_scale"] = scales
        self.lib.save_meta(meta)
        return meta
