"""FastAPI app: web UI, studio API, OpenAI-compatible speech endpoint, Wyoming server lifecycle."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__, audio
from .config import (EDITABLE, ENV_LOCKED, apply_setting, config_path, get_dotted, load_settings,
                     save_setting)
from .engine import MODEL_KINDS, make_engine
from .library import Library
from .model_store import TTS_KINDS, ModelStore, prepare_env
from .studio import RenderOptions, Studio, StudioError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voxlab")

settings = load_settings()
prepare_env(settings)
store = ModelStore(settings)
engine = make_engine(settings, store)
library = Library(settings.data_path)
studio = Studio(settings, engine, library)
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    tasks = [asyncio.create_task(engine.start())]
    if settings.wyoming.enabled:
        from .wyoming_server import start_background
        tasks.append(start_background(studio))
    yield
    for t in tasks:
        t.cancel()
    await engine.stop()


app = FastAPI(title="voxlab", version=__version__, lifespan=lifespan)


@app.exception_handler(StudioError)
async def studio_error(_req: Request, exc: StudioError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(KeyError)
async def key_error(_req: Request, exc: KeyError):
    return JSONResponse({"error": f"not found: {exc.args[0] if exc.args else ''}"}, status_code=404)


@app.exception_handler(ValueError)
async def value_error(_req: Request, exc: ValueError):
    return JSONResponse({"error": str(exc)}, status_code=400)


def wav_response(path: Path) -> FileResponse:
    if not path.exists():
        raise HTTPException(404, "audio not found")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


# ===================================================================== UI

@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


# ================================================================= status

@app.get("/api/status")
async def status():
    llm, asr = await asyncio.gather(studio.tagger.health(), studio.asr.health())
    return {
        "version": __version__,
        "engine": engine.status(),
        "llm": {"url": settings.llm.url, "model": settings.llm.model, **llm},
        "asr": {"protocol": settings.asr.protocol, "url": settings.asr.url, **asr},
        "wyoming": {"enabled": settings.wyoming.enabled, "port": settings.wyoming.port},
        "counts": {"voices": len(library.list_voices()), "casts": len(library.list_casts()),
                   "emotion_sets": len(library.list_sets())},
        "models": store.status(),
        "cache": studio.cache.stats(),
    }


@app.get("/api/meta")
async def meta():
    return {
        "languages": ["Auto", "English", "Chinese", "Japanese", "Korean", "German", "French", "Russian",
                      "Portuguese", "Spanish", "Italian"],
        "emotions": sorted(settings.emotions.emotions),
        "emotion_instructs": settings.emotions.emotions,
        "known_emotions": sorted(studio.known_emotions()),
        "aliases": settings.emotions.aliases,
        "active_set": studio.active_set_id(None),
        "default_intensity": settings.synth.default_intensity,
        "drift_warn": settings.synth.drift_warn,
        "esd_speakers": settings.emotions.esd_speakers,
        "customvoice_sentences": settings.emotions.customvoice_sentences,
        "separator_enabled": settings.separator.enabled,
        "asr_enabled": settings.asr.protocol != "none",
    }


def _settings_view() -> dict:
    values = {}
    for key in EDITABLE:
        val = get_dotted(settings, key)
        values[key] = ("********" if val else "") if key == "llm.api_key" else val
    return {"values": values, "locked": sorted(ENV_LOCKED & set(EDITABLE))}


@app.get("/api/settings")
async def get_settings():
    return _settings_view()


@app.put("/api/settings")
async def put_settings(changes: dict[str, Any]):
    for key, val in changes.items():
        if key == "llm.api_key" and val == "********":
            continue
        apply_setting(settings, key, val)
    return _settings_view()


class SyncReq(BaseModel):
    kinds: list[str] | None = None
    force: bool = False


@app.get("/api/models")
async def models_status():
    return store.status()


@app.post("/api/models/sync")
async def models_sync(body: SyncReq):
    kinds = body.kinds or list(TTS_KINDS)
    bad = [k for k in kinds if k not in TTS_KINDS]
    if bad:
        raise StudioError(f"unknown models {bad}")

    def work():
        for k in kinds:
            store.sync(k, force=body.force)

    asyncio.get_running_loop().run_in_executor(None, work)
    await asyncio.sleep(0.2)
    return store.status()


@app.get("/api/cache")
async def cache_stats():
    return studio.cache.stats()


@app.delete("/api/cache")
async def cache_clear():
    return {"cleared": await asyncio.to_thread(studio.cache.clear)}


@app.get("/api/backup")
async def backup():
    import time as _t
    data = await asyncio.to_thread(library.backup_zip, config_path())
    fname = f"voxlab-backup-{_t.strftime('%Y%m%d-%H%M%S')}.zip"
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.post("/api/restore")
async def restore(file: UploadFile = File(...), overwrite: bool = Form(False)):
    report = await asyncio.to_thread(library.restore_zip, await file.read(), overwrite)
    for s_id in list(studio._set_cache):
        studio.invalidate_set(s_id)
    return report


@app.post("/api/models/{kind}/{action}")
async def model_action(kind: str, action: str):
    if kind not in MODEL_KINDS or action not in ("load", "unload"):
        raise HTTPException(400, "bad model action")
    fn = engine.ensure if action == "load" else engine.unload
    await engine.run(f"{action} {kind}", fn, kind)
    return engine.status()


# ================================================================== clips

@app.post("/api/clips")
async def upload_clip(
    file: UploadFile = File(...),
    isolate_vocals: bool = Form(False),
    cleanup: bool = Form(True),
    transcribe: bool = Form(True),
    transcript: str = Form(""),
):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty upload")
    return await studio.prepare_clip(data, isolate_vocals=isolate_vocals, cleanup=cleanup,
                                     transcribe=transcribe, transcript=transcript.strip() or None)


@app.get("/api/clips/{clip_id}.wav")
async def clip_audio(clip_id: str):
    return wav_response(library.clip_path(clip_id))


# ================================================================= voices

class FromClip(BaseModel):
    clip_id: str
    name: str
    transcript: str | None = None
    kind: str = "clone"
    language: str = "Auto"
    description: str = ""
    use_icl: bool = True
    tags: list[str] = Field(default_factory=list)


class FromRender(BaseModel):
    render_id: str
    name: str
    description: str = ""


class VoicePatch(BaseModel):
    name: str | None = None
    language: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    settings: dict[str, Any] | None = None


class BakeReq(BaseModel):
    text: str = "Hello there. This is how I sound when I'm just talking normally, nothing special."
    seed: int | None = None


class ReferenceReq(BaseModel):
    clip_id: str
    transcript: str | None = None
    keep_xvec: bool = False


@app.get("/api/voices")
async def list_voices():
    return library.list_voices()


@app.get("/api/voices/{voice_id}")
async def get_voice(voice_id: str):
    return library.get_meta(voice_id)


@app.patch("/api/voices/{voice_id}")
async def patch_voice(voice_id: str, body: VoicePatch):
    meta = library.get_meta(voice_id)
    if body.name is not None:
        name = body.name.strip()
        if not name:
            raise StudioError("name can't be empty")
        clash = [v for v in library.list_voices() if v["name"].lower() == name.lower() and v["id"] != voice_id]
        if clash:
            raise StudioError(f"a voice named {name!r} already exists")
        meta["name"] = name
    for field in ("language", "description", "tags"):
        val = getattr(body, field)
        if val is not None:
            meta[field] = val
    if body.settings is not None:
        meta.setdefault("settings", {}).update(body.settings)
    library.save_meta(meta)
    return meta


@app.delete("/api/voices/{voice_id}")
async def delete_voice(voice_id: str):
    library.delete_voice(voice_id)
    return {"ok": True}


@app.get("/api/voices/{voice_id}/ref.wav")
async def voice_ref(voice_id: str):
    return wav_response(library.ref_audio_path(voice_id))


def _check_unique(name: str) -> str:
    name = name.strip()
    if not name:
        raise StudioError("give the voice a name")
    if any(v["name"].lower() == name.lower() for v in library.list_voices()):
        raise StudioError(f"a voice named {name!r} already exists")
    if library.get_cast(name):
        raise StudioError(f"a cast named {name!r} already exists")
    return name


@app.post("/api/voices/from_clip")
async def voice_from_clip(body: FromClip):
    name = _check_unique(body.name)
    return await studio.create_from_clip(body.clip_id, name=name, transcript=body.transcript, kind=body.kind,
                                         language=body.language, description=body.description,
                                         use_icl=body.use_icl, tags=body.tags)


@app.post("/api/voices/from_render")
async def voice_from_render(body: FromRender):
    name = _check_unique(body.name)
    return await studio.voice_from_render(body.render_id, name, body.description)


class CalibrateReq(BaseModel):
    text: str = "I really can't believe you'd say something like that to me."
    emotions: list[str] | None = None
    alphas: list[float] = Field(default_factory=lambda: [0.75, 1.5, 2.25, 3.0])
    seed: int = 1234
    emotion_set: str | None = None


class CalibrationPick(BaseModel):
    emotion: str
    alpha: float | None = None


class CheckReq(BaseModel):
    text: str = "This is a quick check to see how closely I still sound like myself."
    takes: int = 1


@app.post("/api/voices/{voice_id}/calibrate")
async def calibrate(voice_id: str, body: CalibrateReq):
    library.get_meta(voice_id)
    return studio.start_calibration(voice_id, body.text, body.emotions, body.alphas, body.seed,
                                    body.emotion_set).to_dict()


@app.post("/api/voices/{voice_id}/calibration")
async def calibration_pick(voice_id: str, body: CalibrationPick):
    return studio.apply_calibration(voice_id, body.emotion.strip().lower(), body.alpha)


@app.post("/api/voices/{voice_id}/check")
async def check_voice(voice_id: str, body: CheckReq):
    meta = library.get_meta(voice_id)
    _wav, info = await studio.render(body.text, RenderOptions(voice=meta["id"], use_cache=False, takes=body.takes,
                                                              llm_tagging=False, roleplay=False))
    return {"render": info["render"], "quality": info["quality"], "sentences": info["sentences"]}


@app.post("/api/voices/{voice_id}/bake")
async def bake(voice_id: str, body: BakeReq):
    return await studio.bake_reference(voice_id, body.text, body.seed)


@app.post("/api/voices/{voice_id}/reference")
async def replace_ref(voice_id: str, body: ReferenceReq):
    return await studio.replace_reference(voice_id, body.clip_id, body.transcript, body.keep_xvec)


@app.get("/api/voices/{voice_id}/export")
async def export_voice(voice_id: str):
    meta = library.get_meta(voice_id)
    data = library.export_voice(voice_id)
    fname = f"{meta['id']}.voxlab.zip"
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.post("/api/voices/import")
async def import_voice(file: UploadFile = File(...), name: str = Form("")):
    return library.import_voice(await file.read(), name.strip() or None)


# ------------------------------------------------------------ emotion bank

class EmoFromClip(BaseModel):
    clip_id: str
    transcript: str | None = None


class EmoFromRender(BaseModel):
    render_id: str


class EmoDesign(BaseModel):
    text: str
    count: int = 2


@app.post("/api/voices/{voice_id}/emotions/{emotion}/from_clip")
async def emo_from_clip(voice_id: str, emotion: str, body: EmoFromClip):
    return await studio.emotion_clip_from_clip(voice_id, emotion, body.clip_id, body.transcript)


@app.post("/api/voices/{voice_id}/emotions/{emotion}/from_render")
async def emo_from_render(voice_id: str, emotion: str, body: EmoFromRender):
    return await studio.emotion_clip_from_render(voice_id, emotion, body.render_id)


@app.post("/api/voices/{voice_id}/emotions/{emotion}/design")
async def emo_design(voice_id: str, emotion: str, body: EmoDesign):
    return await studio.design_emotion_candidates(voice_id, emotion, body.text, body.count)


@app.delete("/api/voices/{voice_id}/emotions/{emotion}")
async def emo_delete(voice_id: str, emotion: str):
    return library.delete_emotion_clip(voice_id, emotion)


@app.get("/api/voices/{voice_id}/emotions/{emotion}.wav")
async def emo_audio(voice_id: str, emotion: str):
    return wav_response(library.emotion_clip_path(voice_id, emotion))


# ======================================================== design / presets

class DesignReq(BaseModel):
    description: str
    text: str = "Hello there. This is how I sound when I'm just talking normally, nothing special."
    language: str = "Auto"
    count: int = 3
    seed: int | None = None


class PresetReq(BaseModel):
    speaker: str
    text: str = "Hello there. This is how I sound when I'm just talking normally, nothing special."
    language: str = "Auto"
    instruct: str = ""
    count: int = 1
    seed: int | None = None


@app.post("/api/design")
async def design(body: DesignReq):
    return await studio.design_candidates(body.description, body.text, body.language, body.count, body.seed)


@app.get("/api/presets")
async def presets():
    return await engine.run("list speakers", engine.custom_speakers)


@app.post("/api/presets/render")
async def preset_render(body: PresetReq):
    return await studio.preset_candidates(body.speaker, body.text, body.language, body.instruct,
                                          body.count, body.seed)


# ========================================================== blend / mutate

class BlendReq(BaseModel):
    parents: list[dict]
    text: str
    language: str = "Auto"
    seed: int | None = None


class MutateReq(BaseModel):
    voice: str
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    text: str
    language: str = "Auto"
    seed: int | None = None


@app.post("/api/blend/preview")
async def blend_preview(body: BlendReq):
    return await studio.blend_preview(body.parents, body.text, body.language, body.seed)


@app.post("/api/mutate/preview")
async def mutate_preview(body: MutateReq):
    return await studio.mutate_preview(body.voice, body.op, body.params, body.text, body.language, body.seed)


# ================================================================ render

class RenderReq(BaseModel):
    text: str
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

    def options(self) -> RenderOptions:
        return RenderOptions(**self.model_dump(exclude={"text"}))


@app.post("/api/plan")
async def plan(body: RenderReq):
    planned, info = await studio.plan(body.text, body.options())
    return {**info, "plan": [p.to_dict() for p in planned]}


@app.post("/api/render")
async def render(body: RenderReq):
    if not body.text.strip():
        raise StudioError("nothing to say")
    _wav, info = await studio.render(body.text, body.options())
    return info


@app.get("/api/renders/{render_id}.wav")
async def render_audio(render_id: str):
    return wav_response(library.render_path(render_id))


# ========================================================== emotion sets

class CVSetReq(BaseModel):
    name: str = "customvoice"
    speakers: list[str] | None = None
    emotions: list[str] | None = None
    sentences: list[str] | None = None
    language: str = "English"


class ESDSetReq(BaseModel):
    name: str = "esd"
    path: str = "/esd"
    speakers: list[str] | None = None
    per_emotion: int | None = None


class BankSetReq(BaseModel):
    name: str = "my-bank"


class ActiveSetReq(BaseModel):
    id: str


@app.get("/api/emotion_sets")
async def list_sets():
    return {"sets": library.list_sets(), "active": studio.active_set_id(None)}


@app.post("/api/emotion_sets/customvoice")
async def set_customvoice(body: CVSetReq):
    job = studio.start_set_from_customvoice(body.name, body.speakers, body.emotions, body.sentences, body.language)
    return job.to_dict()


@app.post("/api/emotion_sets/esd")
async def set_esd(body: ESDSetReq):
    return studio.start_set_from_esd(body.name, body.path, body.speakers, body.per_emotion).to_dict()


@app.post("/api/emotion_sets/bank")
async def set_bank(body: BankSetReq):
    return studio.set_from_bank(body.name)


@app.post("/api/emotion_sets/active")
async def set_active(body: ActiveSetReq):
    library.get_set(body.id)
    settings.emotions.active_set = body.id
    save_setting("emotions.active_set", body.id)
    return {"active": body.id}


@app.delete("/api/emotion_sets/{set_id}")
async def delete_set(set_id: str):
    library.delete_set(set_id)
    studio.invalidate_set(set_id)
    if settings.emotions.active_set == set_id:
        settings.emotions.active_set = ""
        save_setting("emotions.active_set", "")
    return {"ok": True}


@app.get("/api/jobs")
async def jobs():
    return sorted((j.to_dict() for j in studio.jobs.values()), key=lambda j: -j["started_at"])


@app.get("/api/jobs/{job_id}")
async def job(job_id: str):
    if job_id not in studio.jobs:
        raise HTTPException(404, "no such job")
    return studio.jobs[job_id].to_dict()


# ======================================================= casts / pronunciation

class Cast(BaseModel):
    name: str
    default_voice: str | None = None
    narrator_voice: str | None = None
    narration: str = "voice"
    characters: dict[str, str] = Field(default_factory=dict)
    roleplay: bool = True
    plain_text_is: str = "auto"
    llm_tagging: bool = True
    emotion_set: str | None = None


@app.get("/api/casts")
async def list_casts():
    return library.list_casts()


@app.put("/api/casts")
async def save_cast(body: Cast):
    name = body.name.strip()
    if not name:
        raise StudioError("give the cast a name")
    if any(v["name"].lower() == name.lower() for v in library.list_voices()):
        raise StudioError(f"a voice is already named {name!r}; casts and voices share one namespace")
    if body.narration not in ("voice", "skip", "character"):
        raise StudioError("narration must be voice, skip or character")
    if body.plain_text_is not in ("auto", "narration", "dialogue"):
        raise StudioError("plain_text_is must be auto, narration or dialogue")
    return library.save_cast({**body.model_dump(), "name": name})


@app.delete("/api/casts/{name}")
async def delete_cast(name: str):
    library.delete_cast(name)
    return {"ok": True}


@app.get("/api/pronunciation")
async def get_pron():
    return library.get_pronunciation()


@app.put("/api/pronunciation")
async def put_pron(rules: list[dict]):
    return library.save_pronunciation(rules)


# ================================================= OpenAI-compatible speech

class SpeechReq(BaseModel):
    model: str = "voxlab"
    input: str
    voice: str = ""
    response_format: str = "mp3"
    speed: float = 1.0
    instructions: str | None = None
    stream: bool = False
    emotion_set: str | None = None
    llm_tagging: bool | None = None
    roleplay: bool | None = None
    seed: int | None = None
    takes: int | None = None


@app.get("/v1/models")
async def oa_models():
    ids = ["voxlab", "voxlab-rp", "tts-1", "tts-1-hd", "gpt-4o-mini-tts"]
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "voxlab"} for i in ids]}


@app.get("/v1/audio/voices")
async def oa_voices():
    voices = [{"id": v["name"], "name": v["name"], "kind": v["kind"]} for v in library.list_voices()]
    voices += [{"id": c["name"], "name": c["name"], "kind": "cast"} for c in library.list_casts()]
    return {"voices": voices}


@app.post("/v1/audio/speech")
async def oa_speech(body: SpeechReq):
    fmt = body.response_format.lower()
    if fmt not in audio.FORMAT_MEDIA_TYPES:
        raise StudioError(f"unsupported response_format {fmt!r}")
    default_emotion = None
    if body.instructions:
        word = body.instructions.strip().lower().rstrip(".")
        if word in studio.known_emotions() or word in studio.aliases():
            default_emotion = word
    opts = RenderOptions(
        voice=body.voice, emotion_set=body.emotion_set, llm_tagging=body.llm_tagging,
        roleplay=True if body.model == "voxlab-rp" and body.roleplay is None else body.roleplay,
        default_emotion=default_emotion, speed=body.speed, seed=body.seed, takes=body.takes,
        context="" if default_emotion else (body.instructions or ""),
    )
    planned, _info = await studio.plan(body.input, opts)
    streamable = fmt in ("pcm", "wav")
    if body.stream and streamable:
        async def gen():
            if fmt == "wav":
                yield audio.streaming_wav_header()
            async for wav in studio.render_stream(planned, opts):
                yield audio.pcm16(wav)
        return StreamingResponse(gen(), media_type=audio.FORMAT_MEDIA_TYPES[fmt],
                                 headers={"X-Sample-Rate": str(audio.SAMPLE_RATE)})
    parts = [w async for w in studio.render_stream(planned, opts)]
    wav = audio.concat(parts)
    data = await asyncio.to_thread(audio.encode, wav, fmt)
    return Response(data, media_type=audio.FORMAT_MEDIA_TYPES[fmt],
                    headers={"X-Sample-Rate": str(audio.SAMPLE_RATE)})


def run() -> None:
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
