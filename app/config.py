"""Configuration: YAML file in the data dir, overridable by environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ModelPaths(BaseModel):
    base: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    customvoice: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    voicedesign: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"


class ModelSettings(BaseModel):
    paths: ModelPaths = Field(default_factory=ModelPaths)
    dir: str = "/models"
    download: Literal["update", "missing", "never"] = "update"
    revisions: dict[str, str] = Field(default_factory=dict)
    device: str = "cuda:0"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attn_implementation: str = "sdpa"
    keep_resident: list[str] = Field(default_factory=lambda: ["base"])
    preload: list[str] = Field(default_factory=lambda: ["base"])
    idle_unload_seconds: int = 300
    max_resident: int = 2


class SeparatorSettings(BaseModel):
    enabled: bool = True
    model_filename: str = "vocals_mel_band_roformer.ckpt"
    model_dir: str = ""
    idle_unload_seconds: int = 120


class LLMSettings(BaseModel):
    url: str = ""
    model: str = "qwen3-4b"
    api_key: str = ""
    timeout_seconds: float = 12.0
    disable_thinking: bool = True


class ASRSettings(BaseModel):
    url: str = ""
    model: str = "turbo"
    language: str = "en"
    timeout_seconds: float = 60.0

    @property
    def protocol(self) -> Literal["wyoming", "openai", "none"]:
        """tcp://host:port speaks Wyoming, http(s):// speaks the OpenAI transcription API, empty disables ASR."""
        u = self.url.strip().lower()
        if not u:
            return "none"
        if u.startswith(("http://", "https://")):
            return "openai"
        return "wyoming"


class WyomingSettings(BaseModel):
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 10220
    zeroconf: bool = False
    zeroconf_name: str = "voxlab"
    llm_tagging: bool = False


class SynthSettings(BaseModel):
    default_language: str = "Auto"
    sentence_max_chars: int = 220
    pause_between_sentences_ms: int = 120
    pause_between_segments_ms: int = 260
    default_intensity: float = 1.5
    max_ref_seconds: float = 20.0
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: int = 50
    repetition_penalty: float = 1.05
    output_lufs: float = -18.0
    quality_check: bool = True
    drift_warn: float = 0.6
    takes: int = 1


class CacheSettings(BaseModel):
    enabled: bool = True
    max_mb: int = 1024
    include_unseeded: bool = True


class EmotionSettings(BaseModel):
    active_set: str = ""
    emotions: dict[str, str] = Field(
        default_factory=lambda: {
            "happy": "Speak in a happy, cheerful, upbeat tone.",
            "sad": "Speak in a sad, sorrowful, downcast tone.",
            "angry": "Speak in a very angry, furious tone.",
            "surprised": "Speak in a surprised, astonished tone.",
            "fearful": "Speak in a frightened, fearful, trembling tone.",
            "excited": "Speak in an excited, energetic, enthusiastic tone.",
            "tender": "Speak in a soft, tender, affectionate tone.",
            "whisper": "Whisper quietly and breathily.",
            "sarcastic": "Speak in a dry, sarcastic tone.",
        }
    )
    neutral_instruct: str = "Speak in a calm, neutral tone."
    aliases: dict[str, list] = Field(
        default_factory=lambda: {
            "furious": ["angry", 2.2],
            "annoyed": ["angry", 0.8],
            "joyful": ["happy", 1.8],
            "cheerful": ["happy", 1.2],
            "melancholy": ["sad", 0.9],
            "crying": ["sad", 2.2],
            "shocked": ["surprised", 1.8],
            "scared": ["fearful", 1.5],
            "terrified": ["fearful", 2.2],
            "loving": ["tender", 1.3],
            "whispering": ["whisper", 1.5],
            "calm": ["neutral", 1.0],
        }
    )
    customvoice_sentences: list[str] = Field(
        default_factory=lambda: [
            "I can't believe this is happening right now.",
            "We need to talk about what you did yesterday.",
            "The package finally arrived this morning.",
            "Are you sure that's what you want to do?",
            "Everything is going to change after tonight.",
            "I left the keys on the kitchen table.",
        ]
    )
    esd_speakers: list[str] = Field(default_factory=lambda: ["0011", "0014", "0017", "0020"])
    esd_utterances_per_emotion: int = 50


class Settings(BaseModel):
    data_dir: str = "/data"
    host: str = "0.0.0.0"
    port: int = 7860
    fake_engine: bool = False
    models: ModelSettings = Field(default_factory=ModelSettings)
    separator: SeparatorSettings = Field(default_factory=SeparatorSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    asr: ASRSettings = Field(default_factory=ASRSettings)
    wyoming: WyomingSettings = Field(default_factory=WyomingSettings)
    synth: SynthSettings = Field(default_factory=SynthSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    emotions: EmotionSettings = Field(default_factory=EmotionSettings)

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)


ENV_OVERRIDES = {
    "VOXLAB_PORT": ("port", int),
    "VOXLAB_FAKE_ENGINE": ("fake_engine", lambda v: v.lower() in ("1", "true", "yes")),
    "VOXLAB_DEVICE": ("models.device", str),
    "VOXLAB_MODELS_DIR": ("models.dir", str),
    "VOXLAB_MODEL_DOWNLOAD": ("models.download", str),
    "VOXLAB_MODEL_BASE": ("models.paths.base", str),
    "VOXLAB_MODEL_CUSTOMVOICE": ("models.paths.customvoice", str),
    "VOXLAB_MODEL_VOICEDESIGN": ("models.paths.voicedesign", str),
    "VOXLAB_LLM_URL": ("llm.url", str),
    "VOXLAB_LLM_MODEL": ("llm.model", str),
    "VOXLAB_ASR_URL": ("asr.url", str),
    "VOXLAB_WYOMING_PORT": ("wyoming.port", int),
    "VOXLAB_WYOMING_ZEROCONF": ("wyoming.zeroconf", lambda v: v.lower() in ("1", "true", "yes")),
}


ENV_LOCKED: set[str] = set()

EDITABLE: dict[str, type] = {
    "llm.url": str,
    "llm.model": str,
    "llm.api_key": str,
    "llm.timeout_seconds": float,
    "llm.disable_thinking": bool,
    "asr.url": str,
    "asr.model": str,
    "asr.language": str,
    "wyoming.llm_tagging": bool,
    "synth.default_intensity": float,
    "synth.temperature": float,
    "models.idle_unload_seconds": int,
    "models.download": str,
    "synth.output_lufs": float,
    "synth.quality_check": bool,
    "synth.drift_warn": float,
    "synth.takes": int,
    "cache.enabled": bool,
    "cache.max_mb": int,
    "cache.include_unseeded": bool,
}


def get_dotted(settings: "Settings", dotted: str):
    obj = settings
    for k in dotted.split("."):
        obj = getattr(obj, k)
    return obj


def apply_setting(settings: "Settings", dotted: str, value) -> None:
    """Validate, apply in memory and persist one UI-editable setting."""
    if dotted not in EDITABLE:
        raise ValueError(f"{dotted} can't be changed from the UI")
    if dotted in ENV_LOCKED:
        raise ValueError(f"{dotted} is set by an environment variable; change it in the container config")
    kind = EDITABLE[dotted]
    if kind is bool:
        value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
    else:
        value = kind(value)
    if dotted == "models.download" and value not in ("update", "missing", "never"):
        raise ValueError("models.download must be update, missing or never")
    if dotted == "synth.takes" and not 1 <= value <= 8:
        raise ValueError("synth.takes must be between 1 and 8")
    if dotted in ("llm.url", "asr.url"):
        value = value.strip().rstrip("/")
        if value and "://" not in value:
            raise ValueError(f"{dotted} needs a scheme, e.g. http://192.168.1.10:8080 or tcp://192.168.1.10:10300")
    parts = dotted.split(".")
    parent = settings
    for k in parts[:-1]:
        parent = getattr(parent, k)
    setattr(parent, parts[-1], value)
    save_setting(dotted, value)


def config_path() -> Path:
    data_dir = os.environ.get("VOXLAB_DATA_DIR", "/data")
    return Path(os.environ.get("VOXLAB_CONFIG", str(Path(data_dir) / "config.yaml")))


def save_setting(dotted: str, value) -> None:
    """Persist one setting into config.yaml without touching the rest of the file."""
    path = config_path()
    raw = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    _set_dotted(raw, dotted, value)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))


def _set_dotted(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_settings() -> Settings:
    data_dir = os.environ.get("VOXLAB_DATA_DIR", "/data")
    cfg_path = config_path()
    raw: dict = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text()) or {}
    raw["data_dir"] = data_dir
    ENV_LOCKED.clear()
    for env, (dotted, cast) in ENV_OVERRIDES.items():
        if env in os.environ and os.environ[env] != "":
            _set_dotted(raw, dotted, cast(os.environ[env]))
            ENV_LOCKED.add(dotted)
    settings = Settings.model_validate(raw)
    settings.data_path.mkdir(parents=True, exist_ok=True)
    if not cfg_path.exists():
        cfg_path.write_text(yaml.safe_dump(settings.model_dump(exclude={"data_dir"}), sort_keys=False))
    return settings
