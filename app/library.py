"""On-disk storage for voices, emotion sets, casts, the pronunciation dictionary and temp clips."""

from __future__ import annotations

import io
import json
import re
import secrets
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .audio import read_wav, write_wav

NAME_RE = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    s = NAME_RE.sub("-", name.lower()).strip("-")
    return s or "voice"


def new_id(name: str) -> str:
    return f"{slugify(name)[:32]}-{secrets.token_hex(3)}"


def now() -> float:
    return time.time()


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


DEFAULT_VOICE_SETTINGS = {
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": None,
    "intensity_scale": 1.0,
    "use_icl": True,
}


@dataclass
class VoiceData:
    meta: dict
    xvec: np.ndarray
    ref_code: np.ndarray | None
    ref_text: str | None


class Library:
    def __init__(self, data_dir: Path):
        self.root = Path(data_dir)
        self.voices_dir = self.root / "voices"
        self.sets_dir = self.root / "emotion_sets"
        self.clips_dir = self.root / "tmp" / "clips"
        self.renders_dir = self.root / "tmp" / "renders"
        for d in (self.voices_dir, self.sets_dir, self.clips_dir, self.renders_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.casts_path = self.root / "casts.json"
        self.pron_path = self.root / "pronunciation.json"
        self._voice_cache: dict[str, tuple[float, VoiceData]] = {}

    # ----------------------------------------------------------------- voices

    def _vdir(self, voice_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]+", voice_id):
            raise KeyError(voice_id)
        return self.voices_dir / voice_id

    def list_voices(self) -> list[dict]:
        out = []
        for d in sorted(self.voices_dir.iterdir()):
            meta_path = d / "voice.json"
            if meta_path.exists():
                out.append(json.loads(meta_path.read_text()))
        out.sort(key=lambda v: v["name"].lower())
        return out

    def resolve_voice_id(self, ref: str) -> str:
        if not ref:
            raise KeyError("empty voice reference")
        try:
            if (self._vdir(ref) / "voice.json").exists():
                return ref
        except KeyError:
            pass
        low = ref.strip().lower()
        for v in self.list_voices():
            if v["name"].lower() == low or slugify(v["name"]) == slugify(ref):
                return v["id"]
        raise KeyError(f"no voice named {ref!r}")

    def get_meta(self, voice_id: str) -> dict:
        p = self._vdir(voice_id) / "voice.json"
        if not p.exists():
            raise KeyError(voice_id)
        return json.loads(p.read_text())

    def save_meta(self, meta: dict) -> None:
        meta["updated_at"] = now()
        _write_json(self._vdir(meta["id"]) / "voice.json", meta)
        self._voice_cache.pop(meta["id"], None)

    def create_voice(
        self,
        *,
        name: str,
        kind: str,
        xvec: np.ndarray,
        ref_wav: np.ndarray | None = None,
        ref_text: str | None = None,
        ref_code: np.ndarray | None = None,
        language: str = "Auto",
        description: str = "",
        lineage: dict | None = None,
        tags: list[str] | None = None,
        engine_model: str = "",
    ) -> dict:
        voice_id = new_id(name)
        d = self._vdir(voice_id)
        d.mkdir(parents=True)
        (d / "emotions").mkdir()
        np.save(d / "xvec.npy", np.asarray(xvec, dtype=np.float32))
        if ref_wav is not None:
            write_wav(d / "ref.wav", ref_wav)
        if ref_code is not None:
            np.save(d / "ref_code.npy", np.asarray(ref_code, dtype=np.int64))
        meta = {
            "id": voice_id,
            "name": name,
            "kind": kind,
            "language": language,
            "description": description,
            "ref_text": ref_text or "",
            "has_ref_audio": ref_wav is not None,
            "has_ref_code": ref_code is not None,
            "xvec_dim": int(np.asarray(xvec).size),
            "engine_model": engine_model,
            "lineage": lineage or {},
            "emotion_clips": {},
            "settings": dict(DEFAULT_VOICE_SETTINGS),
            "tags": tags or [],
            "created_at": now(),
        }
        self.save_meta(meta)
        return meta

    def set_reference(self, voice_id: str, wav: np.ndarray, text: str | None,
                      code: np.ndarray | None, xvec: np.ndarray | None = None) -> dict:
        d = self._vdir(voice_id)
        meta = self.get_meta(voice_id)
        write_wav(d / "ref.wav", wav)
        if code is not None:
            np.save(d / "ref_code.npy", np.asarray(code, dtype=np.int64))
        elif (d / "ref_code.npy").exists():
            (d / "ref_code.npy").unlink()
        if xvec is not None:
            np.save(d / "xvec.npy", np.asarray(xvec, dtype=np.float32))
        meta["ref_text"] = text or ""
        meta["has_ref_audio"] = True
        meta["has_ref_code"] = code is not None
        self.save_meta(meta)
        return meta

    def load_voice(self, voice_id: str) -> VoiceData:
        d = self._vdir(voice_id)
        mtime = (d / "voice.json").stat().st_mtime
        cached = self._voice_cache.get(voice_id)
        if cached and cached[0] == mtime:
            return cached[1]
        meta = json.loads((d / "voice.json").read_text())
        xvec = np.load(d / "xvec.npy")
        code = np.load(d / "ref_code.npy") if (d / "ref_code.npy").exists() else None
        data = VoiceData(meta=meta, xvec=xvec, ref_code=code, ref_text=meta.get("ref_text") or None)
        self._voice_cache[voice_id] = (mtime, data)
        return data

    def ref_audio_path(self, voice_id: str) -> Path:
        return self._vdir(voice_id) / "ref.wav"

    def delete_voice(self, voice_id: str) -> None:
        d = self._vdir(voice_id)
        if not d.exists():
            raise KeyError(voice_id)
        shutil.rmtree(d)
        self._voice_cache.pop(voice_id, None)

    # ------------------------------------------------------- emotion clip bank

    def add_emotion_clip(self, voice_id: str, emotion: str, wav: np.ndarray, text: str | None,
                         xvec: np.ndarray, code: np.ndarray | None, source: str) -> dict:
        emotion = emotion.strip().lower()
        if not re.fullmatch(r"[a-z0-9_-]+", emotion):
            raise ValueError("emotion names may only contain letters, digits, - and _")
        d = self._vdir(voice_id) / "emotions"
        d.mkdir(exist_ok=True)
        write_wav(d / f"{emotion}.wav", wav)
        np.save(d / f"{emotion}.xvec.npy", np.asarray(xvec, dtype=np.float32))
        code_path = d / f"{emotion}.code.npy"
        if code is not None:
            np.save(code_path, np.asarray(code, dtype=np.int64))
        elif code_path.exists():
            code_path.unlink()
        meta = self.get_meta(voice_id)
        meta["emotion_clips"][emotion] = {"text": text or "", "has_code": code is not None,
                                          "source": source, "created_at": now()}
        self.save_meta(meta)
        return meta

    def load_emotion_clip(self, voice_id: str, emotion: str) -> tuple[np.ndarray, np.ndarray | None, str | None] | None:
        meta = self.get_meta(voice_id)
        info = meta.get("emotion_clips", {}).get(emotion)
        if not info:
            return None
        d = self._vdir(voice_id) / "emotions"
        xvec = np.load(d / f"{emotion}.xvec.npy")
        code_path = d / f"{emotion}.code.npy"
        code = np.load(code_path) if code_path.exists() else None
        return xvec, code, info.get("text") or None

    def emotion_clip_path(self, voice_id: str, emotion: str) -> Path:
        return self._vdir(voice_id) / "emotions" / f"{emotion}.wav"

    def delete_emotion_clip(self, voice_id: str, emotion: str) -> dict:
        meta = self.get_meta(voice_id)
        meta.get("emotion_clips", {}).pop(emotion, None)
        d = self._vdir(voice_id) / "emotions"
        for suffix in (".wav", ".xvec.npy", ".code.npy"):
            p = d / f"{emotion}{suffix}"
            if p.exists():
                p.unlink()
        self.save_meta(meta)
        return meta

    # ------------------------------------------------------------ export/import

    def export_voice(self, voice_id: str) -> bytes:
        d = self._vdir(voice_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in d.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(d).as_posix())
            zf.writestr("voxlab_bundle.json", json.dumps({"format": 1, "type": "voice"}))
        return buf.getvalue()

    def import_voice(self, data: bytes, rename: str | None = None) -> dict:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            if "voice.json" not in names or "xvec.npy" not in names:
                raise ValueError("not a voxlab voice bundle")
            meta = json.loads(zf.read("voice.json"))
            name = rename or meta.get("name") or "imported"
            existing = {v["name"].lower() for v in self.list_voices()}
            base_name, n = name, 2
            while name.lower() in existing:
                name = f"{base_name} ({n})"
                n += 1
            voice_id = new_id(name)
            d = self._vdir(voice_id)
            d.mkdir(parents=True)
            for member in names:
                if member == "voxlab_bundle.json" or member.endswith("/"):
                    continue
                target = (d / member).resolve()
                if not str(target).startswith(str(d.resolve())):
                    raise ValueError("bundle contains unsafe paths")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
        (d / "emotions").mkdir(exist_ok=True)
        meta["id"] = voice_id
        meta["name"] = name
        meta.setdefault("settings", dict(DEFAULT_VOICE_SETTINGS))
        meta.setdefault("emotion_clips", {})
        meta["imported_at"] = now()
        self.save_meta(meta)
        return meta

    # ------------------------------------------------------------ full backup

    def backup_zip(self, config_path: Path | None = None) -> bytes:
        """Everything that defines the library: voices, emotion sets, casts, pronunciation, config."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for sub in (self.voices_dir, self.sets_dir):
                for p in sub.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(self.root).as_posix())
            for p in (self.casts_path, self.pron_path):
                if p.exists():
                    zf.write(p, p.name)
            if config_path and config_path.exists():
                zf.write(config_path, "config.yaml.reference")
            zf.writestr("voxlab_bundle.json", json.dumps({
                "format": 1, "type": "library", "created_at": now(),
                "voices": len(self.list_voices()), "emotion_sets": len(self.list_sets()),
            }))
        return buf.getvalue()

    def restore_zip(self, data: bytes, overwrite: bool = False) -> dict:
        """Merge a library backup. Existing voices/sets/casts are kept unless overwrite is set.

        config.yaml is never restored automatically; it's in the zip as config.yaml.reference.
        """
        report = {"voices": 0, "voices_skipped": 0, "emotion_sets": 0, "sets_skipped": 0,
                  "casts": 0, "casts_skipped": 0, "pronunciation_rules_added": 0}
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            try:
                bundle = json.loads(zf.read("voxlab_bundle.json"))
            except KeyError:
                raise ValueError("not a voxlab library backup") from None
            if bundle.get("type") != "library":
                raise ValueError("that's a single-voice bundle; use Import on the Voices tab")
            root = self.root.resolve()

            def extract_group(prefix: str, ok_ids: set[str]) -> None:
                for member in names:
                    if not member.startswith(prefix) or member.endswith("/"):
                        continue
                    item_id = member[len(prefix):].split("/", 1)[0]
                    if item_id not in ok_ids:
                        continue
                    target = (self.root / member).resolve()
                    if not str(target).startswith(str(root)):
                        raise ValueError("backup contains unsafe paths")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(member))

            for prefix, key, skip_key, marker in (("voices/", "voices", "voices_skipped", "voice.json"),
                                                  ("emotion_sets/", "emotion_sets", "sets_skipped", "set.json")):
                ids = {m[len(prefix):].split("/", 1)[0] for m in names
                       if m.startswith(prefix) and m.endswith("/" + marker)}
                ok = set()
                for item_id in ids:
                    if not re.fullmatch(r"[a-z0-9-]+", item_id):
                        continue
                    exists = (self.root / prefix / item_id / marker).exists()
                    if exists and not overwrite:
                        report[skip_key] += 1
                        continue
                    if exists:
                        shutil.rmtree(self.root / prefix / item_id)
                    ok.add(item_id)
                    report[key] += 1
                extract_group(prefix, ok)

            if "casts.json" in names:
                current = {c["name"].lower(): c for c in self.list_casts()}
                for c in json.loads(zf.read("casts.json")):
                    if c["name"].lower() in current and not overwrite:
                        report["casts_skipped"] += 1
                        continue
                    current[c["name"].lower()] = c
                    report["casts"] += 1
                _write_json(self.casts_path, sorted(current.values(), key=lambda c: c["name"].lower()))

            if "pronunciation.json" in names:
                rules = self.get_pronunciation()
                seen = {(r.get("match"), bool(r.get("regex"))) for r in rules}
                for r in json.loads(zf.read("pronunciation.json")):
                    if (r.get("match"), bool(r.get("regex"))) not in seen:
                        rules.append(r)
                        report["pronunciation_rules_added"] += 1
                self.save_pronunciation(rules)
        self._voice_cache.clear()
        return report

    # ------------------------------------------------------------ emotion sets

    def list_sets(self) -> list[dict]:
        out = []
        for d in sorted(self.sets_dir.iterdir()):
            p = d / "set.json"
            if p.exists():
                out.append(json.loads(p.read_text()))
        out.sort(key=lambda s: s.get("created_at", 0))
        return out

    def save_set(self, name: str, source: str, vectors: dict[str, np.ndarray], meta: dict[str, Any]) -> dict:
        set_id = new_id(name)
        d = self.sets_dir / set_id
        d.mkdir(parents=True)
        np.savez(d / "vectors.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()})
        info = {
            "id": set_id,
            "name": name,
            "source": source,
            "emotions": sorted(vectors),
            "dim": int(next(iter(vectors.values())).size) if vectors else 0,
            "norms": {k: round(float(np.linalg.norm(v)), 4) for k, v in vectors.items()},
            "meta": meta,
            "created_at": now(),
        }
        _write_json(d / "set.json", info)
        return info

    def get_set(self, set_id: str) -> dict:
        p = self.sets_dir / set_id / "set.json"
        if not re.fullmatch(r"[a-z0-9-]+", set_id) or not p.exists():
            raise KeyError(set_id)
        return json.loads(p.read_text())

    def load_set_vectors(self, set_id: str) -> dict[str, np.ndarray]:
        self.get_set(set_id)
        with np.load(self.sets_dir / set_id / "vectors.npz") as z:
            return {k: z[k] for k in z.files}

    def delete_set(self, set_id: str) -> None:
        self.get_set(set_id)
        shutil.rmtree(self.sets_dir / set_id)

    # ------------------------------------------------------------------- casts

    def list_casts(self) -> list[dict]:
        return _read_json(self.casts_path, [])

    def get_cast(self, name: str) -> dict | None:
        low = name.strip().lower()
        for c in self.list_casts():
            if c["name"].lower() == low:
                return c
        return None

    def save_cast(self, cast: dict) -> dict:
        casts = [c for c in self.list_casts() if c["name"].lower() != cast["name"].lower()]
        casts.append(cast)
        casts.sort(key=lambda c: c["name"].lower())
        _write_json(self.casts_path, casts)
        return cast

    def delete_cast(self, name: str) -> None:
        casts = [c for c in self.list_casts() if c["name"].lower() != name.lower()]
        _write_json(self.casts_path, casts)

    # ----------------------------------------------------------- pronunciation

    def get_pronunciation(self) -> list[dict]:
        return _read_json(self.pron_path, [
            {"match": "HAOS", "replace": "Home Assistant O S", "regex": False, "case_sensitive": True},
        ])

    def save_pronunciation(self, rules: list[dict]) -> list[dict]:
        for r in rules:
            if r.get("regex"):
                re.compile(r["match"])
        _write_json(self.pron_path, rules)
        return rules

    # -------------------------------------------------------------- temp clips

    def save_clip(self, wav: np.ndarray, info: dict) -> dict:
        self._expire(self.clips_dir, 86400, 400)
        clip_id = secrets.token_hex(8)
        write_wav(self.clips_dir / f"{clip_id}.wav", wav)
        info = {**info, "id": clip_id, "created_at": now(), "seconds": round(wav.size / 24000, 2)}
        _write_json(self.clips_dir / f"{clip_id}.json", info)
        return info

    def get_clip(self, clip_id: str) -> tuple[np.ndarray, dict]:
        if not re.fullmatch(r"[a-f0-9]{16}", clip_id):
            raise KeyError(clip_id)
        p = self.clips_dir / f"{clip_id}.wav"
        if not p.exists():
            raise KeyError(clip_id)
        return read_wav(p), _read_json(self.clips_dir / f"{clip_id}.json", {})

    def clip_path(self, clip_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{16}", clip_id):
            raise KeyError(clip_id)
        return self.clips_dir / f"{clip_id}.wav"

    def save_render(self, wav: np.ndarray, info: dict) -> dict:
        self._expire(self.renders_dir, 3 * 86400, 200)
        render_id = secrets.token_hex(8)
        write_wav(self.renders_dir / f"{render_id}.wav", wav)
        info = {**info, "id": render_id, "created_at": now(), "seconds": round(wav.size / 24000, 2)}
        _write_json(self.renders_dir / f"{render_id}.json", info)
        return info

    def get_render(self, render_id: str) -> tuple[np.ndarray, dict]:
        if not re.fullmatch(r"[a-f0-9]{16}", render_id):
            raise KeyError(render_id)
        p = self.renders_dir / f"{render_id}.wav"
        if not p.exists():
            raise KeyError(render_id)
        return read_wav(p), _read_json(self.renders_dir / f"{render_id}.json", {})

    def render_path(self, render_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{16}", render_id):
            raise KeyError(render_id)
        return self.renders_dir / f"{render_id}.wav"

    @staticmethod
    def _expire(d: Path, max_age: float, max_count: int) -> None:
        wavs = sorted(d.glob("*.wav"), key=lambda p: p.stat().st_mtime)
        cutoff = time.time() - max_age
        excess = len(wavs) - max_count
        for i, p in enumerate(wavs):
            if i < excess or p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                p.with_suffix(".json").unlink(missing_ok=True)
