"""Clients for the sidecar services: llama.cpp (emotion/speaker tagging) and faster-whisper (ASR)."""

from __future__ import annotations

import json
import logging
import re

import httpx
import numpy as np

from .audio import pcm16, resample
from urllib.parse import urlparse

from .config import ASRSettings, LLMSettings
from .text import Segment

log = logging.getLogger("voxlab.services")

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

TAGGER_SYSTEM = """You are a voice director for a text-to-speech engine. You receive a numbered list of text segments \
from a single message and decide how each one should be performed.

For every segment, choose:
- "emotion": one of the allowed emotion names, or "neutral" if the line is plain delivery.
- "intensity": how strongly to perform it, from 0.5 (a hint) through 1.5 (clear) to 2.5 (extreme). Most lines are 0.8 to 1.6.
- "speaker": for dialogue segments only, which character is speaking, chosen from the allowed character names, \
or "unknown". Use "unknown" for narration.

Judge emotion from what the words mean in context, not from punctuation alone. Keep characters consistent across \
the message. Narration is usually neutral or lightly colored by the scene's mood. Return JSON only."""


class Tagger:
    def __init__(self, settings: LLMSettings):
        self.s = settings

    async def health(self) -> dict:
        if not self.s.url:
            return {"ok": False, "error": "no LLM URL set (System tab)"}
        try:
            async with httpx.AsyncClient(timeout=4) as c:
                r = await c.get(f"{self.s.url.rstrip('/')}/v1/models", headers=self._headers())
                r.raise_for_status()
                models = [m.get("id") for m in r.json().get("data", [])]
                return {"ok": True, "models": models, "model_listed": self.s.model in models}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.api_key}"} if self.s.api_key else {}

    async def label(self, segments: list[Segment], emotions: list[str], characters: list[str],
                    context: str = "") -> tuple[list[Segment], dict]:
        """Fill in emotion/intensity (and dialogue speaker) for segments without explicit tags.

        Returns (segments, info). On any failure the input segments come back unchanged.
        """
        if not self.s.url:
            return segments, {"used": False, "reason": "no LLM URL set"}
        targets = [i for i, s in enumerate(segments) if s.kind != "pause"]
        if not targets:
            return segments, {"used": False, "reason": "nothing to tag"}
        allowed_emotions = sorted(set(emotions) | {"neutral"})
        allowed_speakers = sorted(set(characters)) + ["unknown"]
        lines = []
        for n, i in enumerate(targets):
            s = segments[i]
            lock = " [emotion fixed by author]" if s.explicit_emotion else ""
            who = f" speaker-hint={s.speaker}" if s.speaker else ""
            lines.append(f"{n}. ({s.kind}{who}){lock} {s.text}")
        user = (
            (f"Context: {context}\n\n" if context else "")
            + f"Allowed emotions: {', '.join(allowed_emotions)}\n"
            + f"Allowed characters: {', '.join(allowed_speakers)}\n\nSegments:\n" + "\n".join(lines)
        )
        schema = {
            "type": "object",
            "properties": {
                "labels": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "i": {"type": "integer"},
                            "emotion": {"type": "string", "enum": allowed_emotions},
                            "intensity": {"type": "number"},
                            "speaker": {"type": "string", "enum": allowed_speakers},
                        },
                        "required": ["i", "emotion", "intensity", "speaker"],
                    },
                }
            },
            "required": ["labels"],
        }
        body = {
            "model": self.s.model,
            "messages": [{"role": "system", "content": TAGGER_SYSTEM}, {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_tokens": 64 + 48 * len(targets),
            "response_format": {"type": "json_schema", "json_schema": {"name": "labels", "schema": schema}},
        }
        if self.s.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        try:
            async with httpx.AsyncClient(timeout=self.s.timeout_seconds) as c:
                r = await c.post(f"{self.s.url.rstrip('/')}/v1/chat/completions", json=body, headers=self._headers())
                r.raise_for_status()
                content = r.json()["choices"][0]["message"]["content"] or ""
            content = THINK_RE.sub("", content).strip()
            start, end = content.find("{"), content.rfind("}")
            labels = json.loads(content[start:end + 1])["labels"]
        except Exception as e:
            log.warning("LLM tagging failed, continuing untagged: %s", e)
            return segments, {"used": False, "error": str(e)}

        out = list(segments)
        applied = 0
        for lab in labels:
            n = lab.get("i")
            if not isinstance(n, int) or not 0 <= n < len(targets):
                continue
            idx = targets[n]
            s = out[idx]
            emotion = lab.get("emotion")
            speaker = lab.get("speaker")
            if not s.explicit_emotion and emotion in allowed_emotions:
                s.emotion = None if emotion == "neutral" else emotion
                try:
                    s.intensity = float(np.clip(float(lab.get("intensity", 1.0)), 0.3, 3.0))
                except (TypeError, ValueError):
                    s.intensity = None
            if s.kind == "dialogue" and not s.speaker and speaker and speaker != "unknown":
                s.speaker = speaker
            applied += 1
        return out, {"used": True, "labels": applied}


class Transcriber:
    def __init__(self, settings: ASRSettings):
        self.s = settings

    def _hostport(self) -> tuple[str, int]:
        u = urlparse(self.s.url if "://" in self.s.url else f"tcp://{self.s.url}")
        if not u.hostname:
            raise RuntimeError(f"can't parse ASR URL {self.s.url!r}; use tcp://IP:PORT")
        return u.hostname, u.port or 10300

    async def health(self) -> dict:
        if self.s.protocol == "none":
            return {"ok": False, "error": "no ASR URL set (System tab)"}
        if self.s.protocol == "openai":
            try:
                async with httpx.AsyncClient(timeout=4) as c:
                    r = await c.get(f"{self.s.url.rstrip('/')}/v1/models")
                    return {"ok": r.status_code < 500}
            except Exception as e:
                return {"ok": False, "error": str(e)}
        try:
            from wyoming.client import AsyncTcpClient
            from wyoming.info import Describe, Info
            host, port = self._hostport()
            async with AsyncTcpClient(host, port, connect_timeout=3, read_timeout=4) as c:
                await c.write_event(Describe().event())
                while True:
                    ev = await c.read_event()
                    if ev is None:
                        return {"ok": False, "error": "connection closed"}
                    if Info.is_type(ev.type):
                        info = Info.from_event(ev)
                        return {"ok": True, "asr": [p.name for p in info.asr]}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    async def transcribe(self, wav24k: np.ndarray) -> str:
        if self.s.protocol == "none":
            raise RuntimeError("no ASR URL set; add one on the System tab")
        wav16 = resample(wav24k, 24000, 16000)
        if self.s.protocol == "openai":
            from .audio import wav_bytes
            files = {"file": ("ref.wav", wav_bytes(wav16, 16000), "audio/wav")}
            data = {"model": self.s.model}
            if self.s.language:
                data["language"] = self.s.language
            async with httpx.AsyncClient(timeout=self.s.timeout_seconds) as c:
                r = await c.post(f"{self.s.url.rstrip('/')}/v1/audio/transcriptions", files=files, data=data)
                r.raise_for_status()
                return (r.json().get("text") or "").strip()

        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        from wyoming.client import AsyncTcpClient
        rate, width, channels = 16000, 2, 1
        pcm = pcm16(wav16)
        host, port = self._hostport()
        async with AsyncTcpClient(host, port, connect_timeout=5,
                                  read_timeout=self.s.timeout_seconds) as c:
            await c.write_event(Transcribe(language=self.s.language or None).event())
            await c.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
            step = rate * width
            for i in range(0, len(pcm), step):
                await c.write_event(AudioChunk(rate=rate, width=width, channels=channels, audio=pcm[i:i + step]).event())
            await c.write_event(AudioStop().event())
            while True:
                ev = await c.read_event()
                if ev is None:
                    raise RuntimeError("ASR server closed the connection without a transcript")
                if Transcript.is_type(ev.type):
                    return Transcript.from_event(ev).text.strip()
