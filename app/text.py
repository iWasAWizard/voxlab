"""Text preprocessing: pronunciation rules, inline tags, roleplay splitting and sentence chunking.

Inline tags (square brackets):
  [angry]          set emotion for following text (intensity from defaults)
  [angry:2.0]      set emotion with explicit intensity (alpha multiplier)
  [neutral]        clear emotion
  [voice:Lilly]    switch voice/character for following text
  [pause:400]      insert 400 ms of silence
Unknown bracket tags like [OOC] or [laughs] are stripped by default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Literal

TAG_RE = re.compile(r"\[\s*([A-Za-z][\w-]*)\s*(?::\s*([^\]]*?))?\s*\]")
QUOTE_RE = re.compile(r"(“[^”]*”|\"[^\"]*\"|«[^»]*»|\*[^*\n]+\*)")
SPEAKER_LINE_RE = re.compile(r"^\s*([A-Z][\w'\- ]{0,30}?)\s*:\s+(.*)$")
SENTENCE_RE = re.compile(r"(?<=[.!?…])[\"”’')\]]*\s+|\n+")
WORDY_RE = re.compile(r"[^\W_]", re.UNICODE)

Kind = Literal["dialogue", "narration", "plain", "pause"]


@dataclass
class Segment:
    text: str
    kind: Kind = "plain"
    speaker: str | None = None
    voice: str | None = None
    emotion: str | None = None
    intensity: float | None = None
    explicit_emotion: bool = False
    pause_ms: int = 0

    def key(self):
        return (self.kind, self.speaker, self.voice, self.emotion, self.intensity, self.explicit_emotion)

    def to_dict(self) -> dict:
        return {
            "text": self.text, "kind": self.kind, "speaker": self.speaker, "voice": self.voice,
            "emotion": self.emotion, "intensity": self.intensity, "explicit_emotion": self.explicit_emotion,
            "pause_ms": self.pause_ms,
        }


@dataclass
class SplitOptions:
    roleplay: bool = False
    plain_text_is: Literal["auto", "narration", "dialogue"] = "auto"
    speaker_prefixes: bool = True
    known_characters: list[str] = field(default_factory=list)
    strip_unknown_tags: bool = True


def apply_pronunciation(text: str, rules: list[dict]) -> str:
    for r in rules:
        match = r.get("match") or ""
        if not match:
            continue
        flags = 0 if r.get("case_sensitive") else re.IGNORECASE
        repl = r.get("replace", "")
        if r.get("regex"):
            text = re.sub(match, repl, text, flags=flags)
        else:
            pattern = re.escape(match)
            if re.match(r"\w", match[0]):
                pattern = r"(?<!\w)" + pattern
            if re.match(r"\w", match[-1]):
                pattern = pattern + r"(?!\w)"
            text = re.sub(pattern, lambda _m: repl, text, flags=flags)
    return text


def clean_ws(s: str) -> str:
    return re.sub(r"[ \t]+", " ", s).strip()


def _split_speaker_lines(text: str, opts: SplitOptions) -> list[tuple[str | None, str]]:
    """Split into (speaker, text) blocks using 'Name: line' prefixes."""
    known = {c.lower() for c in opts.known_characters}
    blocks: list[tuple[str | None, str]] = []
    for line in text.split("\n"):
        m = SPEAKER_LINE_RE.match(line) if opts.speaker_prefixes else None
        if m and (not known or m.group(1).strip().lower() in known):
            blocks.append((m.group(1).strip(), m.group(2)))
        else:
            if blocks and blocks[-1][0] is None:
                blocks[-1] = (None, blocks[-1][1] + "\n" + line)
            else:
                blocks.append((None, line))
    return blocks


def _roleplay_pieces(text: str, opts: SplitOptions) -> list[tuple[Kind, str | None, str]]:
    has_quotes = bool(re.search(r"[\"“«]", text))
    if opts.plain_text_is == "auto":
        plain_kind: Kind = "narration" if has_quotes else "dialogue"
    else:
        plain_kind = opts.plain_text_is  # type: ignore[assignment]
    pieces: list[tuple[Kind, str | None, str]] = []
    for speaker, block in _split_speaker_lines(text, opts):
        block_plain: Kind = "dialogue" if speaker and not has_quotes else plain_kind
        pos = 0
        for m in QUOTE_RE.finditer(block):
            if m.start() > pos:
                pieces.append((block_plain, speaker if block_plain == "dialogue" else None, block[pos:m.start()]))
            tok = m.group(0)
            if tok.startswith("*"):
                pieces.append(("narration", None, tok[1:-1]))
            else:
                pieces.append(("dialogue", speaker, tok[1:-1]))
            pos = m.end()
        if pos < len(block):
            pieces.append((block_plain, speaker if block_plain == "dialogue" else None, block[pos:]))
    return pieces


def new_state() -> dict:
    return {"emotion": None, "intensity": None, "voice": None, "explicit": False}


def parse(text: str, *, known_emotions: set[str], aliases: dict[str, tuple[str, float]],
          opts: SplitOptions | None = None, state: dict | None = None) -> list[Segment]:
    """Turn raw text into ordered segments with kind/speaker/voice/emotion state applied.

    Pass the same `state` dict across calls to carry tag state over streamed chunks.
    """
    opts = opts or SplitOptions()
    if opts.roleplay:
        pieces = _roleplay_pieces(text, opts)
    else:
        pieces = [("plain", None, text)]

    if state is None:
        state = new_state()
    segs: list[Segment] = []

    def emit(kind: Kind, speaker: str | None, chunk: str) -> None:
        chunk = clean_ws(chunk.replace("\n", " "))
        if not chunk or not WORDY_RE.search(chunk):
            return
        segs.append(Segment(
            text=chunk, kind=kind, speaker=speaker, voice=state["voice"],
            emotion=state["emotion"], intensity=state["intensity"], explicit_emotion=state["explicit"],
        ))

    for kind, speaker, piece in pieces:
        pos = 0
        for m in TAG_RE.finditer(piece):
            name = m.group(1).lower()
            arg = (m.group(2) or "").strip()
            is_known = name in known_emotions or name in aliases or name in ("neutral", "voice", "pause")
            if not is_known:
                if opts.strip_unknown_tags:
                    emit(kind, speaker, piece[pos:m.start()])
                    pos = m.end()
                continue
            emit(kind, speaker, piece[pos:m.start()])
            pos = m.end()
            if name == "voice":
                state["voice"] = arg or None
            elif name == "pause":
                try:
                    ms = int(float(arg or "300"))
                except ValueError:
                    ms = 300
                segs.append(Segment(text="", kind="pause", pause_ms=max(0, min(ms, 10000))))
            elif name == "neutral":
                state.update(emotion=None, intensity=None, explicit=True)
            else:
                emo, base_intensity = (name, None)
                if name in aliases:
                    emo, base_intensity = aliases[name]
                intensity = base_intensity
                if arg:
                    try:
                        intensity = float(arg)
                    except ValueError:
                        pass
                state.update(emotion=None if emo == "neutral" else emo, intensity=intensity, explicit=True)
        emit(kind, speaker, piece[pos:])
    return merge(segs)


def merge(segs: list[Segment]) -> list[Segment]:
    out: list[Segment] = []
    for s in segs:
        if out and s.kind != "pause" and out[-1].kind != "pause" and out[-1].key() == s.key():
            out[-1] = replace(out[-1], text=f"{out[-1].text} {s.text}")
        else:
            out.append(s)
    return out


def split_sentences(text: str, max_chars: int) -> list[str]:
    """Split into sentences, then pack short ones together up to max_chars."""
    parts = [p.strip() for p in SENTENCE_RE.split(text) if p and p.strip()]
    pieces: list[str] = []
    for p in parts:
        while len(p) > max_chars:
            cut = max(p.rfind(", ", 0, max_chars), p.rfind("; ", 0, max_chars), p.rfind(" ", 0, max_chars))
            if cut <= 0:
                cut = max_chars
            pieces.append(p[:cut + 1].strip())
            p = p[cut + 1:].strip()
        if p:
            pieces.append(p)
    packed: list[str] = []
    for p in pieces:
        if packed and len(packed[-1]) + 1 + len(p) <= max_chars and len(packed[-1]) < max_chars // 3:
            packed[-1] = f"{packed[-1]} {p}"
        else:
            packed.append(p)
    return packed


class SentenceBuffer:
    """Accumulates streamed text and yields complete sentences (for Wyoming streaming synthesis)."""

    def __init__(self, min_chars: int = 12):
        self.buf = ""
        self.min_chars = min_chars

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while True:
            best = None
            for m in SENTENCE_RE.finditer(self.buf):
                if m.end() >= self.min_chars and not self._inside_open_tag(self.buf[:m.end()]):
                    best = m
                    break
            if best is None:
                break
            sentence = self.buf[:best.end()].strip()
            self.buf = self.buf[best.end():]
            if sentence:
                out.append(sentence)
        return out

    def flush(self) -> str:
        rest, self.buf = self.buf.strip(), ""
        return rest

    @staticmethod
    def _inside_open_tag(s: str) -> bool:
        return s.rfind("[") > s.rfind("]")
