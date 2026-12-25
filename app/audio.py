"""Audio I/O and processing. Internally everything is mono float32 at SAMPLE_RATE."""

from __future__ import annotations

import io
import shutil
import struct
import subprocess

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000

FORMAT_MEDIA_TYPES = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "flac": "audio/flac",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
}


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def decode_any(data: bytes, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode arbitrary audio bytes (wav, mp3, webm/opus from a browser mic, ...) to mono float32."""
    if have_ffmpeg():
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
            input=data, capture_output=True, check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"could not decode audio: {proc.stderr.decode(errors='replace').strip()}")
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    else:
        wav, in_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        wav = resample(wav, in_sr, sr)
    if wav.size == 0:
        raise ValueError("decoded audio is empty")
    return wav


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    import librosa
    return librosa.resample(wav.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def to_mono_float(wav: np.ndarray) -> np.ndarray:
    w = np.asarray(wav, dtype=np.float32)
    if w.ndim == 2:
        w = w.mean(axis=1) if w.shape[1] <= 2 else w.mean(axis=0)
    return w


def read_wav(path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(wav.mean(axis=1), sr, SAMPLE_RATE)


def write_wav(path, wav: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    sf.write(str(path), np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16")


def wav_bytes(wav: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def pcm16(wav: np.ndarray) -> bytes:
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def streaming_wav_header(sr: int = SAMPLE_RATE, channels: int = 1, bits: int = 16) -> bytes:
    """WAV header with max-size fields so players read until EOF (same trick llama.cpp uses)."""
    byte_rate = sr * channels * bits // 8
    block_align = channels * bits // 8
    return (
        b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, sr, byte_rate, block_align, bits)
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    )


def encode(wav: np.ndarray, fmt: str, sr: int = SAMPLE_RATE) -> bytes:
    fmt = fmt.lower()
    if fmt == "wav":
        return wav_bytes(wav, sr)
    if fmt == "pcm":
        return pcm16(wav)
    if fmt == "flac":
        buf = io.BytesIO()
        sf.write(buf, np.clip(wav, -1.0, 1.0), sr, format="FLAC")
        return buf.getvalue()
    if fmt in ("mp3", "opus", "aac"):
        if not have_ffmpeg():
            raise ValueError(f"{fmt} output needs ffmpeg in the container")
        args = {"mp3": ["-f", "mp3", "-b:a", "128k"],
                "opus": ["-f", "ogg", "-c:a", "libopus", "-b:a", "64k"],
                "aac": ["-f", "adts", "-c:a", "aac", "-b:a", "128k"]}[fmt]
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1",
             "-i", "pipe:0", *args, "pipe:1"],
            input=pcm16(wav), capture_output=True, check=False,
        )
        if proc.returncode != 0:
            raise ValueError(proc.stderr.decode(errors="replace").strip())
        return proc.stdout
    raise ValueError(f"unsupported format: {fmt}")


def change_speed(wav: np.ndarray, speed: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pitch-preserving tempo change via ffmpeg atempo (chained for values outside 0.5..2.0)."""
    if abs(speed - 1.0) < 1e-3 or wav.size == 0:
        return wav
    if not have_ffmpeg():
        return wav
    speed = float(np.clip(speed, 0.25, 4.0))
    filters = []
    s = speed
    while s > 2.0:
        filters.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        filters.append("atempo=0.5")
        s /= 0.5
    filters.append(f"atempo={s:.4f}")
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1",
         "-i", "pipe:0", "-filter:a", ",".join(filters), "-f", "f32le", "pipe:1"],
        input=wav.astype(np.float32).tobytes(), capture_output=True, check=False,
    )
    if proc.returncode != 0:
        return wav
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def silence(ms: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    return np.zeros(int(sr * ms / 1000), dtype=np.float32)


def highpass(wav: np.ndarray, cutoff_hz: float = 70.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, wav).astype(np.float32)


def trim_silence(wav: np.ndarray, top_db: float = 35.0, pad_ms: int = 150, sr: int = SAMPLE_RATE) -> np.ndarray:
    import librosa
    if wav.size == 0:
        return wav
    _, (start, end) = librosa.effects.trim(wav, top_db=top_db, frame_length=1024, hop_length=256)
    pad = int(sr * pad_ms / 1000)
    return wav[max(0, start - pad): min(wav.size, end + pad)].astype(np.float32)


def normalize_loudness(wav: np.ndarray, target_lufs: float = -20.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Loudness-normalize, then limit peaks to -1 dBFS."""
    if wav.size < sr // 2:
        peak = float(np.max(np.abs(wav))) or 1.0
        return (wav / peak * 0.89).astype(np.float32)
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(wav.astype(np.float64))
    if not np.isfinite(loudness):
        return wav
    out = pyln.normalize.loudness(wav.astype(np.float64), loudness, target_lufs).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.89:
        out = out / peak * 0.89
    return out


def normalize_output(wav: np.ndarray, target_lufs: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Bring a rendered sentence to a common loudness so voices match in level.

    Clips shorter than pyloudnorm's 400 ms gating block get an RMS-based estimate instead,
    and gain is capped at +18 dB so a near-silent clip isn't blown up into noise.
    """
    if not target_lufs or wav.size == 0:
        return wav
    w = wav.astype(np.float64)
    loudness = None
    if wav.size >= int(sr * 0.5):
        import pyloudnorm as pyln
        loudness = pyln.Meter(sr).integrated_loudness(w)
    if loudness is None or not np.isfinite(loudness):
        rms = float(np.sqrt(np.mean(w ** 2)))
        if rms < 1e-5:
            return wav
        loudness = 20 * np.log10(rms) - 0.691
    gain_db = float(np.clip(target_lufs - loudness, -30.0, 18.0))
    out = w * (10 ** (gain_db / 20))
    peak = float(np.max(np.abs(out)))
    if peak > 0.89:
        out *= 0.89 / peak
    return out.astype(np.float32)


def duration(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    return float(wav.size) / sr


def concat(parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if p is not None and p.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32)


def fade_edges(wav: np.ndarray, ms: int = 8, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = min(int(sr * ms / 1000), wav.size // 2)
    if n <= 0:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out
