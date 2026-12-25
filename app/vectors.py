"""Speaker embedding (x-vector) math: blending, mutation and emotion arithmetic.

Qwen3-TTS speaker embeddings are raw ECAPA-TDNN outputs and are not unit-normalized,
so every operation here treats direction and magnitude separately: directions are
interpolated on the hypersphere, magnitudes are interpolated linearly.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


def _as_vec(x) -> np.ndarray:
    v = np.asarray(x, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(v)):
        raise ValueError("embedding contains non-finite values")
    return v


def split(x) -> tuple[np.ndarray, float]:
    v = _as_vec(x)
    n = float(np.linalg.norm(v))
    if n < EPS:
        raise ValueError("embedding has zero norm")
    return v / n, n


def slerp(a, b, t: float) -> np.ndarray:
    """Spherical interpolation of direction, linear interpolation of norm. t=0 -> a, t=1 -> b."""
    ua, na = split(a)
    ub, nb = split(b)
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    omega = np.arccos(dot)
    if omega < 1e-4:
        u = (1.0 - t) * ua + t * ub
    else:
        so = np.sin(omega)
        u = (np.sin((1.0 - t) * omega) / so) * ua + (np.sin(t * omega) / so) * ub
    u = u / max(np.linalg.norm(u), EPS)
    return (u * ((1.0 - t) * na + t * nb)).astype(np.float32)


def blend(vectors: list, weights: list[float]) -> np.ndarray:
    """Weighted blend of N embeddings.

    Two vectors use exact slerp. More than two use the normalized weighted mean of
    directions, which approximates the spherical (Karcher) mean well when the inputs
    are not wildly far apart, as is typical for same-model speaker embeddings.
    """
    if len(vectors) != len(weights) or not vectors:
        raise ValueError("vectors and weights must be non-empty and the same length")
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative and sum to more than zero")
    w = w / w.sum()
    if len(vectors) == 1:
        return _as_vec(vectors[0]).copy()
    if len(vectors) == 2:
        return slerp(vectors[0], vectors[1], float(w[1]))
    dirs, norms = zip(*(split(v) for v in vectors))
    u = np.sum([wi * d for wi, d in zip(w, dirs)], axis=0)
    un = np.linalg.norm(u)
    if un < EPS:
        raise ValueError("blend directions cancel out; adjust weights")
    n = float(np.dot(w, norms))
    return (u / un * n).astype(np.float32)


def perturb(x, strength: float, seed: int) -> np.ndarray:
    """Random mutation: rotate the direction by noise scaled to `strength` (0..1), keep the norm.

    strength is roughly the cosine distance moved: 0.05 is a subtle variant, 0.3 is a different person.
    """
    u, n = split(x)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(u.shape).astype(np.float32)
    noise -= np.dot(noise, u) * u
    noise /= max(np.linalg.norm(noise), EPS)
    angle = float(np.arccos(np.clip(1.0 - strength, -1.0, 1.0)))
    out = np.cos(angle) * u + np.sin(angle) * noise
    return (out / np.linalg.norm(out) * n).astype(np.float32)


def direction_shift(x, source, target, alpha: float) -> np.ndarray:
    """Analogy arithmetic: x + alpha * (target - source). 'Make X more like B, relative to A.'"""
    v = _as_vec(x)
    return (v + alpha * (_as_vec(target) - _as_vec(source))).astype(np.float32)


def apply_emotion(x, tau, alpha: float) -> np.ndarray:
    """Training-free centroid arithmetic: x_new = x_neutral + alpha * tau."""
    if alpha == 0 or tau is None:
        return _as_vec(x).copy()
    v = _as_vec(x)
    t = _as_vec(tau)
    if v.shape != t.shape:
        raise ValueError(f"emotion vector dim {t.shape[0]} does not match voice dim {v.shape[0]}")
    return (v + alpha * t).astype(np.float32)


def centroid_difference(per_speaker: dict[str, dict[str, list]], neutral: str = "neutral") -> dict[str, np.ndarray]:
    """Compute emotion vectors from {speaker: {emotion: [xvec, ...]}}.

    For each emotion e: tau_e = mean over speakers of (mean(x_{s,e}) - mean(x_{s,neutral})).
    Speakers missing either the emotion or neutral are skipped for that emotion.
    """
    emotions: set[str] = set()
    for emos in per_speaker.values():
        emotions.update(k for k in emos if k != neutral)
    out: dict[str, np.ndarray] = {}
    for e in sorted(emotions):
        diffs = []
        for emos in per_speaker.values():
            if e in emos and neutral in emos and emos[e] and emos[neutral]:
                me = np.mean([_as_vec(v) for v in emos[e]], axis=0)
                mn = np.mean([_as_vec(v) for v in emos[neutral]], axis=0)
                diffs.append(me - mn)
        if diffs:
            out[e] = np.mean(diffs, axis=0).astype(np.float32)
    return out


def cosine(a, b) -> float:
    ua, _ = split(a)
    ub, _ = split(b)
    return float(np.dot(ua, ub))
