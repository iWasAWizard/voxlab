import numpy as np
import pytest

from app import vectors
from app.text import (SentenceBuffer, SplitOptions, apply_pronunciation, new_state, parse,
                      split_sentences)

EMOS = {"angry", "happy", "sad", "whisper", "neutral"}
ALIASES = {"furious": ("angry", 2.2)}


def rand(seed, n=2048, scale=3.0):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32) * scale


def test_slerp_endpoints_and_norm():
    a, b = rand(1), rand(2, scale=5.0)
    assert np.allclose(vectors.slerp(a, b, 0.0), a, atol=1e-4)
    assert np.allclose(vectors.slerp(a, b, 1.0), b, atol=1e-4)
    mid = vectors.slerp(a, b, 0.5)
    assert np.isclose(np.linalg.norm(mid), (np.linalg.norm(a) + np.linalg.norm(b)) / 2, rtol=1e-4)
    assert vectors.cosine(mid, a) > vectors.cosine(b, a)


def test_blend_two_matches_slerp_and_three_way():
    a, b, c = rand(1), rand(2), rand(3)
    assert np.allclose(vectors.blend([a, b], [1, 3]), vectors.slerp(a, b, 0.75), atol=1e-5)
    m = vectors.blend([a, b, c], [1, 1, 1])
    for v in (a, b, c):
        assert vectors.cosine(m, v) > 0.4
    with pytest.raises(ValueError):
        vectors.blend([a, b], [0, 0])


def test_perturb_keeps_norm_and_tracks_strength():
    a = rand(4)
    subtle = vectors.perturb(a, 0.05, seed=1)
    big = vectors.perturb(a, 0.3, seed=1)
    assert np.isclose(np.linalg.norm(subtle), np.linalg.norm(a), rtol=1e-4)
    assert np.isclose(vectors.cosine(a, subtle), 0.95, atol=1e-3)
    assert np.isclose(vectors.cosine(a, big), 0.70, atol=1e-3)
    assert np.allclose(vectors.perturb(a, 0.1, 7), vectors.perturb(a, 0.1, 7))


def test_centroid_difference_recovers_offset():
    tau = rand(9, scale=0.5)
    per = {}
    for s in range(4):
        base = rand(100 + s)
        per[f"s{s}"] = {
            "neutral": [base + rand(200 + s * 10 + i, scale=0.05) for i in range(5)],
            "angry": [base + tau + rand(300 + s * 10 + i, scale=0.05) for i in range(5)],
        }
    out = vectors.centroid_difference(per)
    assert set(out) == {"angry"}
    assert vectors.cosine(out["angry"], tau) > 0.99
    applied = vectors.apply_emotion(rand(5), out["angry"], 1.5)
    assert applied.shape == (2048,)


def test_apply_emotion_dim_mismatch():
    with pytest.raises(ValueError):
        vectors.apply_emotion(rand(1, 2048), rand(2, 1024), 1.0)


def test_pronunciation_word_boundaries():
    rules = [{"match": "HAOS", "replace": "Home Assistant O S", "case_sensitive": True},
             {"match": "gif", "replace": "jif"}]
    assert apply_pronunciation("Update HAOS now", rules) == "Update Home Assistant O S now"
    assert apply_pronunciation("A GIF, a gift", rules) == "A jif, a gift"


def test_tags_and_state():
    segs = parse("Hi there. [angry:2] Get out! [pause:300] [neutral] Okay. [OOC: ignore] bye",
                 known_emotions=EMOS, aliases=ALIASES)
    kinds = [(s.kind, s.text, s.emotion, s.intensity) for s in segs]
    assert kinds[0] == ("plain", "Hi there.", None, None)
    assert kinds[1] == ("plain", "Get out!", "angry", 2.0)
    assert segs[2].kind == "pause" and segs[2].pause_ms == 300
    assert kinds[3][1] == "Okay. bye" and kinds[3][2] is None
    furious = parse("[furious] No.", known_emotions=EMOS, aliases=ALIASES)[0]
    assert (furious.emotion, furious.intensity) == ("angry", 2.2)


def test_roleplay_quotes_asterisks_and_speakers():
    text = '*She slams the door.* "You did WHAT?" she hissed. "Unbelievable."'
    segs = parse(text, known_emotions=EMOS, aliases=ALIASES, opts=SplitOptions(roleplay=True))
    assert [(s.kind, s.text) for s in segs] == [
        ("narration", "She slams the door."),
        ("dialogue", "You did WHAT?"),
        ("narration", "she hissed."),
        ("dialogue", "Unbelievable."),
    ]
    multi = parse("Lilly: I told you so.\nBob: Fine, whatever.",
                  known_emotions=EMOS, aliases=ALIASES,
                  opts=SplitOptions(roleplay=True, known_characters=["lilly", "bob"]))
    assert [(s.speaker, s.kind) for s in multi] == [("Lilly", "dialogue"), ("Bob", "dialogue")]
    plain = parse("No quotes here at all.", known_emotions=EMOS, aliases=ALIASES,
                  opts=SplitOptions(roleplay=True))
    assert plain[0].kind == "dialogue"


def test_quote_with_tag_inside():
    segs = parse('"I [angry] hate this."', known_emotions=EMOS, aliases=ALIASES,
                 opts=SplitOptions(roleplay=True))
    assert [(s.kind, s.text, s.emotion) for s in segs] == [("dialogue", "I", None), ("dialogue", "hate this.", "angry")]


def test_sentence_split_and_pack():
    s = split_sentences("Hi. Yes. " + "word " * 80 + "end.", 120)
    assert all(len(p) <= 121 for p in s)
    assert s[0] == "Hi. Yes."


def test_sentence_buffer_streaming_with_state():
    buf = SentenceBuffer(min_chars=10)
    got = buf.feed("Hello there, [ang")
    assert got == []
    got += buf.feed("ry] this is great. And more")
    assert got == ["Hello there, [angry] this is great."]
    assert buf.flush() == "And more"
    state = new_state()
    parse(got[0], known_emotions=EMOS, aliases=ALIASES, state=state)
    carried = parse("And more", known_emotions=EMOS, aliases=ALIASES, state=state)
    assert carried[0].emotion == "angry"


def test_tagger_applies_labels(monkeypatch):
    import asyncio
    import httpx
    from app.config import LLMSettings
    from app.services import Tagger
    from app.text import Segment

    sent = {}

    class FakeResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "<think></think>{\"labels\": ["
                                             "{\"i\": 0, \"emotion\": \"angry\", \"intensity\": 9, \"speaker\": \"Lilly\"},"
                                             "{\"i\": 1, \"emotion\": \"happy\", \"intensity\": 1.2, \"speaker\": \"unknown\"}]}"}}]}

    async def fake_post(self, url, json=None, headers=None):
        sent["body"] = json
        return FakeResp()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    segs = [Segment("You did what?", kind="dialogue"),
            Segment("I said hi.", kind="dialogue", emotion="sad", explicit_emotion=True)]
    out, info = asyncio.run(Tagger(LLMSettings(url="http://x:1")).label(segs, ["angry", "happy", "sad"], ["Lilly"]))
    assert info["used"] and out[0].emotion == "angry" and out[0].intensity == 3.0 and out[0].speaker == "Lilly"
    assert out[1].emotion == "sad"
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["body"]["response_format"]["type"] == "json_schema"
