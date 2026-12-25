"""End-to-end API smoke test against the CPU FakeEngine."""

import asyncio
import io
import os
import tempfile
import time

import numpy as np
import soundfile as sf

DATA = tempfile.mkdtemp(prefix="voxlab-test-")
os.environ["VOXLAB_DATA_DIR"] = DATA
os.environ["VOXLAB_FAKE_ENGINE"] = "1"
os.environ["VOXLAB_LLM_URL"] = "http://127.0.0.1:9"
os.environ["VOXLAB_WYOMING_PORT"] = "10299"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, studio  # noqa: E402


def tone_wav(freq=220.0, seconds=6.0):
    t = np.arange(int(24000 * seconds)) / 24000
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), 24000, format="WAV")
    return buf.getvalue()


def make_voice(c, name, freq):
    clip = c.post("/api/clips", files={"file": ("a.wav", tone_wav(freq), "audio/wav")},
                  data={"cleanup": "true", "transcribe": "false", "transcript": "this is a test"}).json()
    assert clip["text"] == "this is a test", clip
    r = c.post("/api/voices/from_clip", json={"clip_id": clip["id"], "name": name})
    assert r.status_code == 200, r.text
    return r.json()


def wait_job(c, job_id):
    for _ in range(400):
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job timed out")


def test_full_flow():
    with TestClient(app) as c:
        a = make_voice(c, "Alice", 200)
        b = make_voice(c, "Bob", 330)
        assert a["has_ref_code"] and a["xvec_dim"] == 2048
        assert c.post("/api/voices/from_clip", json={"clip_id": "0" * 16, "name": "x"}).status_code == 404

        cands = c.post("/api/design", json={"description": "gravelly old pirate", "count": 2}).json()
        assert len(cands) == 2 and c.get(f"/api/clips/{cands[0]['id']}.wav").status_code == 200
        pirate = c.post("/api/voices/from_clip", json={"clip_id": cands[0]["id"], "name": "Pirate",
                                                      "kind": "design",
                                                      "description": "gravelly old pirate"}).json()
        assert pirate["kind"] == "design"

        bl = c.post("/api/blend/preview", json={"parents": [{"voice": "Alice", "weight": 1},
                                                            {"voice": "Bob", "weight": 1}],
                                                "text": "blend test"}).json()
        blended = c.post("/api/voices/from_render", json={"render_id": bl["id"], "name": "Alob"}).json()
        assert blended["lineage"]["op"] == "blend"

        muts = c.post("/api/mutate/preview", json={"voice": "Alice", "op": "perturb",
                                                   "params": {"strength": 0.1, "count": 2},
                                                   "text": "mutant"}).json()
        assert len(muts) == 2 and 0.85 < muts[0]["similarity"] < 0.95
        d = c.post("/api/mutate/preview", json={"voice": "Alice", "op": "direction",
                                                "params": {"source": "Alice", "target": "Bob", "alpha": 0.5},
                                                "text": "x"})
        assert d.status_code == 200, d.text

        job = c.post("/api/emotion_sets/customvoice", json={"name": "cv", "speakers": ["ryan", "serena"],
                                                            "emotions": ["angry", "happy"],
                                                            "sentences": ["one", "two"]}).json()
        done = wait_job(c, job["id"])
        assert done["status"] == "done", done
        assert set(done["result"]["emotions"]) == {"angry", "happy"}
        assert done["progress"] == 2 * 3 * 2

        eb = c.post("/api/mutate/preview", json={"voice": "Alice", "op": "emotion_bake",
                                                 "params": {"emotion": "angry", "alpha": 1.0},
                                                 "text": "grr"})
        assert eb.status_code == 200, eb.text

        r = c.post("/api/render", json={"text": "Hello. [angry:2] Get out! [pause:200] [whisper] psst",
                                        "voice": "Alice"}).json()
        srcs = [(p["resolved_emotion"], p["emotion_source"]) for p in r["plan"]]
        assert srcs[0] == (None, "neutral")
        assert srcs[1] == ("angry", "vector")
        assert r["plan"][1]["alpha"] == 2.0
        assert srcs[2][1] == "pause"
        assert srcs[3] == (None, "neutral") and r["warnings"]
        assert c.get(f"/api/renders/{r['render']['id']}.wav").status_code == 200

        emo = c.post(f"/api/voices/{a['id']}/emotions/sad/from_render",
                     json={"render_id": r["render"]["id"]}).json()
        assert "sad" in emo["emotion_clips"]
        r2 = c.post("/api/plan", json={"text": "[sad] oh no", "voice": "Alice"}).json()
        assert r2["plan"][0]["emotion_source"] == "clip"
        bank = c.post("/api/emotion_sets/bank", json={"name": "mine"}).json()
        assert bank["emotions"] == ["sad"]

        cast = c.put("/api/casts", json={"name": "Story", "default_voice": "Alice", "narrator_voice": "Pirate",
                                         "characters": {"Bob": "Bob"}, "llm_tagging": True}).json()
        assert cast["name"] == "Story"
        p = c.post("/api/plan", json={"text": '*He leans in.* "Hey."\nBob: "Yo."', "voice": "Story"}).json()
        who = [(x["kind"], x["voice_id"]) for x in p["plan"]]
        assert who[0] == ("narration", pirate["id"])
        assert who[1] == ("dialogue", a["id"])
        assert who[2] == ("dialogue", b["id"])
        assert p["llm"]["used"] is False

        for fmt in ("wav", "mp3", "flac", "pcm"):
            sp = c.post("/v1/audio/speech", json={"input": "Hi there.", "voice": "Alice", "response_format": fmt})
            assert sp.status_code == 200 and len(sp.content) > 1000, (fmt, sp.text[:200])
        st = c.post("/v1/audio/speech", json={"input": "One. Two.", "voice": "Story", "response_format": "wav",
                                              "stream": True, "model": "voxlab-rp"})
        assert st.content[:4] == b"RIFF"
        assert "Story" in [v["id"] for v in c.get("/v1/audio/voices").json()["voices"]]

        ex = c.get(f"/api/voices/{a['id']}/export")
        imp = c.post("/api/voices/import", files={"file": ("a.zip", ex.content, "application/zip")}).json()
        assert imp["name"] == "Alice (2)" and "sad" in imp["emotion_clips"]

        baked = c.post(f"/api/voices/{blended['id']}/bake", json={"text": "baked line"}).json()
        assert baked["ref_text"] == "baked line"

        c.put("/api/pronunciation", json=[{"match": "HA", "replace": "Home Assistant", "case_sensitive": True}])
        p = c.post("/api/plan", json={"text": "Ask HA.", "voice": "Alice"}).json()
        assert p["plan"][0]["text"] == "Ask Home Assistant."

        cfg = c.get("/api/settings").json()
        assert "llm.url" in cfg["locked"] and cfg["values"]["asr.url"] == ""
        assert c.put("/api/settings", json={"llm.url": "http://1.2.3.4:8080"}).status_code == 400
        assert c.put("/api/settings", json={"asr.url": "192.168.1.5:10300"}).status_code == 400
        upd = c.put("/api/settings", json={"asr.url": "tcp://127.0.0.1:9/", "llm.model": "qwen3-4b-q8",
                                           "wyoming.llm_tagging": "true"}).json()
        assert upd["values"]["asr.url"] == "tcp://127.0.0.1:9" and upd["values"]["wyoming.llm_tagging"] is True
        assert studio.asr.s.protocol == "wyoming" and studio.tagger.s.model == "qwen3-4b-q8"
        assert "qwen3-4b-q8" in open(os.path.join(DATA, "config.yaml")).read()

        q1 = c.post("/api/render", json={"text": "Cache me. Twice over.", "voice": "Alice", "seed": 5}).json()
        q2 = c.post("/api/render", json={"text": "Cache me. Twice over.", "voice": "Alice", "seed": 5}).json()
        assert q1["quality"]["cached"] == 0 and q2["quality"]["cached"] == q2["quality"]["sentences"] >= 1
        assert q2["quality"]["similarity"] == q1["quality"]["similarity"] is not None
        q3 = c.post("/api/render", json={"text": "Cache me. Twice over.", "voice": "Alice", "seed": 5,
                                         "use_cache": False, "takes": 3}).json()
        assert q3["quality"]["cached"] == 0 and q3["sentences"][0]["takes"] == 3
        assert c.get("/api/cache").json()["entries"] >= 1
        chk = c.post(f"/api/voices/{a['id']}/check", json={}).json()
        assert chk["quality"]["similarity"] is not None

        cal = c.post(f"/api/voices/{a['id']}/calibrate", json={"emotions": ["angry", "happy"],
                                                               "alphas": [1, 2]}).json()
        cal = wait_job(c, cal["id"])
        assert cal["status"] == "done", cal
        assert cal["progress"] == 5 and len(cal["result"]["cells"]["angry"]) == 2
        picked = c.post(f"/api/voices/{a['id']}/calibration", json={"emotion": "angry", "alpha": 3.0}).json()
        assert picked["settings"]["emotion_scale"]["angry"] == 2.0
        pl = c.post("/api/plan", json={"text": "[angry] grr", "voice": "Alice"}).json()
        assert pl["plan"][0]["alpha"] == 3.0
        cleared = c.post(f"/api/voices/{a['id']}/calibration", json={"emotion": "angry"}).json()
        assert "angry" not in cleared["settings"]["emotion_scale"]

        bk = c.get("/api/backup")
        assert bk.status_code == 200 and bk.headers["content-type"] == "application/zip"
        from app.library import Library
        fresh = Library(tempfile.mkdtemp(prefix="voxlab-restore-"))
        rep = fresh.restore_zip(bk.content)
        assert rep["voices"] == len(c.get("/api/voices").json()) and rep["emotion_sets"] == 2 and rep["casts"] == 1
        again = fresh.restore_zip(bk.content)
        assert again["voices"] == 0 and again["voices_skipped"] == rep["voices"]
        r = c.post("/api/restore", files={"file": ("b.zip", bk.content, "application/zip")}).json()
        assert r["voices_skipped"] == rep["voices"]
        assert c.post("/api/restore", files={"file": ("a.zip", ex.content, "application/zip")}).status_code == 400

        ms = c.get("/api/models").json()
        assert set(ms["models"]) == {"base", "customvoice", "voicedesign"} and ms["models"]["base"]["managed"]
        assert c.delete("/api/cache").json()["cleared"] >= 1

        s = c.get("/api/status").json()
        assert s["engine"]["engine"] == "FakeEngine" and s["llm"]["ok"] is False

        asyncio.run(_wyoming_roundtrip())


async def _wyoming_roundtrip():
    from wyoming.audio import AudioChunk, AudioStop
    from wyoming.client import AsyncTcpClient
    from wyoming.info import Describe, Info
    from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeStopped, SynthesizeVoice

    from app.wyoming_server import VoxlabHandler
    from wyoming.server import AsyncServer
    from functools import partial
    server = AsyncServer.from_uri("tcp://127.0.0.1:10298")
    task = asyncio.create_task(server.run(partial(VoxlabHandler.build(studio))))
    await asyncio.sleep(0.3)
    try:
        async with AsyncTcpClient("127.0.0.1", 10298) as c:
            await c.write_event(Describe().event())
            ev = await c.read_event()
            info = Info.from_event(ev)
            names = [v.name for v in info.tts[0].voices]
            assert "Alice" in names and "Story" in names

            await c.write_event(SynthesizeStart(voice=SynthesizeVoice(name="Alice")).event())
            await c.write_event(SynthesizeChunk(text="This is the first sentence. And ").event())
            await c.write_event(SynthesizeChunk(text="here is a second one.").event())
            await c.write_event(Synthesize(text="ignored", voice=SynthesizeVoice(name="Alice")).event())
            await c.write_event(SynthesizeStop().event())
            stops, samples = 0, 0
            while True:
                ev = await asyncio.wait_for(c.read_event(), 10)
                if AudioChunk.is_type(ev.type):
                    samples += len(AudioChunk.from_event(ev).audio) // 2
                elif AudioStop.is_type(ev.type):
                    stops += 1
                elif SynthesizeStopped.is_type(ev.type):
                    break
            assert stops == 2 and samples > 24000
    finally:
        task.cancel()
