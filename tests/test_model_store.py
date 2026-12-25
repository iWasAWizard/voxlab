import json
import types

import pytest

from app.config import Settings
from app.model_store import MARKER, ModelStore


@pytest.fixture
def fake_hub(monkeypatch):
    calls = {"downloads": [], "remote": "sha1", "offline": False}

    class Api:
        def model_info(self, repo, revision=None, token=None):
            if calls["offline"]:
                raise OSError("network down")
            return types.SimpleNamespace(sha=calls["remote"])

    def snapshot_download(repo_id, revision, local_dir, token=None, max_workers=8):
        calls["downloads"].append((repo_id, revision))
        from pathlib import Path
        d = Path(local_dir)
        (d / "speech_tokenizer").mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}")
        (d / "speech_tokenizer" / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"x" * 10)
        return local_dir

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return calls


def make(tmp_path, policy="update"):
    s = Settings()
    s.models.dir = str(tmp_path)
    s.models.download = policy
    return ModelStore(s)


def test_missing_then_current_then_outdated(tmp_path, fake_hub):
    st = make(tmp_path)
    assert st.states["base"].status == "missing"
    assert st.sync("base").status == "current"
    assert fake_hub["downloads"] == [("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "sha1")]
    marker = json.loads((tmp_path / "Qwen3-TTS-12Hz-1.7B-Base" / MARKER).read_text())
    assert marker["sha"] == "sha1"

    st2 = make(tmp_path)
    assert st2.sync("base").status == "current" and len(fake_hub["downloads"]) == 1

    fake_hub["remote"] = "sha2"
    assert st2.status()["models"]["base"]["local_sha"] == "sha1"
    assert st2.sync("base").status == "current" and fake_hub["downloads"][-1][1] == "sha2"
    assert st2.resolve("base").endswith("Qwen3-TTS-12Hz-1.7B-Base")


def test_offline_and_policies(tmp_path, fake_hub):
    st = make(tmp_path)
    st.sync("base")
    fake_hub["offline"] = True
    assert st.sync("base").status == "offline"
    assert st.sync("customvoice").status == "error"
    with pytest.raises(RuntimeError):
        st.resolve("customvoice")

    never = make(tmp_path, "never")
    assert never.sync("voicedesign").status == "missing"
    fake_hub["offline"] = False
    missing = make(tmp_path, "missing")
    fake_hub["remote"] = "sha9"
    assert missing.sync("base").status == "present" and len(fake_hub["downloads"]) == 1


def test_local_path_is_untouched(tmp_path, fake_hub):
    s = Settings()
    s.models.dir = str(tmp_path / "m")
    local = tmp_path / "mine"
    (local / "speech_tokenizer").mkdir(parents=True)
    (local / "config.json").write_text("{}")
    (local / "speech_tokenizer" / "config.json").write_text("{}")
    (local / "w.safetensors").write_bytes(b"1")
    s.models.paths.base = str(local)
    st = ModelStore(s)
    assert st.states["base"].managed is False and st.resolve("base") == str(local)
    assert fake_hub["downloads"] == []
