"""Tests for the safetensors-first loading and its fallback (synthetic weights, no network).

``safetensors_loading`` and the conversion script are loaded by file path so the tests
do not need gradio / tts_webui (importing the extension package pulls them in).
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sl = _load("kokoro_safetensors_loading", ROOT / "tts_webui_extension/kokoro/safetensors_loading.py")
convert = _load("kokoro_convert_script", ROOT / "scripts/convert_to_safetensors.py")


def make_nested():
    g = torch.Generator().manual_seed(0)
    return {
        # module. prefix like the real checkpoint
        "bert": {
            "module.embeddings.weight": torch.randn(3, 4, generator=g),
            "module.encoder.bias": torch.randn(4, generator=g),
        },
        "decoder": {
            "module.decode.0.conv1.weight_g": torch.randn(2, 1, 1, generator=g),
            "module.zero_dim": torch.tensor(-0.0),
            "module.ints": torch.arange(5),
            "module.nan": torch.tensor([float("nan"), 1.0]),
        },
        # no prefix
        "text_encoder": {"embedding.weight": torch.randn(2, 2, generator=g)},
    }


@pytest.fixture
def converted(tmp_path):
    nested = make_nested()
    flat, layout = convert.flatten(nested)
    path = tmp_path / "kokoro-v1_0.safetensors"
    import json

    save_file(flat, str(path), metadata={"format": "pt", convert.LAYOUT_METADATA_KEY: json.dumps(layout)})
    return nested, path, layout


def test_roundtrip_is_bit_identical_and_keeps_layout(converted):
    nested, path, layout = converted
    rebuilt = sl.read_nested_state_dicts(str(path))
    assert list(rebuilt) == list(nested)
    for module, state in nested.items():
        assert list(rebuilt[module]) == list(state)  # same key order, "module." kept
        for key, tensor in state.items():
            convert.assert_identical(tensor, rebuilt[module][key], f"{module}.{key}")
    assert layout["modules"]["bert"]["module_prefix"] == "module."
    assert layout["modules"]["text_encoder"]["module_prefix"] == ""


def test_unknown_layout_version_is_rejected(tmp_path):
    save_file({"a.x": torch.zeros(1)}, str(tmp_path / "m.safetensors"), metadata={sl.LAYOUT_METADATA_KEY: '{"version": 99, "modules": {}}'})
    with pytest.raises(ValueError):
        sl.read_nested_state_dicts(str(tmp_path / "m.safetensors"))


def install_fake_kokoro(monkeypatch):
    """A minimal stand-in for ``kokoro`` that records how weights were loaded."""
    record = types.SimpleNamespace(loaded=None, torch_load_calls=[], original_ctor=[])
    real_torch = torch

    class FakeTorch:
        def __getattr__(self, name):
            return getattr(real_torch, name)

        def load(self, f, *a, **k):
            record.torch_load_calls.append(f)
            return {"bert": {"module.w": real_torch.zeros(1)}}

    class KModel:
        def __init__(self, repo_id=None, config=None, model=None):
            record.original_ctor.append((repo_id, config, model))
            if model is None:  # original behaviour: download .pth, torch.load it
                model = "original.pth"
            record.loaded = kokoro_model.torch.load(model, map_location="cpu", weights_only=True)

    kokoro_model = types.ModuleType("kokoro.model")
    kokoro_model.torch = FakeTorch()
    kokoro_model.KModel = KModel
    kokoro = types.ModuleType("kokoro")
    kokoro.KModel = KModel
    kokoro.model = kokoro_model
    monkeypatch.setitem(sys.modules, "kokoro", kokoro)
    monkeypatch.setitem(sys.modules, "kokoro.model", kokoro_model)
    record.module = kokoro_model
    return record


def test_prefers_safetensors(monkeypatch, converted, tmp_path):
    nested, path, _ = converted
    (tmp_path / "config.json").write_text("{}")
    files = {sl.MODEL_FILE: str(path), sl.CONFIG_FILE: str(tmp_path / "config.json")}
    monkeypatch.setattr(sl, "fetch", lambda filename, repo_id=None: files.get(filename))
    rec = install_fake_kokoro(monkeypatch)
    fake_torch = rec.module.torch

    sl.load_kmodel(sl.ORIGINAL_REPO)

    assert rec.original_ctor == [(sl.ORIGINAL_REPO, str(tmp_path / "config.json"), str(path))]
    assert rec.torch_load_calls == []  # no pickle load happened
    assert list(rec.loaded) == list(nested)  # KModel received the rebuilt nested dict
    assert rec.loaded["bert"]["module.embeddings.weight"].equal(nested["bert"]["module.embeddings.weight"])
    assert rec.module.torch is fake_torch  # kokoro.model is left as it was


@pytest.mark.parametrize("missing", [{sl.MODEL_FILE}, {sl.CONFIG_FILE}, {sl.MODEL_FILE, sl.CONFIG_FILE}])
def test_falls_back_when_repo_files_unavailable(monkeypatch, converted, tmp_path, missing):
    _, path, _ = converted
    (tmp_path / "config.json").write_text("{}")
    files = {sl.MODEL_FILE: str(path), sl.CONFIG_FILE: str(tmp_path / "config.json")}
    monkeypatch.setattr(sl, "fetch", lambda filename, repo_id=None: None if filename in missing else files[filename])
    rec = install_fake_kokoro(monkeypatch)

    sl.load_kmodel(sl.ORIGINAL_REPO)

    assert rec.original_ctor == [(sl.ORIGINAL_REPO, None, None)]  # plain KModel(repo_id=...)
    assert rec.torch_load_calls == ["original.pth"]


def test_falls_back_when_safetensors_file_is_broken(monkeypatch, tmp_path):
    bad = tmp_path / "kokoro-v1_0.safetensors"
    bad.write_bytes(b"not a safetensors file")
    (tmp_path / "config.json").write_text("{}")
    files = {sl.MODEL_FILE: str(bad), sl.CONFIG_FILE: str(tmp_path / "config.json")}
    monkeypatch.setattr(sl, "fetch", lambda filename, repo_id=None: files[filename])
    rec = install_fake_kokoro(monkeypatch)
    fake_torch = rec.module.torch

    sl.load_kmodel(sl.ORIGINAL_REPO)

    assert rec.original_ctor[-1] == (sl.ORIGINAL_REPO, None, None)
    assert rec.torch_load_calls == ["original.pth"]
    assert rec.module.torch is fake_torch


def test_other_repos_do_not_touch_the_safetensors_repo(monkeypatch):
    monkeypatch.setattr(sl, "fetch", lambda *a, **k: pytest.fail("must not fetch"))
    rec = install_fake_kokoro(monkeypatch)
    sl.load_kmodel("hexgrad/Kokoro-82M-v1.1-zh")
    assert rec.original_ctor == [("hexgrad/Kokoro-82M-v1.1-zh", None, None)]


def test_fetch_returns_none_instead_of_raising(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")

    def boom(**kwargs):
        raise hub.errors.OfflineModeIsEnabled("offline")

    monkeypatch.setattr(hub, "hf_hub_download", boom)
    assert sl.fetch("kokoro-v1_0.safetensors") is None


def test_fetch_uses_the_single_repo_constant(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    seen = {}
    monkeypatch.setattr(hub, "hf_hub_download", lambda **kw: seen.update(kw) or "/cached/file")
    assert sl.fetch("config.json") == "/cached/file"
    assert seen == {"repo_id": "rsxdalv/Kokoro-82M-safetensors", "filename": "config.json"}


class FakePipeline:
    def __init__(self):
        self.voices = {}


def test_prefetch_voices_prefers_safetensors_and_falls_back(monkeypatch, tmp_path):
    voice = torch.randn(510, 1, 256)
    save_file({"voice": voice}, str(tmp_path / "af_heart.safetensors"))
    monkeypatch.setattr(
        sl, "fetch", lambda filename, repo_id=None: str(tmp_path / "af_heart.safetensors") if filename == "voices/af_heart.safetensors" else None
    )
    pipe = FakePipeline()

    sl.prefetch_voices(pipe, "af_heart,af_missing,/some/local.pt")

    assert list(pipe.voices) == ["af_heart"]  # the others are left to KPipeline's own loading
    assert pipe.voices["af_heart"].equal(voice)


def test_prefetch_voices_does_not_overwrite_cached_voice(monkeypatch):
    monkeypatch.setattr(sl, "fetch", lambda *a, **k: pytest.fail("must not fetch"))
    pipe = FakePipeline()
    pipe.voices["af_heart"] = sentinel = torch.zeros(1)
    sl.prefetch_voices(pipe, "af_heart")
    assert pipe.voices["af_heart"] is sentinel
    sl.prefetch_voices(pipe, torch.zeros(1))  # tensors are accepted by load_voice, ignored here


def test_corrupt_voice_file_falls_back(monkeypatch, tmp_path):
    (tmp_path / "v.safetensors").write_bytes(b"junk")
    monkeypatch.setattr(sl, "fetch", lambda filename, repo_id=None: str(tmp_path / "v.safetensors"))
    pipe = FakePipeline()
    sl.prefetch_voices(pipe, "af_heart")
    assert pipe.voices == {}
