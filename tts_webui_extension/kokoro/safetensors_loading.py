"""Prefer safetensors weights for Kokoro, fall back to the upstream pickle files.

The upstream ``hexgrad/Kokoro-82M`` repo only ships ``kokoro-v1_0.pth`` (a pickled
dict with one state dict per module) and ``voices/*.pt`` (pickled tensors). The
``kokoro`` package loads them with ``torch.load``. ``scripts/convert_to_safetensors.py``
converts them losslessly into :data:`SAFETENSORS_REPO`; this module loads that layout
and rebuilds exactly the state dicts the package expects, so everything else in
``kokoro`` (including its handling of the ``module.`` key prefix) behaves unchanged.

Layout of the safetensors repo (see the script for the writer):

* ``kokoro-v1_0.safetensors``: every tensor under the key ``<module>.<original key>``
  (e.g. ``bert.module.embeddings.word_embeddings.weight``). Module names never
  contain a dot, so the first dot separates module from key. Keys are stored
  verbatim, ``module.`` prefixes included.
* ``voices/<name>.safetensors``: one tensor under the key ``voice``.
* ``config.json``: copy of the upstream config.

Anything that goes wrong (repo missing, offline without a cache, ``safetensors`` not
installed, unexpected file contents) falls back to the original loading path.
This module deliberately imports only lazily, so importing it is cheap.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    import torch
    from kokoro import KModel

logger = logging.getLogger(__name__)

# The single place that names the converted repo.
SAFETENSORS_REPO = "rsxdalv/Kokoro-82M-safetensors"
# The only upstream repo the safetensors repo is a conversion of.
ORIGINAL_REPO = "hexgrad/Kokoro-82M"
MODEL_FILE = "kokoro-v1_0.safetensors"
CONFIG_FILE = "config.json"
LAYOUT_METADATA_KEY = "kokoro_layout"
VOICE_TENSOR_KEY = "voice"


def voice_file(voice: str) -> str:
    return f"voices/{voice}.safetensors"


def fetch(filename: str, repo_id: Optional[str] = None) -> Optional[str]:
    """Local path of ``filename`` from the safetensors repo, or None if unavailable.

    Uses the regular Hugging Face cache, so a previously downloaded file keeps
    working offline (``HF_HUB_OFFLINE=1`` or no network).
    """
    from huggingface_hub import hf_hub_download

    repo_id = repo_id or SAFETENSORS_REPO
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception as e:  # missing repo/file, offline, network, auth, ...
        logger.info(
            "safetensors file %s/%s unavailable (%s: %s), using the original weights",
            repo_id,
            filename,
            type(e).__name__,
            e,
        )
        return None


def read_nested_state_dicts(path: str) -> Dict[str, Dict[str, "torch.Tensor"]]:
    """Rebuild ``{module: {key: tensor}}`` from a converted checkpoint, losslessly.

    The result is identical (keys, order, dtypes, values) to the dict that
    ``torch.load`` returns for the original ``.pth``.
    """
    from safetensors import safe_open

    nested: Dict[str, Dict[str, "torch.Tensor"]] = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        layout = json.loads(meta[LAYOUT_METADATA_KEY])
        if layout.get("version") != 1:
            raise ValueError(f"unsupported Kokoro layout version: {layout.get('version')}")
        modules = layout["modules"]
        for module, info in modules.items():
            nested[module] = {key: f.get_tensor(f"{module}.{key}") for key in info["keys"]}
        n_expected = sum(len(info["keys"]) for info in modules.values())
        if n_expected != len(list(f.keys())):
            raise ValueError("safetensors file does not match its recorded layout")
    return nested


_load_lock = threading.Lock()


class _TorchWithSafetensors:
    """Stand-in for the ``torch`` name inside ``kokoro.model`` only.

    ``KModel.__init__`` hands its ``model`` argument to ``torch.load``. For a
    ``.safetensors`` path we answer with the rebuilt nested state dicts; every other
    attribute and call goes to the real torch. Only the module-level name in
    ``kokoro.model`` is rebound, never ``torch.load`` itself.
    """

    def __init__(self, real_torch):
        self._real = real_torch

    def __getattr__(self, name):
        return getattr(self._real, name)

    def load(self, f, *args, **kwargs):
        if isinstance(f, str) and f.endswith(".safetensors"):
            return read_nested_state_dicts(f)
        return self._real.load(f, *args, **kwargs)


def _build_from_safetensors(repo_id: str, config_path: str, model_path: str) -> "KModel":
    import kokoro.model as kokoro_model

    with _load_lock:
        original = kokoro_model.torch
        kokoro_model.torch = _TorchWithSafetensors(original)
        try:
            return kokoro_model.KModel(repo_id=repo_id, config=config_path, model=model_path)
        finally:
            kokoro_model.torch = original


def load_kmodel(repo_id: str = ORIGINAL_REPO) -> "KModel":
    """``KModel(repo_id=repo_id)`` that prefers the safetensors weights.

    Only :data:`ORIGINAL_REPO` has a converted counterpart; any other repo (and any
    failure to get or read the converted files) uses the unmodified original path.
    """
    from kokoro import KModel

    if repo_id == ORIGINAL_REPO:
        model_path = fetch(MODEL_FILE)
        config_path = fetch(CONFIG_FILE) if model_path else None
        if model_path and config_path:
            try:
                return _build_from_safetensors(repo_id, config_path, model_path)
            except Exception as e:
                logger.warning(
                    "Could not load Kokoro from safetensors (%s: %s), using the original weights",
                    type(e).__name__,
                    e,
                )
    return KModel(repo_id=repo_id)


def prefetch_voices(pipeline, voice: str, delimiter: str = ",") -> None:
    """Put safetensors voices into ``pipeline.voices`` so ``load_voice`` finds them.

    ``KPipeline.load_single_voice`` returns ``self.voices[name]`` before it downloads
    anything, so a hit here skips the ``torch.load`` of ``voices/<name>.pt``. A miss
    simply leaves the original loading in charge.
    """
    if not isinstance(voice, str):
        return
    for name in voice.split(delimiter):
        if not name or name in pipeline.voices or name.endswith(".pt"):
            continue
        path = fetch(voice_file(name))
        if not path:
            continue
        try:
            from safetensors.torch import load_file

            pipeline.voices[name] = load_file(path)[VOICE_TENSOR_KEY]
        except Exception as e:
            logger.warning(
                "Could not read voice %s from safetensors (%s: %s), using the original file",
                name,
                type(e).__name__,
                e,
            )
