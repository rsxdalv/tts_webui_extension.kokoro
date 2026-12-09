#!/usr/bin/env python
"""Convert a Kokoro repo (pickled .pth/.pt) to safetensors, verify, optionally upload.

    python scripts/convert_to_safetensors.py hexgrad/Kokoro-82M --out kokoro-safetensors
    HF_TOKEN=... python scripts/convert_to_safetensors.py hexgrad/Kokoro-82M \\
        --out kokoro-safetensors --upload rsxdalv/Kokoro-82M-safetensors

``source`` is a Hugging Face repo id or a local directory with the same layout
(``config.json``, ``kokoro-*.pth``, ``voices/*.pt``).

Output directory:

    kokoro-v1_0.safetensors   all module state dicts, keys "<module>.<original key>"
    voices/<name>.safetensors one tensor, key "voice" (one file per voice so a
                              loader fetches only the voice it needs)
    config.json               copied unchanged
    README.md, LICENSE        model card (states the files are modified) and Apache-2.0 text
    ORIGINAL_README.md        the original model card, unchanged

Modules in the original checkpoint are stored with their original keys *verbatim*,
including any ``module.`` (DataParallel) prefix; nothing is stripped or renamed, so
the original nested dict is rebuilt exactly and the ``kokoro`` package keeps doing
its own prefix handling. The layout (module -> ordered key list, whether keys carry
``module.``) is recorded as JSON in the safetensors metadata under ``kokoro_layout``.

Every tensor is re-read from the written files and compared bit for bit
(dtype, shape, raw bytes) with the original before anything is uploaded.
The upload is only done with --upload; the token is read from the HF_TOKEN
environment variable and is never printed or stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

LAYOUT_VERSION = 1
LAYOUT_METADATA_KEY = "kokoro_layout"
VOICE_TENSOR_KEY = "voice"
SEPARATOR = "."  # module names never contain it, so the first one splits module/key

README_TEMPLATE = """\
---
license: apache-2.0
base_model: {source}
pipeline_tag: text-to-speech
tags:
  - text-to-speech
  - kokoro
  - safetensors
---

# {name}

**This is a modified redistribution of [{source}](https://huggingface.co/{source}), the
Kokoro-82M text-to-speech model by [hexgrad](https://huggingface.co/hexgrad).** All credit for
the model, the voices and their training belongs to the original author. The original model
card and its notices are kept unchanged in [ORIGINAL_README.md](ORIGINAL_README.md).

Licence: [Apache License 2.0](LICENSE), the same as the original.

## What was modified

Only the file format changed. The weights were **not retrained, fine-tuned, quantised or
otherwise altered**: every tensor was read from the original files and written to safetensors,
then re-read and compared with the original byte for byte (dtype, shape and raw data) at
conversion time.

* The original `{pth_files}` is a Python pickle holding one state dict per module (`bert`,
  `bert_encoder`, `predictor`, `text_encoder`, `decoder`). Those module dicts were flattened
  into a single safetensors file, each key prefixed with its module name.
* Each original `voices/<name>.pt` (a pickled tensor) became `voices/<name>.safetensors`.
* `config.json` is an unchanged copy.
* `ORIGINAL_README.md` is the original model card, unchanged.
* `README.md` (this file) and `LICENSE` were added.

Why: pickle files can execute code when loaded; safetensors files cannot, and can be read lazily.

## Files and layout

| file | content |
| --- | --- |
| `{model_files}` | all module state dicts of `{pth_files}`; key = `<module>.<original key>` |
| `voices/<name>.safetensors` | the matching original `voices/<name>.pt`; a single tensor under the key `voice` |
| `config.json` | the original config |

Keys are stored **verbatim**, including the `module.` prefix (from `DataParallel`) that the
original checkpoint carries, e.g. `bert.module.embeddings.word_embeddings.weight`. Module names
contain no dot, so the first dot separates module from key. The exact layout (module names,
ordered key lists, whether the keys carry `module.`) is stored as JSON in the safetensors
metadata under `kokoro_layout`, together with the source repo, file and SHA-256.

Rebuilding the original nested dict (the `kokoro` package then handles `module.` itself, as it
does for the original file):

```python
import json
from safetensors import safe_open

with safe_open("{first_model}", framework="pt") as f:
    layout = json.loads(f.metadata()["kokoro_layout"])
    state_dicts = {{
        module: {{key: f.get_tensor(f"{{module}}.{{key}}") for key in info["keys"]}}
        for module, info in layout["modules"].items()
    }}
# state_dicts == torch.load("{first_pth}", weights_only=True)
```

A voice: `safetensors.torch.load_file("voices/af_heart.safetensors")["voice"]`.

## Use

The [TTS WebUI Kokoro extension](https://github.com/rsxdalv/tts_webui_extension.kokoro) prefers
these files and falls back to the original ones. Conversion script:
`scripts/convert_to_safetensors.py` in that repository.

Original: https://huggingface.co/{source} (code: https://github.com/hexgrad/kokoro)
"""


# --------------------------------------------------------------------------- helpers


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_bytes(t):
    """Raw bytes of a tensor as a flat uint8 tensor (bit-exact comparison, NaN-safe)."""
    import torch

    return t.detach().contiguous().reshape(-1).view(torch.uint8) if t.numel() else torch.empty(0, dtype=torch.uint8)


def assert_identical(a, b, what: str) -> None:
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f"{what}: dtype/shape differ: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}")
    if not torch.equal(tensor_bytes(a), tensor_bytes(b)):
        raise AssertionError(f"{what}: values are not bit-identical")


def solid(t):
    """Contiguous, unshared copy (safetensors refuses views that share storage)."""
    return t.detach().cpu().contiguous().clone()


# --------------------------------------------------------------------------- source


def resolve_source(source: str, workdir: Path, revision: str | None) -> Path:
    if os.path.isdir(source):
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            source,
            revision=revision,
            local_dir=workdir,
            allow_patterns=["config.json", "README.md", "*.pth", "voices/*.pt"],
        )
    )


# --------------------------------------------------------------------------- model


def flatten(nested: dict) -> tuple[dict, dict]:
    """{module: {key: tensor}} -> ({"module.key": tensor}, layout)."""
    import torch

    flat, modules = {}, {}
    for module, state in nested.items():
        if SEPARATOR in module:
            raise ValueError(f"module name {module!r} contains {SEPARATOR!r}")
        if not isinstance(state, dict):
            raise TypeError(f"{module!r} is {type(state).__name__}, expected a state dict")
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{module}.{key} is {type(value).__name__}, expected a tensor")
            flat[f"{module}{SEPARATOR}{key}"] = solid(value)
        keys = list(state)
        modules[module] = {
            "keys": keys,
            # informational: the keys are stored verbatim either way
            "module_prefix": "module." if keys and all(k.startswith("module.") for k in keys) else "",
        }
    layout = {"version": LAYOUT_VERSION, "separator": SEPARATOR, "modules": modules}
    return flat, layout


def unflatten_reference(path: Path) -> dict:
    """Independent re-implementation of the loader, used to verify the written file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        layout = json.loads(f.metadata()[LAYOUT_METADATA_KEY])
        return {
            module: {key: f.get_tensor(f"{module}{layout['separator']}{key}") for key in info["keys"]}
            for module, info in layout["modules"].items()
        }


def convert_checkpoint(pth: Path, out: Path, source: str) -> Path:
    import torch
    from safetensors.torch import save_file

    nested = torch.load(pth, map_location="cpu", weights_only=True)
    flat, layout = flatten(nested)
    target = out / (pth.stem + ".safetensors")
    metadata = {
        "format": "pt",
        LAYOUT_METADATA_KEY: json.dumps(layout, separators=(",", ":")),
        "source_repo": source,
        "source_file": pth.name,
        "source_sha256": sha256(pth),
        "license": "apache-2.0",
    }
    save_file(flat, str(target), metadata=metadata)

    # verify: every tensor from the written file against the original, bit for bit
    rebuilt = unflatten_reference(target)
    if list(rebuilt) != list(nested):
        raise AssertionError(f"module order differs: {list(rebuilt)} vs {list(nested)}")
    n = 0
    for module, state in nested.items():
        if list(rebuilt[module]) != list(state):
            raise AssertionError(f"{module}: key set/order differs")
        for key, value in state.items():
            assert_identical(value, rebuilt[module][key], f"{pth.name}:{module}.{key}")
            n += 1
    print(f"{target.name}: {len(nested)} modules, {n} tensors, bit-identical ({target.stat().st_size / 1e6:.1f} MB)")
    return target


# --------------------------------------------------------------------------- voices


def convert_voices(voices_dir: Path, out: Path, source: str) -> int:
    import torch
    from safetensors.torch import load_file, save_file

    (out / "voices").mkdir(parents=True, exist_ok=True)
    count = 0
    for pt in sorted(voices_dir.glob("*.pt")):
        voice = torch.load(pt, map_location="cpu", weights_only=True)
        if not isinstance(voice, torch.Tensor):
            raise TypeError(f"{pt.name} is {type(voice).__name__}, expected a tensor")
        target = out / "voices" / (pt.stem + ".safetensors")
        save_file(
            {VOICE_TENSOR_KEY: solid(voice)},
            str(target),
            metadata={"format": "pt", "source_repo": source, "source_file": f"voices/{pt.name}", "source_sha256": sha256(pt)},
        )
        assert_identical(voice, load_file(str(target))[VOICE_TENSOR_KEY], f"voices/{pt.name}")
        count += 1
    print(f"voices: {count} files, all bit-identical")
    return count


# --------------------------------------------------------------------------- repo files


def write_repo_files(src: Path, out: Path, source: str, models: list[Path], target_repo: str | None) -> None:
    shutil.copyfile(src / "config.json", out / "config.json")
    if (src / "config.json").read_bytes() != (out / "config.json").read_bytes():
        raise AssertionError("config.json copy differs")
    # the original repo carries no LICENSE file, only the licence in its README metadata
    shutil.copyfile(Path(__file__).with_name("LICENSE-APACHE-2.0.txt"), out / "LICENSE")
    # keep the original author's model card (licence notice, data attributions, acknowledgements)
    if (src / "README.md").is_file():
        shutil.copyfile(src / "README.md", out / "ORIGINAL_README.md")
    name = target_repo.split("/")[-1] if target_repo else f"{source.split('/')[-1]}-safetensors"
    (out / "README.md").write_text(
        README_TEMPLATE.format(
            source=source,
            name=name,
            model_files="`, `".join(m.stem + ".safetensors" for m in models),
            pth_files="`, `".join(m.name for m in models),
            first_model=models[0].stem + ".safetensors",
            first_pth=models[0].name,
        ),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- upload


def upload(out: Path, repo_id: str) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("--upload needs a Hugging Face token with write access in the HF_TOKEN environment variable.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(out),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add safetensors conversion of the original weights",
    )
    print(f"uploaded to https://huggingface.co/{repo_id}")


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="source repo id (e.g. hexgrad/Kokoro-82M) or local directory")
    ap.add_argument("--out", default="kokoro-safetensors", help="output directory (default: %(default)s)")
    ap.add_argument("--revision", help="source repo revision (default: main)")
    ap.add_argument("--upload", metavar="HF_REPO_ID", help="after verification, upload the output to this repo (reads HF_TOKEN)")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = out.parent / f".{out.name}-source"  # snapshot of the original files, not uploaded
    src = resolve_source(args.source, cache, args.revision)

    models = sorted(src.glob("*.pth"))
    if not models:
        sys.exit(f"no *.pth checkpoint found in {src}")
    for pth in models:
        convert_checkpoint(pth, out, args.source)
    if (src / "voices").is_dir():
        convert_voices(src / "voices", out, args.source)
    write_repo_files(src, out, args.source, models, args.upload)
    print(f"done: {out}")

    if args.upload:
        upload(out, args.upload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
