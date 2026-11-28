"""Kokoro on the tts-webui OpenAI-compatible API, served by this engine's own process.

tts-webui starts the engine with OPENAI_PROXY_HOST set to the API it should register
with. ``register()`` (called from ``extension__tts_generation_webui``) then starts a small
OpenAI-compatible server in this process through the harness of the OpenAI TTS API
extension and registers the model ``kokoro`` with that API, which forwards the requests
here. Without OPENAI_PROXY_HOST nothing happens: when Kokoro runs inside the Gradio host,
the OpenAI TTS API extension already has an in-process adapter for it.
"""

import os

MODEL = "kokoro"
_REPO_ID = "hexgrad/Kokoro-82M"


def _tts_fn(model: str, text: str, voice, speed, params: dict) -> bytes:
    from tts_webui_extension.openai_tts_api.harness import result_to_wav

    from .main import tts

    params = dict(params or {})
    params.pop("model_name", None)  # the model is fixed; "kokoro" is the name clients use
    result = tts(
        text=text,
        voice=voice or "af_heart",
        speed=speed or 1.0,
        model_name=_REPO_ID,
        **params,
    )
    return result_to_wav(result)


def _voices_fn(model: str) -> list:
    from .CHOICES import CHOICES

    return [{"value": voice, "label": label} for label, voice in CHOICES.items()]


def register():
    if not os.environ.get("OPENAI_PROXY_HOST"):
        return
    try:
        from tts_webui_extension.openai_tts_api.harness import setup_oai_server

        # host is passed on purpose: older harness releases default to 0.0.0.0, which would
        # serve Kokoro, without a key, to every device on the network.
        setup_oai_server(tts_fn=_tts_fn, get_voices_fn=_voices_fn, model=MODEL, host="127.0.0.1")
    except Exception as e:
        print(f"Error registering the Kokoro API adapter: {e}")
        print("Kokoro will not be available on the OpenAI API.")
