import logging
import os
import threading
import tomllib
from importlib import resources
from pathlib import Path

import numpy.typing as npt

from voicedesigner.dsp import normalize, to_mono_float
from voicedesigner.errors import RequestError
from voicedesigner.live import LiveSession
from voicedesigner.synthesizer import build_engines
from voicedesigner.vst import PluginHost

logging.basicConfig(level=logging.INFO)

MAX_TEXT_LENGTH = 5000
PARAMETERS = {"engine", "voice", "params", "preset", "chain"}


def load_config() -> dict:
    path = os.environ.get("VOICEDESIGNER_CONFIG")
    default = resources.files("voicedesigner").joinpath("default_config.toml")
    return tomllib.loads(Path(path).read_text() if path else default.read_text())


config = load_config()
engines = build_engines(config["engines"])
plugins = PluginHost(Path(os.environ.get("VOICEDESIGNER_VST_DIR", "./VSTs")), config.get("plugin_defaults"))

# Plugin instances are shared and hold their settings, so calls take turns
_plugins_lock = threading.Lock()


def plugin_parameters(name: str) -> list[dict]:
    with _plugins_lock:  # loads the plugin the first time
        return plugins.parameters(name)


def live_session(sr: int) -> LiveSession:
    return LiveSession(plugins, sr)


def presets() -> dict[str, dict]:
    """The presets whose plugins are all installed."""
    installed = set(plugins.names())
    return {
        name: preset
        for name, preset in config.get("presets", {}).items()
        if {link["plugin"] for link in preset.get("chain", [])} <= installed
    }


def default_engine() -> str | None:
    names = [name for name, engine in engines.items() if engine.available()] or list(engines)
    return names[0] if names else None


def synthesize(text: str, parameters: dict | None = None) -> tuple[npt.NDArray, int]:
    """Text to audio. Everything in `parameters` is optional, so callers choose their level of control:

    {}                                                the default engine, unprocessed
    {"preset": "plate"}                               a named chain
    {"chain": [{"plugin": "X", "parameters": {...}}]} any chain (replaces the one of the preset)
    {"engine": "espeak", "voice": "en-gb", "params": {"rate": 120}}
    """
    parameters = parameters or {}
    if unknown := set(parameters) - PARAMETERS:
        raise RequestError(f"Unknown fields {sorted(unknown)}, expected some of {sorted(PARAMETERS)}")

    text = str(text).strip()
    if not text:
        raise RequestError("There is no text to synthesize")
    if len(text) > MAX_TEXT_LENGTH:
        raise RequestError(f"The text is longer than {MAX_TEXT_LENGTH} characters")

    chain = []
    if parameters.get("preset") is not None:
        available = presets()
        if parameters["preset"] not in available:
            raise RequestError(f"Unknown preset {parameters['preset']!r}, expected one of {list(available)}")
        chain = available[parameters["preset"]].get("chain", [])
    chain = parameters.get("chain", chain)

    engine_name = parameters.get("engine") or default_engine()
    if engine_name not in engines:
        raise RequestError(f"Unknown engine {engine_name!r}, expected one of {list(engines)}")
    engine = engines[engine_name]

    params = parameters.get("params", {})
    if not isinstance(params, dict):
        raise RequestError("params must be an object")
    voice, params = engine.validate(parameters.get("voice"), params)
    audio, sr = engine.synth(text, voice, **params)
    audio = to_mono_float(audio)

    if chain:
        with _plugins_lock:
            audio, sr = plugins.process(chain, audio, sr)
    return normalize(audio), sr
