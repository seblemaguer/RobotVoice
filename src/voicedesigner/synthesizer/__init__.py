import importlib
import logging
import os
import re
from typing import Any

from voicedesigner.synthesizer.base import Synthesizer
from voicedesigner.synthesizer.espeak import EspeakSynthesizer
from voicedesigner.synthesizer.rest import RestSynthesizer

logger = logging.getLogger(__name__)

ENGINE_TYPES = {"rest": RestSynthesizer, "espeak": EspeakSynthesizer}
ENV_VARIABLE = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """Replace ${VAR} and ${VAR:-default}, raises KeyError if a variable without default is not set."""
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    if isinstance(value, str):
        return ENV_VARIABLE.sub(lambda m: os.environ[m[1]] if m[2] is None else os.environ.get(m[1], m[2]), value)
    return value


def engine_class(kind: str) -> type[Synthesizer]:
    """A built-in type, or the "package.module:Class" of an engine living anywhere else."""
    if kind in ENGINE_TYPES:
        return ENGINE_TYPES[kind]
    module, _, name = kind.partition(":")
    return getattr(importlib.import_module(module), name)


def build_engines(config: dict[str, dict]) -> dict[str, Synthesizer]:
    engines = {}
    for name, engine_config in config.items():
        try:
            options = expand_env(engine_config)
        except KeyError as e:
            logger.warning(f"Skipping engine {name}: the environment variable {e} is not set")
            continue
        kind = options.pop("type")
        engines[name] = engine_class(kind)(**options)
    return engines
