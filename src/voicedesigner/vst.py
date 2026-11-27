import logging
import re
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pedalboard import VST3Plugin, load_plugin
from pedalboard.io import StreamResampler

from voicedesigner.builtin import BUILTIN_EFFECTS
from voicedesigner.dsp import SILENCE_RMS, rms
from voicedesigner.errors import RequestError

# Parameters reaching -inf (mostly dB gains) can't go through JSON or on a slider: the floor stands for it
INFINITE_FLOOR = 96.0
# Below this rate some plugins pass the audio through without processing it, without any warning (Selene at 22 kHz)
MIN_PROCESSING_RATE = 44100
# Room for what plugins add after the end of the speech, such as a reverb
TAIL_SECONDS = 5.0
TAIL_THRESHOLD = 1e-3
LINK_FIELDS = {"plugin", "parameters", "mix", "carrier"}
# The level of the carrier RobotVoice fed to its vocoder
CARRIER_AMPLITUDE = 0.2
# Not discovered. Factory presets: hosted this way, they change nothing, or change the sound without reporting it so
# the parameters would show wrong values, or mute the plugin. The others are placeholders of the plugins.
HIDDEN_PARAMETERS = re.compile(r"preset|program|reserved\d*(_.*)?|deleted_param|unknown|placebo")


class PluginHost:
    """Loads the VST3 plugins of a folder and the built-in effects, discovers their parameters and runs chains of them."""

    def __init__(
        self,
        plugins_path: Path,
        plugin_defaults: dict[str, dict] | None = None,
        bundle_plugins: dict[str, list[str]] | None = None,
    ):
        self._logger = logging.getLogger(self.__class__.__name__)
        self._plugins = {}
        self._initial_state = {}
        self._parameters = {}

        paths = [plugins_path] if plugins_path.suffix == ".vst3" else sorted(plugins_path.glob("*.vst3"))
        for path in paths:
            try:
                names = VST3Plugin.get_plugin_names_for_file(str(path.resolve()))
            except Exception as e:  # one broken plugin shouldn't take the service down
                self._logger.warning(f"Ignoring {path}, it can't be loaded: {e}")
                continue
            if len(names) == 1:
                self._load(path, None, path.stem, plugin_defaults)
                continue
            # Bundles such as LSP hold hundreds of plugins taking a second each to load: only the ones asked for
            wanted = (bundle_plugins or {}).get(path.stem)
            if not wanted:
                self._logger.warning(
                    f"Ignoring {path}: it holds {len(names)} plugins, list those to load in bundle_plugins"
                )
            for name in wanted or []:
                if name in names:
                    self._load(path, name, name, plugin_defaults)
                else:
                    self._logger.warning(f"{path} has no plugin named {name!r}")

        if not self._plugins:
            self._logger.warning(f"No VST3 plugin found in {plugins_path}")
        for name, effect in BUILTIN_EFFECTS.items():
            self._add(name, effect(), plugin_defaults)

    def _load(self, path: Path, plugin_name: str | None, name: str, plugin_defaults: dict[str, dict] | None):
        try:
            plugin = load_plugin(str(path.resolve()), plugin_name=plugin_name)
        except Exception as e:  # one broken plugin shouldn't take the service down
            self._logger.warning(f"Ignoring {name} from {path}, it can't be loaded: {e}")
            return
        if not plugin.is_effect:
            self._logger.warning(f"Ignoring {name} from {path}, it is not an effect")
            return
        self._add(name, plugin, plugin_defaults)

    def _add(self, name: str, plugin, plugin_defaults: dict[str, dict] | None):
        for parameter, value in (plugin_defaults or {}).get(name, {}).items():
            setattr(plugin, parameter, value)
        self._plugins[name] = plugin
        self._initial_state[name] = {parameter: p.raw_value for parameter, p in plugin.parameters.items()}
        self._parameters[name] = [
            self._describe(plugin, parameter)
            for parameter in plugin.parameters
            if not HIDDEN_PARAMETERS.fullmatch(parameter)
        ]

    @staticmethod
    def _describe(plugin, name: str) -> dict:
        """One parameter, in the units of the plugin: the values accepted by `process`."""
        info = plugin.parameters[name]
        value = getattr(plugin, name)
        spec = {"name": name, "label": info.name if info.label is None else f"{info.name} [{info.label}]"}
        if info.type is bool:
            return {**spec, "type": "bool", "default": bool(value)}
        if info.type is str:
            return {**spec, "choices": [str(v) for v in info.valid_values], "default": str(value)}

        low, high = info.min_value, info.max_value
        unbounded = bool(np.isinf(low) or np.isinf(high))
        if unbounded:
            low, high = max(low, -INFINITE_FLOOR), min(high, INFINITE_FLOOR)
        step = 1.0 if unbounded else info.step_size or info.approximate_step_size or (high - low) / 100
        return {**spec, "min": low, "max": high, "step": step, "default": float(np.clip(value, low, high))}

    def _plugin(self, name: str):
        if name not in self._plugins:
            raise RequestError(f"Unknown plugin {name!r}, expected one of {self.names()}")
        return self._plugins[name]

    def names(self) -> list[str]:
        return list(self._plugins)

    def parameters(self, name: str) -> list[dict]:
        self._plugin(name)
        return self._parameters[name]

    def all_parameters(self) -> dict[str, list[dict]]:
        return self._parameters

    def reset(self, name: str):
        plugin = self._plugin(name)
        for parameter, raw_value in self._initial_state[name].items():
            if plugin.parameters[parameter].raw_value != raw_value:
                plugin.parameters[parameter].raw_value = raw_value

    def _configure(self, name: str, values: dict):
        plugin = self._plugin(name)
        if not isinstance(values, dict):
            raise RequestError(f"The parameters of {name} must be an object")
        for parameter, value in values.items():
            if parameter not in plugin.parameters or HIDDEN_PARAMETERS.fullmatch(parameter):
                raise RequestError(f"{parameter} is not a parameter of {name}")
            info = plugin.parameters[parameter]
            if info.type is bool and isinstance(value, str):
                value = value.lower() in ("1", "true", "on")
            try:
                value = info.type(value)
                if info.type is float and np.isinf(info.min_value) and value <= -INFINITE_FLOOR:
                    value = info.min_value
                setattr(plugin, parameter, value)
            except (TypeError, ValueError) as e:
                raise RequestError(f"Invalid value {value!r} for {parameter} of {name}: {e}") from e

    @staticmethod
    def _number(value, name: str, low: float, high: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise RequestError(f"{name} must be a number between {low} and {high}")
        return float(value)

    def _check_link(self, link) -> dict:
        if not isinstance(link, dict) or "plugin" not in link:
            raise RequestError('Each step of the chain must be {"plugin": name, "parameters": {...}}')
        if unknown := set(link) - LINK_FIELDS:
            raise RequestError(f"Unknown fields {sorted(unknown)} in the chain, expected some of {sorted(LINK_FIELDS)}")
        self._number(link.get("mix", 1.0), "mix", 0.0, 1.0)
        carrier = link.get("carrier")
        if carrier is not None:
            if not isinstance(carrier, dict) or set(carrier) - {"frequency", "amplitude"} or "frequency" not in carrier:
                raise RequestError('carrier must be {"frequency": Hz, "amplitude": 0 to 1}')
            self._number(carrier["frequency"], "The frequency of the carrier", 1.0, 20000.0)
            self._number(carrier.get("amplitude", CARRIER_AMPLITUDE), "The amplitude of the carrier", 0.0, 1.0)
        return link

    def process(self, chain: list[dict], audio: npt.NDArray, sr: int) -> tuple[npt.NDArray, int]:
        """Run mono audio through the chain, settings only last for this call. Each step is
        {"plugin": name, "parameters": {...}, "mix": 0 to 1, "carrier": {"frequency": Hz, "amplitude": 0 to 1}},
        with only "plugin" required. The carrier, a square wave, replaces the left input of the plugin (a vocoder's
        carrier input), and mix blends the output of the step with its input.
        """
        if not isinstance(chain, list):
            raise RequestError('The chain must be a list of {"plugin": name, "parameters": {...}}')
        names = [self._check_link(link)["plugin"] for link in chain]
        # shortcut: a plugin instance holds one set of settings, load instances per chain to allow repeats
        if len(set(names)) != len(names):
            raise RequestError("A plugin can only appear once in a chain")

        for link in chain:
            self.reset(link["plugin"])
            self._configure(link["plugin"], link.get("parameters", {}))

        if sr < MIN_PROCESSING_RATE:
            resampler = StreamResampler(sr, MIN_PROCESSING_RATE, 1)
            audio = np.concatenate([resampler.process(audio[None]), resampler.process(None)], axis=1)[0]
            sr = MIN_PROCESSING_RATE

        padded = np.concatenate((audio, np.zeros(int(TAIL_SECONDS * sr), dtype=np.float32)))
        # Stereo as not all the plugins accept mono
        stereo = np.stack((padded, padded))
        for link in chain:
            inputs = stereo
            if carrier := link.get("carrier"):
                time = np.arange(stereo.shape[1]) / sr
                square = carrier.get("amplitude", CARRIER_AMPLITUDE) * np.sign(
                    np.sin(2 * np.pi * carrier["frequency"] * time)
                )
                inputs = np.stack((square, stereo[1])).astype(np.float32)
            # Reset so the tail of a sound doesn't leak in the next one.
            # Plugins can only reset on the main thread of the process: don't serve this with threads.
            effected = self._plugins[link["plugin"]](inputs, sr, reset=True)
            mix = link.get("mix", 1.0)
            stereo = (mix * effected + (1 - mix) * stereo).astype(np.float32)

        effected = stereo.mean(axis=0)
        if rms(effected) < SILENCE_RMS <= rms(audio):
            raise RequestError(f"The chain {names} produced silence, check the settings of its plugins")

        # Keep the tail, up to where it fades out
        audible = np.nonzero(np.abs(effected) > TAIL_THRESHOLD * np.abs(effected).max())[0]
        return effected[: max(len(audio), audible[-1] + 1)], sr
