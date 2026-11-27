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
    """Lists the VST3 plugins of a folder and the built-in effects, loads them when first used, discovers their
    parameters and runs chains of them. Plugins added to, removed from or replaced in the folder are taken into account
    without restarting.
    """

    def __init__(self, plugins_path: Path, plugin_defaults: dict[str, dict] | None = None):
        self._logger = logging.getLogger(self.__class__.__name__)
        self._path = plugins_path
        self._defaults = plugin_defaults or {}
        # name -> (bundle, name of the plugin in the bundle when it holds several), bundle None for the built-ins
        self._catalog: dict[str, tuple[Path | None, str | None]] = {}
        # bundle -> (modification time, names of its plugins): listing a bundle such as LSP takes a second
        self._bundles: dict[Path, tuple[float, list[str]]] = {}
        self._plugins = {}
        self._initial_state = {}
        self._parameters = {}
        self.scan()

    def scan(self):
        """Update the list of the plugins from the folder, without loading them."""
        paths = [self._path] if self._path.suffix == ".vst3" else sorted(self._path.glob("*.vst3"))
        catalog = {}
        for path in paths:
            # shortcut: a bundle replaced in place is noticed, one whose files are only edited inside is not
            mtime = path.stat().st_mtime
            if path not in self._bundles or self._bundles[path][0] != mtime:
                try:
                    names = VST3Plugin.get_plugin_names_for_file(str(path.resolve()))
                except Exception as e:  # one broken plugin shouldn't take the service down
                    self._logger.warning(f"Ignoring {path}, it can't be read: {e}")
                    continue
                if path in self._bundles:  # replaced: its plugins are loaded again from the new files
                    for name in [name for name, (bundle, _) in self._catalog.items() if bundle == path]:
                        self._unload(name)
                self._bundles[path] = (mtime, names)
            names = self._bundles[path][1]
            for name in names:
                catalog[path.stem if len(names) == 1 else name] = (path, None if len(names) == 1 else name)
        catalog.update({name: (None, None) for name in BUILTIN_EFFECTS})

        for name in set(self._catalog) - set(catalog):
            self._unload(name)
        for path in set(self._bundles) - set(paths):
            del self._bundles[path]
        self._catalog = catalog

    def _unload(self, name: str):
        for loaded in (self._plugins, self._initial_state, self._parameters):
            loaded.pop(name, None)

    def instantiate(self, name: str):
        """A new instance of a plugin, with its configured defaults: live streams each have their own."""
        self._plugin(name)  # checks the name, and records the initial state and the parameters
        return self._new(name)

    def initial_state(self, name: str) -> dict[str, float]:
        self._plugin(name)
        return self._initial_state[name]

    def _new(self, name: str):
        path, plugin_name = self._catalog[name]
        if path is None:
            plugin = BUILTIN_EFFECTS[name]()
        else:
            try:
                plugin = load_plugin(str(path.resolve()), plugin_name=plugin_name)
            except Exception as e:
                raise RequestError(f"The plugin {name} can't be loaded: {e}") from e
            if not plugin.is_effect:
                raise RequestError(f"The plugin {name} is an instrument, not an effect")
        for parameter, value in self._defaults.get(name, {}).items():
            setattr(plugin, parameter, value)
        return plugin

    def _load(self, name: str):
        plugin = self._new(name)
        self._plugins[name] = plugin
        self._initial_state[name] = {parameter: p.raw_value for parameter, p in plugin.parameters.items()}
        self._parameters[name] = [
            self._describe(plugin, parameter)
            for parameter in plugin.parameters
            if not HIDDEN_PARAMETERS.fullmatch(parameter)
        ]
        self._logger.info(f"Loaded the plugin {name}")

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
            if name not in self._catalog:
                self.scan()  # it may just have been added
            if name not in self._catalog:
                raise RequestError(f"Unknown plugin {name!r}, see GET /api/v1/plugins")
            self._load(name)
        return self._plugins[name]

    def names(self) -> list[str]:
        """All the plugins available, loaded or not."""
        self.scan()
        return list(self._catalog)

    def loaded(self) -> list[str]:
        return list(self._plugins)

    def parameters(self, name: str) -> list[dict]:
        self._plugin(name)
        return self._parameters[name]

    def reset(self, name: str):
        plugin = self._plugin(name)
        for parameter, raw_value in self._initial_state[name].items():
            if plugin.parameters[parameter].raw_value != raw_value:
                plugin.parameters[parameter].raw_value = raw_value

    def _configure(self, name: str, values: dict):
        self.configure(self._plugin(name), name, values)

    @staticmethod
    def configure(plugin, name: str, values: dict):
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

    @staticmethod
    def run(plugin, link: dict, inputs: npt.NDArray, sr: int, reset: bool) -> npt.NDArray:
        """Plugins can only reset on the main thread of the process: don't serve this with threads."""
        try:
            return plugin(inputs, sr, reset=reset)
        except ValueError as e:
            if "channel" not in str(e):
                raise
        # A mono plugin (LSP's "... Mono"), which has no second input for a carrier
        if link.get("carrier"):
            raise RequestError(f"{link['plugin']} is mono: it can't take a carrier, which needs a second input")
        return np.repeat(plugin(inputs[1:], sr, reset=reset), 2, axis=0)

    @staticmethod
    def with_carrier(link: dict, stereo: npt.NDArray, start: int, sr: int) -> npt.NDArray:
        """The input of a step: the carrier, if any, replaces the left channel. start: index of the first sample."""
        carrier = link.get("carrier")
        if not carrier:
            return stereo
        time = (start + np.arange(stereo.shape[1])) / sr
        square = carrier.get("amplitude", CARRIER_AMPLITUDE) * np.sign(np.sin(2 * np.pi * carrier["frequency"] * time))
        return np.stack((square, stereo[1])).astype(np.float32)

    def check_chain(self, chain) -> list[str]:
        """The names of the plugins of a valid chain, raises RequestError otherwise."""
        if not isinstance(chain, list):
            raise RequestError('The chain must be a list of {"plugin": name, "parameters": {...}}')
        names = [self._check_link(link)["plugin"] for link in chain]
        # shortcut: a plugin instance holds one set of settings, load instances per chain to allow repeats
        if len(set(names)) != len(names):
            raise RequestError("A plugin can only appear once in a chain")
        return names

    def process(self, chain: list[dict], audio: npt.NDArray, sr: int) -> tuple[npt.NDArray, int]:
        """Run mono audio through the chain, settings only last for this call. Each step is
        {"plugin": name, "parameters": {...}, "mix": 0 to 1, "carrier": {"frequency": Hz, "amplitude": 0 to 1}},
        with only "plugin" required. The carrier, a square wave, replaces the left input of the plugin (a vocoder's
        carrier input), and mix blends the output of the step with its input.
        """
        names = self.check_chain(chain)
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
            # Reset so the tail of a sound doesn't leak in the next one
            effected = self.run(self._plugin(link["plugin"]), link, self.with_carrier(link, stereo, 0, sr), sr, True)
            mix = link.get("mix", 1.0)
            stereo = (mix * effected + (1 - mix) * stereo).astype(np.float32)

        effected = stereo.mean(axis=0)
        if rms(effected) < SILENCE_RMS <= rms(audio):
            raise RequestError(f"The chain {names} produced silence, check the settings of its plugins")

        # Keep the tail, up to where it fades out
        audible = np.nonzero(np.abs(effected) > TAIL_THRESHOLD * np.abs(effected).max())[0]
        return effected[: max(len(audio), audible[-1] + 1)], sr
