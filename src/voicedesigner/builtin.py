"""Effects which are not VST plugins, with the interface of a pedalboard plugin so the host treats them the same."""

import numpy as np
import numpy.typing as npt


class Parameter:
    """The part of a pedalboard parameter the host uses. The raw value is the value itself, not a 0 to 1 position."""

    def __init__(self, name: str, low: float, high: float, default: float, label: str | None = None):
        self.name, self.label = name, label
        self.type = float
        self.min_value, self.max_value = low, high
        self.step_size, self.approximate_step_size = None, (high - low) / 100
        self.raw_value = default


class BuiltinEffect:
    is_effect = True
    parameters: dict[str, Parameter] = {}

    def __getattr__(self, name: str):
        if name in self.parameters:
            return self.parameters[name].raw_value
        raise AttributeError(name)

    def __setattr__(self, name: str, value):
        if name not in self.parameters:
            raise AttributeError(f"{name} is not a parameter")
        parameter = self.parameters[name]
        if not parameter.min_value <= value <= parameter.max_value:
            raise ValueError(f"{value} is outside [{parameter.min_value}, {parameter.max_value}]")
        parameter.raw_value = float(value)


class RobotVoiceFlanger(BuiltinEffect):
    """The flanger of RobotVoice (https://github.com/polvanrijn/RobotVoice): a feedback delay modulated by a sine."""

    def __init__(self):
        # Set through __dict__, as __setattr__ only takes parameters
        self.__dict__["parameters"] = {
            "frequency": Parameter("Frequency", 0.0, 50.0, 1.0, "Hz"),
            "depth": Parameter("Depth", 0.0, 100.0, 10.0, "ms"),
            "delay": Parameter("Delay", 0.0, 100.0, 1.0, "ms"),
            "dry": Parameter("Dry", 0.0, 1.0, 0.3),
            "wet": Parameter("Wet", 0.0, 1.0, 0.7),
        }

    def _flange(self, data: npt.NDArray, modwave: npt.NDArray) -> npt.NDArray:
        # shortcut: a Python loop (about 1 s per minute of audio), move to numba or C if it gets in the way
        out, dry, wet = data.copy(), self.dry, self.wet
        for i in range(len(data)):
            index = int(i - modwave[i])
            if 0 <= index < len(data):
                out[i] = out[i] * dry + out[index] * wet
        return out

    def __call__(self, audio: npt.NDArray, sr: int, reset: bool = True) -> npt.NDArray:
        ms = sr / 1000
        modwave = (np.sin(2 * np.pi * self.frequency * np.arange(audio.shape[-1]) / sr) / 2 + 0.5) * self.depth * ms
        modwave += self.delay * ms
        if np.array_equal(audio[0], audio[-1]):  # the usual case, the same signal on both channels
            return np.stack([self._flange(audio[0], modwave)] * len(audio))
        return np.stack([self._flange(channel, modwave) for channel in audio])


class FrequencyShifter(BuiltinEffect):
    """Moves every frequency by the same number of hertz (Bode shifter): harmonics stop being multiples of the pitch."""

    def __init__(self):
        self.__dict__["parameters"] = {"shift": Parameter("Shift", -200.0, 200.0, 0.0, "Hz")}

    def __call__(self, audio: npt.NDArray, sr: int, reset: bool = True) -> npt.NDArray:
        # The analytic signal (negative frequencies removed) turned by the shift, over the whole sound at once
        n = audio.shape[-1]
        spectrum = np.fft.fft(audio, axis=-1)
        spectrum[..., 1 : (n + 1) // 2] *= 2
        spectrum[..., (n + 1) // 2 :] = 0
        if n % 2 == 0:
            spectrum[..., n // 2] /= 2
        analytic = np.fft.ifft(spectrum, axis=-1)
        return np.real(analytic * np.exp(2j * np.pi * self.shift * np.arange(n) / sr)).astype(np.float32)


BUILTIN_EFFECTS = {"RobotVoice Flanger": RobotVoiceFlanger, "Frequency Shifter": FrequencyShifter}
