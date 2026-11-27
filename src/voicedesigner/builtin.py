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
    """The flanger of RobotVoice (https://github.com/polvanrijn/RobotVoice): a feedback delay modulated by a sine.

    It can process a sound in blocks (reset=False after the first): the feedback reads past output, which is kept
    from one block to the next, so the result is the same as processing the whole sound at once.
    """

    reported_latency_samples = 0

    def __init__(self):
        # Set through __dict__, as __setattr__ only takes parameters
        self.__dict__["parameters"] = {
            "frequency": Parameter("Frequency", 0.0, 50.0, 1.0, "Hz"),
            "depth": Parameter("Depth", 0.0, 100.0, 10.0, "ms"),
            "delay": Parameter("Delay", 0.0, 100.0, 1.0, "ms"),
            "dry": Parameter("Dry", 0.0, 1.0, 0.3),
            "wet": Parameter("Wet", 0.0, 1.0, 0.7),
        }
        self.__dict__["_history"] = None  # past output, per channel, as long as the longest possible delay
        self.__dict__["_time"] = 0  # index of the next sample, for the phase of the LFO

    def _flange(self, history: npt.NDArray, data: npt.NDArray, modwave: npt.NDArray) -> npt.NDArray:
        # shortcut: a Python loop (about 1 s per minute of audio), move to numba or C if it gets in the way
        out, dry, wet = np.concatenate((history, data)), self.dry, self.wet
        first = self._time - len(history)  # time of out[0]
        for i in range(len(history), len(out)):
            index = int(self._time + i - len(history) - modwave[i - len(history)])
            if index >= first and index >= 0:
                out[i] = out[i] * dry + out[index - first] * wet
        return out

    def __call__(self, audio: npt.NDArray, sr: int, reset: bool = True) -> npt.NDArray:
        longest = int(sr * 0.2) + 2  # the maximal delay plus depth: 200 ms
        if reset or self._history is None or len(self._history) != len(audio):
            self.__dict__["_history"] = np.zeros((len(audio), 0), dtype=np.float32)
            self.__dict__["_time"] = 0
        ms = sr / 1000
        time = self._time + np.arange(audio.shape[-1])
        modwave = (np.sin(2 * np.pi * self.frequency * time / sr) / 2 + 0.5) * self.depth * ms + self.delay * ms
        if np.array_equal(audio[0], audio[-1]) and np.array_equal(self._history[0], self._history[-1]):
            flanged = [self._flange(self._history[0], audio[0], modwave)] * len(audio)  # the usual case, mono
        else:
            flanged = [self._flange(history, channel, modwave) for history, channel in zip(self._history, audio)]
        flanged = np.stack(flanged)
        self.__dict__["_history"] = flanged[:, -longest:]
        self.__dict__["_time"] = self._time + audio.shape[-1]
        return flanged[:, flanged.shape[1] - audio.shape[-1] :]


class FrequencyShifter(BuiltinEffect):
    """Moves every frequency by the same number of hertz (Bode shifter): harmonics stop being multiples of the pitch.

    A whole sound (reset=True) is shifted exactly, in the frequency domain. Blocks of a stream (reset=False) go through a
    Hilbert filter instead, which delays them by its half length (reported_latency_samples) and doesn't shift below
    about 100 Hz accurately.
    """

    HALF_TAPS = 256
    reported_latency_samples = HALF_TAPS

    def __init__(self):
        self.__dict__["parameters"] = {"shift": Parameter("Shift", -200.0, 200.0, 0.0, "Hz")}
        taps = np.arange(-self.HALF_TAPS, self.HALF_TAPS + 1)
        hilbert = np.zeros(len(taps))
        odd = taps % 2 != 0
        hilbert[odd] = 2 / (np.pi * taps[odd])
        self.__dict__["_hilbert"] = hilbert * np.blackman(len(taps))
        self.__dict__["_past"] = None  # the last inputs, per channel, that the filter still needs
        self.__dict__["_time"] = 0

    def __call__(self, audio: npt.NDArray, sr: int, reset: bool = True) -> npt.NDArray:
        n = audio.shape[-1]
        if reset:
            self.__dict__["_past"] = None
            # The analytic signal (negative frequencies removed) turned by the shift, over the whole sound at once
            spectrum = np.fft.fft(audio, axis=-1)
            spectrum[..., 1 : (n + 1) // 2] *= 2
            spectrum[..., (n + 1) // 2 :] = 0
            if n % 2 == 0:
                spectrum[..., n // 2] /= 2
            analytic = np.fft.ifft(spectrum, axis=-1)
            return np.real(analytic * np.exp(2j * np.pi * self.shift * np.arange(n) / sr)).astype(np.float32)

        if self._past is None or len(self._past) != len(audio):
            self.__dict__["_past"] = np.zeros((len(audio), 2 * self.HALF_TAPS), dtype=np.float32)
            self.__dict__["_time"] = 0
        joined = np.concatenate((self._past, audio), axis=1)
        real = joined[:, self.HALF_TAPS : self.HALF_TAPS + n]
        imaginary = np.stack([np.convolve(channel, self._hilbert, "valid") for channel in joined])
        phase = 2 * np.pi * self.shift * (self._time + np.arange(n)) / sr
        self.__dict__["_past"] = joined[:, joined.shape[1] - 2 * self.HALF_TAPS :]
        self.__dict__["_time"] = self._time + n
        return (real * np.cos(phase) - imaginary * np.sin(phase)).astype(np.float32)


BUILTIN_EFFECTS = {"RobotVoice Flanger": RobotVoiceFlanger, "Frequency Shifter": FrequencyShifter}
