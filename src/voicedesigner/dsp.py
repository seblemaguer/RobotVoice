import numpy as np
import numpy.typing as npt

SILENCE_RMS = 1e-4


def rms(audio: npt.NDArray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def to_mono_float(audio: npt.NDArray) -> npt.NDArray:
    """Convert what an engine returned to the float32 mono signal the effects expect."""
    audio = np.asarray(audio)
    if audio.dtype.kind in "iu":
        audio = audio / float(np.iinfo(audio.dtype).max)
    if audio.ndim == 2:
        # (channels, samples) or (samples, channels): the channel axis is the short one
        audio = audio.mean(axis=int(np.argmin(audio.shape)))
    return audio.astype(np.float32)


def normalize(audio: npt.NDArray, rms_level: int = -8) -> npt.NDArray:
    """
    Normalize the signal to an RMS level, without letting the peaks clip.
    Args:
        - audio    (np array) : waveform
        - rms_level (int) : rms level in dB.
    """
    audio = np.asarray(audio, dtype=np.float32)
    current = rms(audio)
    if current < SILENCE_RMS:  # silence has no level to normalize, it would only amplify the noise
        return audio

    # linear rms level and scaling factor
    r = 10 ** (rms_level / 10.0)
    a = r / current

    return audio * min(a, 1.0 / float(np.max(np.abs(audio))))
