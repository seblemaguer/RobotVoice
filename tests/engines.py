import numpy as np

from voicedesigner.synthesizer.base import Synthesizer


class Tone(Synthesizer):
    """An out-of-tree engine, which also records what it was asked."""

    last_call = None

    def synth(self, text, voice=None, **params):
        Tone.last_call = {"text": text, "voice": voice, **params}
        t = np.arange(22050) / 22050
        return (20000 * np.sin(2 * np.pi * params.get("freq", 140) * t)).astype(np.int16), 22050
