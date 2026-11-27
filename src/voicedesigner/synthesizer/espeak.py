import io
import shutil
import subprocess

import numpy.typing as npt
import soundfile as sf

from voicedesigner.errors import SynthesisError
from voicedesigner.synthesizer.base import Synthesizer


class EspeakSynthesizer(Synthesizer):
    """Local formant synthesis: needs no model nor server, only the espeak-ng program."""

    def __init__(self, binary: str = "espeak-ng", **kwargs):
        super().__init__(**kwargs)
        self._binary = binary

    def available(self) -> bool:
        return shutil.which(self._binary) is not None

    def synth(
        self, text: str, voice: str | None = None, rate: float = 150, pitch: float = 50
    ) -> tuple[npt.NDArray, int]:
        # The text goes through stdin, so that it can't be read as a command line option
        command = [self._binary, "--stdout", "--stdin", "-s", str(int(rate)), "-p", str(int(pitch))]
        if voice:
            command += ["-v", voice]
        try:
            result = subprocess.run(command, input=text.encode(), capture_output=True, timeout=60, check=True)
            audio, sr = sf.read(io.BytesIO(result.stdout), dtype="float32")
        except (OSError, subprocess.SubprocessError, sf.LibsndfileError) as e:
            raise SynthesisError(f"espeak-ng failed: {e}") from e
        return audio, sr
