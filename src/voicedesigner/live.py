import numpy as np
import numpy.typing as npt

from voicedesigner.errors import RequestError
from voicedesigner.vst import MIN_PROCESSING_RATE, PluginHost

# A block longer than this is refused: a live stream sends a few milliseconds at a time
MAX_BLOCK_SECONDS = 1.0


class LiveSession:
    """A stream processed block by block, through a chain which can be changed at any time: the change applies from
    the next block, without interrupting the sound. The session has its own plugin instances, whose state (reverb
    tails, delays, pitch detection) carries over from one block to the next.
    """

    def __init__(self, host: PluginHost, sr: int):
        if not MIN_PROCESSING_RATE <= sr <= 192000:
            raise RequestError(f"The sample rate of a stream must be between {MIN_PROCESSING_RATE} and 192000 Hz")
        self._host = host
        self.sr = sr
        self._chain: list[dict] = []
        self._plugins = {}
        self._dry_delays: dict[int, npt.NDArray] = {}
        self._time = 0  # samples processed, for the phase of the carriers

    def configure(self, chain: list[dict]):
        """Change the chain. If it is invalid, the previous one stays in place and RequestError is raised."""
        previous = self._chain
        try:
            self._host.check_chain(chain)
            for link in chain:
                name = link["plugin"]
                if name not in self._plugins:
                    self._plugins[name] = self._host.instantiate(name)
                plugin = self._plugins[name]
                # Back to the initial values, so that a parameter no longer given goes back to its default
                for parameter, raw_value in self._host.initial_state(name).items():
                    if plugin.parameters[parameter].raw_value != raw_value:
                        plugin.parameters[parameter].raw_value = raw_value
                self._host.configure(plugin, name, link.get("parameters", {}))
        except RequestError:
            if chain is not previous:
                self.configure(previous)
            raise
        self._chain = chain

    def process(self, block: npt.NDArray) -> npt.NDArray:
        """A mono float32 block, processed through the current chain."""
        if block.ndim != 1 or len(block) > MAX_BLOCK_SECONDS * self.sr:
            raise RequestError(f"A block must be mono and at most {MAX_BLOCK_SECONDS} s long")
        stereo = np.stack((block, block)).astype(np.float32)
        for index, link in enumerate(self._chain):
            plugin = self._plugins[link["plugin"]]
            inputs = self._host.with_carrier(link, stereo, self._time, self.sr)
            effected = self._host.run(plugin, link, inputs, self.sr, reset=False)
            mix = link.get("mix", 1.0)
            if mix < 1.0:
                # Streamed, a plugin's output comes late by its latency: the dry signal waits as much
                dry = self._delay(index, stereo, getattr(plugin, "reported_latency_samples", 0))
                effected = mix * effected + (1 - mix) * dry
            stereo = effected.astype(np.float32)
        self._time += len(block)
        return np.clip(stereo.mean(axis=0), -1.0, 1.0).astype(np.float32)

    def _delay(self, index: int, stereo: npt.NDArray, samples: int) -> npt.NDArray:
        held = self._dry_delays.get(index)
        if held is None or held.shape[1] != samples:  # first block, or the latency changed
            held = np.zeros((2, samples), dtype=np.float32)
        joined = np.concatenate((held, stereo), axis=1)
        self._dry_delays[index] = joined[:, joined.shape[1] - samples :]
        return joined[:, : stereo.shape[1]]
