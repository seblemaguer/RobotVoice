import numpy.typing as npt

from voicedesigner.errors import RequestError


class Synthesizer:
    """A synthesis engine. Subclass it and implement `synth` to add a new methodology.

    `voices` is a list of names. `parameters` describes the engine's controls, and
    the client draws them without any engine-specific code:
        {"name": "speed", "label": "Speed", "min": 0.5, "max": 2, "step": 0.1, "default": 1}
        {"name": "style", "label": "Style", "choices": ["calm", "happy"], "default": "calm"}
    """

    def __init__(self, label: str | None = None, voices: list[str] | None = None, parameters: list[dict] | None = None):
        self.label = label
        self._voices = voices or []
        self._parameters = parameters or []

    def available(self) -> bool:
        return True

    def voices(self) -> list[str]:
        return self._voices

    def parameters(self) -> list[dict]:
        return self._parameters

    def synth(self, text: str, voice: str | None = None, **params) -> tuple[npt.NDArray, int]:
        raise NotImplementedError("This is an abstract method which should be overriden!")

    def describe(self, name: str) -> dict:
        """What clients may know about the engine: never the URL or the headers, they can hold secrets."""
        return {
            "name": name,
            "label": self.label or name,
            "available": self.available(),
            "voices": self.voices(),
            "parameters": self.parameters(),
        }

    def validate(self, voice: str | None, params: dict) -> tuple[str | None, dict]:
        """Check a request against what the engine declares, and fill in the defaults."""
        voices = self.voices()
        if voices and voice is None:
            voice = voices[0]
        if voices and voice not in voices:
            raise RequestError(f"Unknown voice {voice!r}, expected one of {voices}")

        schema = {p["name"]: p for p in self.parameters()}
        if unknown := set(params) - set(schema):
            raise RequestError(f"Unknown parameters {sorted(unknown)}, expected some of {sorted(schema)}")

        checked = {name: spec.get("default") for name, spec in schema.items()}
        for name, value in params.items():
            spec = schema[name]
            if "choices" in spec:
                if value not in spec["choices"]:
                    raise RequestError(f"{name} must be one of {spec['choices']}")
                checked[name] = value
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise RequestError(f"{name} must be a number") from None
            if not spec["min"] <= value <= spec["max"]:
                raise RequestError(f"{name} must be between {spec['min']} and {spec['max']}")
            checked[name] = value
        return voice, checked
