class RequestError(ValueError):
    """The client asked for something invalid (HTTP 400)."""


class SynthesisError(RuntimeError):
    """The synthesis engine failed or could not be reached (HTTP 502)."""
