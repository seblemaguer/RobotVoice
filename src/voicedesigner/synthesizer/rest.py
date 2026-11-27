import io
import logging
import re
import socket
from typing import Any, Callable
from urllib.parse import quote, urlparse

import numpy.typing as npt
import requests
import soundfile as sf

from voicedesigner.errors import SynthesisError
from voicedesigner.synthesizer.base import Synthesizer

logger = logging.getLogger(__name__)
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def fill(template: Any, values: dict, encode: Callable[[str], str] = str) -> Any:
    """Replace the {placeholders} of a request template.

    A value that is only a placeholder keeps its type (numbers stay numbers), and is
    dropped from its object when it has no value.
    """
    if isinstance(template, dict):
        filled = {key: fill(value, values, encode) for key, value in template.items()}
        return {key: value for key, value in filled.items() if value is not None}
    if isinstance(template, list):
        return [fill(value, values, encode) for value in template]
    if not isinstance(template, str):
        return template
    if match := PLACEHOLDER.fullmatch(template):
        return values.get(match[1])
    return PLACEHOLDER.sub(lambda match: encode(str(values.get(match[1], ""))), template)


class RestSynthesizer(Synthesizer):
    """Any engine behind an HTTP API which answers with audio, described only by configuration."""

    def __init__(
        self,
        url: str,
        method: str = "POST",
        body: dict | None = None,
        headers: dict | None = None,
        timeout: float = 120,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._url = url
        self._method = method.upper()
        self._body = {"text": "{text}"} if body is None else body
        self._headers = headers or {}
        self._timeout = timeout

    def available(self) -> bool:
        url = urlparse(self._url)
        port = url.port or (443 if url.scheme == "https" else 80)
        try:
            socket.create_connection((url.hostname, port), timeout=0.5).close()
            return True
        except OSError:
            return False

    def synth(self, text: str, voice: str | None = None, **params) -> tuple[npt.NDArray, int]:
        values = {"text": text, "voice": voice, **params}
        body = fill(self._body, values)
        try:
            r = requests.request(
                self._method,
                fill(self._url, values, lambda value: quote(value, safe="")),
                headers=self._headers,
                timeout=self._timeout,
                **({"params": body} if self._method == "GET" else {"json": body}),
            )
        except requests.RequestException as e:
            # The details hold the URL, which clients have no reason to know
            logger.warning(f"Request to {self._url} failed: {e}")
            raise SynthesisError(f"Could not reach the synthesis engine ({type(e).__name__})") from e

        content_type = r.headers.get("content-type", "")
        if not r.ok or not content_type.startswith(("audio/", "application/octet-stream")):
            raise SynthesisError(f"The synthesis engine answered {r.status_code} ({content_type}): {r.text[:300]}")

        try:
            audio, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        except sf.LibsndfileError as e:
            raise SynthesisError(f"The synthesis engine sent audio which cannot be decoded: {e}") from e
        return audio, sr
