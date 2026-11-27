import io
import tomllib
from pathlib import Path
from importlib import resources

import numpy as np
import pytest
import soundfile as sf

from voicedesigner import pipeline
from voicedesigner.dsp import normalize, rms, to_mono_float
from voicedesigner.errors import RequestError, SynthesisError
from voicedesigner.synthesizer import expand_env
from voicedesigner.synthesizer.rest import RestSynthesizer, fill
from voicedesigner.builtin import BUILTIN_EFFECTS
from voicedesigner.vst import INFINITE_FLOOR, PluginHost
from tests.engines import Tone

DEFAULT_PRESETS = tomllib.loads(resources.files("voicedesigner").joinpath("default_config.toml").read_text())["presets"]
AVAILABLE = pipeline.plugins.names()
# A bundle can hold hundreds of plugins (LSP), loaded when used: test the first of each bundle and the presets' ones
_first_of_bundle = {}
for _name, (_bundle, _) in pipeline.plugins._catalog.items():
    _first_of_bundle.setdefault(_bundle or _name, _name)
_preset_plugins = [link["plugin"] for preset in DEFAULT_PRESETS.values() for link in preset["chain"]]
PLUGINS = list(dict.fromkeys([*_first_of_bundle.values(), *[n for n in _preset_plugins if n in AVAILABLE]]))
needs_vst = pytest.mark.skipif(not PLUGINS, reason="no VST plugin installed")
INSTALLED = Path(__file__).parents[1] / "VSTs"


def post(client, **body):
    return client.post("/api/v1/synthesize", json={"text": "hello", **body})


def wav(response):
    assert response.status_code == 200, response.data
    assert response.mimetype == "audio/wav"
    return sf.read(io.BytesIO(response.data), dtype="float32")


def test_every_level_uses_the_same_endpoint(client):
    audio, sr = wav(post(client))
    assert sr == 22050 and np.abs(audio).max() > 0
    wav(post(client, preset="empty"))
    wav(post(client, voice="b", params={"freq": 200}, chain=[]))
    assert Tone.last_call == {"text": "hello", "voice": "b", "freq": 200.0, "style": "calm"}


def test_the_backend_only_serves_the_api(client):
    assert client.get("/").status_code == 404
    assert client.get("/").json["error"]
    assert "/api/v1/synthesize" in client.get("/api/v1/").json


def test_a_client_on_another_origin_can_call_the_api(client):
    origin = {"Origin": "http://client.example:8080"}
    preflight = client.options(
        "/api/v1/synthesize",
        headers={**origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "Content-Type"},
    )
    assert preflight.status_code == 200
    assert preflight.headers["Access-Control-Allow-Origin"] in ("*", origin["Origin"])
    assert "content-type" in preflight.headers["Access-Control-Allow-Headers"].lower()
    response = client.post("/api/v1/synthesize", json={"text": "hello"}, headers=origin)
    assert response.status_code == 200 and "Access-Control-Allow-Origin" in response.headers
    assert "Access-Control-Allow-Origin" in client.post("/api/v1/synthesize", json={}, headers=origin).headers


@pytest.mark.parametrize(
    "body",
    [
        {"text": "  "},
        {"text": "x" * 5001},
        {"engine": "nope"},
        {"voice": "nope"},
        {"preset": "nope"},
        {"preset": "needs_missing_plugin"},
        {"params": {"nope": 1}},
        {"params": {"freq": 9999}},
        {"params": {"style": "nope"}},
        {"params": "freq"},
        {"chain": {"plugin": "x"}},
        {"chain": ["x"]},
        {"chain": [{"plugin": "nope"}]},
        {"robot": {"griffin": 1}},
    ],
)
def test_invalid_requests_are_rejected(client, body):
    response = post(client, **body)
    assert response.status_code == 400
    assert response.json["error"]


def test_presets_with_missing_plugins_are_hidden(client):
    assert "needs_missing_plugin" not in client.get("/api/v1/presets").json
    assert client.get("/api/v1/presets").json["empty"]["label"] == "Empty"


def test_unknown_plugin_is_a_client_error(client):
    assert client.get("/api/v1/plugins/nope").status_code == 400


def test_unreachable_engine_is_a_gateway_error(client):
    response = post(client, engine="offline")
    assert response.status_code == 502
    assert "reach" in response.json["error"] and "127.0.0.1" not in response.json["error"]


def test_engines_listing_hides_secrets_and_skips_missing_keys(client):
    body = client.get("/api/v1/engines").json
    assert body["default"] == "tone"
    by_name = {engine["name"]: engine for engine in body["engines"]}
    assert set(by_name) == {"tone", "offline"}
    assert by_name["offline"]["available"] is False
    assert "url" not in by_name["offline"]


def test_fill_keeps_types_and_drops_missing_values():
    template = {"t": "{text}", "n": "{speed}", "v": "{voice}", "s": "say {text}!", "fixed": 3}
    filled = fill(template, {"text": "{voice}", "speed": 1.5, "voice": None})
    assert filled == {"t": "{voice}", "n": 1.5, "s": "say {voice}!", "fixed": 3}


def test_expand_env(monkeypatch):
    monkeypatch.setenv("RV_SET", "x")
    monkeypatch.delenv("RV_UNSET", raising=False)
    assert expand_env({"a": ["${RV_SET}", "${RV_UNSET:-y}"]}) == {"a": ["x", "y"]}
    with pytest.raises(KeyError):
        expand_env("${RV_UNSET}")


class FakeResponse:
    def __init__(self, content, content_type, status=200):
        self.content, self.text = content, content.decode("latin1")
        self.headers = {"content-type": content_type}
        self.status_code, self.ok = status, status < 400


def test_rest_engine_request_and_response(monkeypatch):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((100, 2), dtype=np.float32), 24000, format="WAV", subtype="PCM_24")
    calls = {}

    def fake_request(method, url, **kwargs):
        calls.update(method=method, url=url, **kwargs)
        return FakeResponse(buffer.getvalue(), "audio/x-wav")

    monkeypatch.setattr("requests.request", fake_request)
    engine = RestSynthesizer(
        url="http://x/{voice}", method="GET", body={"q": "{text}"}, headers={"A": "b"}, voices=["a/b"]
    )
    audio, sr = engine.synth("hi", "a/b")
    assert sr == 24000 and audio.shape == (100, 2) and audio.dtype == np.float32
    assert calls["url"] == "http://x/a%2Fb" and calls["params"] == {"q": "hi"} and calls["headers"] == {"A": "b"}


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(b"<h1>boom</h1>", "text/html"),
        FakeResponse(b"", "audio/wav", 500),
        FakeResponse(b"junk", "audio/wav"),
    ],
)
def test_rest_engine_errors(monkeypatch, response):
    monkeypatch.setattr("requests.request", lambda *a, **k: response)
    with pytest.raises(SynthesisError):
        RestSynthesizer(url="http://x").synth("hi")


def test_int16_audio_doesnt_overflow():
    loud = np.full(1000, 20000, dtype=np.int16)
    audio = normalize(to_mono_float(loud))
    assert audio.dtype == np.float32
    assert np.allclose(audio, audio[0]) and 0 < audio[0] <= 1


def test_normalize_handles_silence_and_clipping():
    assert not normalize(np.zeros(10)).any()
    assert np.abs(normalize(np.full(10, 1e-7))).max() < 1e-6  # residual noise isn't amplified
    peaky = np.zeros(10000, dtype=np.float32)
    peaky[0] = 1.0
    assert np.abs(normalize(peaky)).max() <= 1.0 + 1e-6


def test_stereo_is_downmixed():
    assert to_mono_float(np.zeros((100, 2))).shape == (100,)
    assert to_mono_float(np.zeros((2, 100))).shape == (100,)


@needs_vst
def test_discovered_parameters_are_valid_json_and_usable(client):
    listed = set(client.get("/api/v1/plugins").json)
    assert set(PLUGINS) <= listed
    for name in PLUGINS:
        parameters = client.get(f"/api/v1/plugins/{name}").json
        assert parameters
        for spec in parameters:
            if "min" in spec:
                assert spec["min"] <= spec["default"] <= spec["max"] and spec["step"] > 0
                assert np.isfinite([spec["min"], spec["max"], spec["step"], spec["default"]]).all()
            elif "choices" in spec:
                assert spec["default"] in spec["choices"]


@needs_vst
def test_every_discovered_parameter_accepts_its_bounds():
    for name in PLUGINS:
        for spec in pipeline.plugins.parameters(name):
            values = [spec["min"], spec["max"]] if "min" in spec else spec.get("choices", [True, False])
            for value in values:
                pipeline.plugins._configure(name, {spec["name"]: value})
        pipeline.plugins.reset(name)


@needs_vst
def test_factory_presets_and_placeholders_are_not_exposed(client):
    for name in PLUGINS:
        names = {spec["name"] for spec in pipeline.plugins.parameters(name)}
        assert not names & {"preset", "program", "unknown", "placebo", "deleted_param"}
        assert not [n for n in names if n.startswith("reserved")]
        assert post(client, chain=[{"plugin": name, "parameters": {"preset": "Default"}}]).status_code == 400


def speech_like(sr, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return (0.1 * np.abs(np.sin(2 * np.pi * 2.5 * t)) * np.sin(2 * np.pi * 140 * t)).astype(np.float32)


selene = pytest.mark.skipif("Auburn Sounds Selene" not in PLUGINS, reason="Selene not installed")
CHAIN = [{"plugin": "Auburn Sounds Selene", "parameters": {"dry_db": -96.0, "decay": 400.0}}]


@selene
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_chain_processes_at_any_engine_rate(sr):
    # Selene passes low-rate audio through: a real reverb decorrelates from the input and rings after it
    audio = speech_like(sr)
    output, output_sr = pipeline.plugins.process(CHAIN, audio, sr)
    assert output_sr == max(sr, 44100)
    assert len(output) > int(output_sr * 1.2), "the tail was cut"
    tail = output[int(output_sr * 1.05) :]
    assert rms(tail) > 1e-4


@selene
def test_chain_output_rate_reaches_the_client(client):
    _, sr = wav(post(client, chain=CHAIN))
    assert sr == 44100
    _, sr = wav(post(client))
    assert sr == 22050


@needs_vst
def test_infinite_range_parameters_are_discovered():
    infinite = [
        spec for name in PLUGINS for spec in pipeline.plugins.parameters(name) if spec.get("min") == -INFINITE_FLOOR
    ]
    if not infinite:
        pytest.skip("no plugin with such a parameter")
    assert all(spec["step"] == 1.0 for spec in infinite)


@needs_vst
def test_settings_do_not_leak_between_requests(client):
    for name in PLUGINS:
        numeric = next(s for s in pipeline.plugins.parameters(name) if "min" in s and s["max"] > s["min"])
        other = numeric["max"] if numeric["default"] != numeric["max"] else numeric["min"]
        plugin = pipeline.plugins._plugin(name)
        pipeline.plugins.reset(name)  # a previous test may have used it
        before = {n: p.raw_value for n, p in plugin.parameters.items()}
        response = post(client, chain=[{"plugin": name, "parameters": {numeric["name"]: other}}])
        assert response.status_code in (200, 400)
        pipeline.plugins.reset(name)
        assert {n: p.raw_value for n, p in plugin.parameters.items()} == before


@needs_vst
def test_every_plugin_makes_sound_alone(client):
    for name in PLUGINS:
        audio, _ = wav(post(client, chain=[{"plugin": name}]))
        assert np.isfinite(audio).all() and audio.ndim == 1
        assert rms(audio) > 0.05, f"{name} is silent"  # normalized speech is at 0.158


@pytest.mark.parametrize("name", DEFAULT_PRESETS)
def test_default_presets_work_with_the_installed_plugins(client, name):
    chain = DEFAULT_PRESETS[name]["chain"]
    missing = {link["plugin"] for link in chain} - set(PLUGINS)
    if missing:
        pytest.skip(f"{missing} not installed")
    audio, _ = wav(post(client, chain=chain))
    assert rms(audio) > 0.05


def test_default_presets_of_one_plugin_differ(client):
    chains = {}
    for name, preset in DEFAULT_PRESETS.items():
        plugins = [link["plugin"] for link in preset["chain"]]
        if len(plugins) == 1 and plugins[0] in PLUGINS:
            chains.setdefault(plugins[0], []).append(wav(post(client, chain=preset["chain"]))[0])
    for outputs in chains.values():
        for i, a in enumerate(outputs):
            for b in outputs[i + 1 :]:
                assert a.shape != b.shape or not np.allclose(a, b, atol=1e-3)


def test_chain_order_is_respected_and_repeats_rejected(client):
    # The built-in effects are always there, and a shift doesn't commute with a time-varying delay
    flanger = {"plugin": "RobotVoice Flanger", "parameters": {"frequency": 2.0}}
    shifter = {"plugin": "Frequency Shifter", "parameters": {"shift": 50.0}}
    a, _ = wav(post(client, chain=[flanger, shifter]))
    b, _ = wav(post(client, chain=[shifter, flanger]))
    assert a.shape != b.shape or not np.allclose(a, b, atol=1e-3)
    assert post(client, chain=[flanger, flanger]).status_code == 400


@needs_vst
@pytest.mark.parametrize("value", ["not a number", 1e12])
def test_invalid_parameter_values_are_rejected(client, value):
    name = next(n for n in PLUGINS if any("min" in s for s in pipeline.plugins.parameters(n)))
    parameter = next(s for s in pipeline.plugins.parameters(name) if "min" in s)["name"]
    assert post(client, chain=[{"plugin": name, "parameters": {parameter: value}}]).status_code == 400
    assert post(client, chain=[{"plugin": name, "parameters": {"nope": 1}}]).status_code == 400


@needs_vst
def test_string_booleans_are_parsed():
    for name in PLUGINS:
        boolean = next((p for p in pipeline.plugins.parameters(name) if p.get("type") == "bool"), None)
        if boolean:
            pipeline.plugins.reset(name)
            pipeline.plugins._configure(name, {boolean["name"]: "False"})
            assert not getattr(pipeline.plugins._plugin(name), boolean["name"])
            pipeline.plugins._configure(name, {boolean["name"]: "True"})
            assert getattr(pipeline.plugins._plugin(name), boolean["name"])
            pipeline.plugins.reset(name)
            return


@needs_vst
def test_silent_chain_is_reported(monkeypatch):
    class Muted:
        parameters = pipeline.plugins._plugin(PLUGINS[0]).parameters

        def __call__(self, audio, sr, reset):
            return audio * 0

    monkeypatch.setitem(pipeline.plugins._plugins, PLUGINS[0], Muted())
    signal = (0.2 * np.sin(2 * np.pi * 140 * np.arange(22050) / 22050)).astype(np.float32)
    with pytest.raises(RequestError, match="silence"):
        pipeline.plugins.process([{"plugin": PLUGINS[0]}], signal, 44100)


@pytest.mark.parametrize(
    "link",
    [
        "TAL-Vocoder-2",
        {"parameters": {}},
        {"plugin": "x", "typo": 1},
        {"plugin": "x", "mix": 1.5},
        {"plugin": "x", "mix": "half"},
        {"plugin": "x", "carrier": 60},
        {"plugin": "x", "carrier": {"amplitude": 0.2}},
        {"plugin": "x", "carrier": {"frequency": 0}},
        {"plugin": "x", "carrier": {"frequency": 60, "amplitude": 2}},
        {"plugin": "x", "carrier": {"frequency": 60, "shape": "saw"}},
    ],
)
def test_invalid_chain_steps_are_rejected(link):
    with pytest.raises(RequestError):
        pipeline.plugins.process([link], np.zeros(100, dtype=np.float32), 44100)


@needs_vst
def test_mix_zero_leaves_the_audio_untouched():
    audio = speech_like(44100)
    output, _ = pipeline.plugins.process([{"plugin": PLUGINS[0], "mix": 0.0}], audio, 44100)
    assert np.allclose(output[: len(audio)], audio, atol=1e-6)


def harmonicity(audio, sr, frequency):
    """Share of the energy (20 Hz to 4 kHz) on the harmonics of a frequency."""
    power = np.abs(np.fft.rfft(audio)) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    band = (freqs > 20) & (freqs < 4000)
    on = np.zeros_like(band)
    for k in range(1, int(4000 / frequency) + 1):
        on |= np.abs(freqs - k * frequency) <= 1.0
    return power[band & on].sum() / power[band].sum()


@pytest.mark.skipif("TAL-Vocoder-2" not in PLUGINS, reason="TAL-Vocoder-2 not installed")
@pytest.mark.parametrize("frequency", [60.0, 90.0])
def test_the_carrier_gives_its_pitch_to_the_vocoder(frequency):
    # Noise has no pitch: a periodic output can only come from the carrier
    sr = 44100
    time = np.arange(sr * 2) / sr
    noise = np.random.default_rng(0).standard_normal(len(time)) * 0.1 * (np.sin(2 * np.pi * 3 * time) > 0)
    noise = noise.astype(np.float32)
    chain = [{"plugin": "TAL-Vocoder-2", "carrier": {"frequency": frequency}, "parameters": {"harmonics": 1.0}}]
    output, _ = pipeline.plugins.process(chain, noise, sr)
    other = 90.0 if frequency == 60.0 else 60.0
    assert harmonicity(output, sr, frequency) > 2 * max(
        harmonicity(output, sr, other), harmonicity(noise, sr, frequency)
    )


def robotvoice_flanger(data, sr, frequency, depth, delay, dry=0.3, wet=0.7):
    """The flanger of RobotVoice as it was (effects/fx.py), its LFO computed at 44.1 kHz whatever the rate."""
    modwave = np.sin(2 * np.pi * frequency * np.arange(int(len(data) / sr * 44100)) / 44100) / 2 + 0.5
    modwave = modwave * depth * sr / 1000 + delay * sr / 1000
    out = data.copy()
    for i in range(len(data)):
        index = int(i - modwave[i])
        if 0 <= index < len(data):
            out[i] = out[i] * dry + out[index] * wet
    return out


@pytest.mark.parametrize("flanger_type", [1, 2, 3, 4, 5])
def test_flanger_presets_sound_like_robotvoice_at_its_rate(flanger_type):
    # RobotVoice's flanger types (update_parameters), as given to its flanger
    delay, depth, frequency = {1: (1, 10, 5), 2: (0, 50, 0), 3: (20, 20, 5), 4: (1, 10, 25), 5: (10, 0, 0)}[
        flanger_type
    ]
    step = DEFAULT_PRESETS[f"robotvoice_flanger_{flanger_type}"]["chain"][0]
    flanger = pipeline.plugins._plugin("RobotVoice Flanger")
    pipeline.plugins.reset("RobotVoice Flanger")
    pipeline.plugins._configure("RobotVoice Flanger", step["parameters"])

    sr = 22050
    audio = speech_like(sr, 0.5)
    ours = flanger(np.stack((audio, audio)), sr)[0]
    assert np.allclose(ours, robotvoice_flanger(audio, sr, frequency, depth, delay), atol=1e-6)
    pipeline.plugins.reset("RobotVoice Flanger")


def test_builtin_flanger_is_discovered_and_validated(client):
    parameters = {p["name"]: p for p in client.get("/api/v1/plugins/RobotVoice Flanger").json}
    assert set(parameters) == {"frequency", "depth", "delay", "dry", "wet"}
    assert parameters["depth"]["default"] == 10.0
    chain = [{"plugin": "RobotVoice Flanger", "parameters": {"depth": 1000}}]
    assert post(client, chain=chain).status_code == 400


def test_frequency_shifter_moves_every_frequency_by_the_same_amount():
    shifter = pipeline.plugins._plugin("Frequency Shifter")
    sr = 44100
    time = np.arange(sr) / sr
    tones = np.sin(2 * np.pi * 200 * time) + np.sin(2 * np.pi * 400 * time)
    pipeline.plugins._configure("Frequency Shifter", {"shift": 7.0})
    shifted = shifter(np.stack((tones, tones)).astype(np.float32), sr)[0]
    pipeline.plugins.reset("Frequency Shifter")
    spectrum = np.abs(np.fft.rfft(shifted))
    peaks = sorted(np.argsort(spectrum)[-2:])  # 1 Hz bins
    assert peaks == [207, 407], "harmonics should no longer be multiples of the pitch"


def test_plugins_are_only_loaded_when_used():
    host = PluginHost(INSTALLED, pipeline.config.get("plugin_defaults"))
    assert host.loaded() == []
    assert set(BUILTIN_EFFECTS) <= set(host.names())
    host.parameters("Frequency Shifter")
    assert host.loaded() == ["Frequency Shifter"]


@pytest.mark.skipif(not (INSTALLED / "lsp-plugins.vst3").exists(), reason="LSP not installed")
def test_every_plugin_of_a_bundle_is_available_without_configuration():
    host = PluginHost(INSTALLED / "lsp-plugins.vst3")
    assert len(host.names()) > 100 and "Parametric Equalizer x16 Stereo" in host.names()
    assert host.loaded() == []
    assert any(spec["name"] == "gain_0_db" for spec in host.parameters("Parametric Equalizer x16 Stereo"))
    assert host.loaded() == ["Parametric Equalizer x16 Stereo"]


@pytest.mark.skipif(not (INSTALLED / "TAL-Vocoder-2.vst3").exists(), reason="TAL-Vocoder-2 not installed")
def test_plugins_added_replaced_or_removed_while_running(tmp_path, client):
    import os
    import shutil

    host = PluginHost(tmp_path)
    assert host.names() == list(BUILTIN_EFFECTS)

    shutil.copytree(INSTALLED / "TAL-Vocoder-2.vst3", tmp_path / "TAL-Vocoder-2.vst3")
    assert "TAL-Vocoder-2" in host.names()  # added
    host.parameters("TAL-Vocoder-2")
    assert "TAL-Vocoder-2" in host.loaded()

    later = os.stat(tmp_path / "TAL-Vocoder-2.vst3").st_mtime + 10
    os.utime(tmp_path / "TAL-Vocoder-2.vst3", (later, later))
    assert "TAL-Vocoder-2" in host.names() and "TAL-Vocoder-2" not in host.loaded()  # replaced: reloaded when used
    host.parameters("TAL-Vocoder-2")

    shutil.rmtree(tmp_path / "TAL-Vocoder-2.vst3")
    assert "TAL-Vocoder-2" not in host.names() and "TAL-Vocoder-2" not in host.loaded()  # removed
    with pytest.raises(RequestError, match="Unknown plugin"):
        host.parameters("TAL-Vocoder-2")


def test_a_plugin_dropped_in_is_found_when_a_chain_asks_for_it(tmp_path):
    host = PluginHost(tmp_path, pipeline.config.get("plugin_defaults"))
    if not (INSTALLED / "TAL-Vocoder-2.vst3").exists():
        pytest.skip("TAL-Vocoder-2 not installed")
    import shutil

    shutil.copytree(INSTALLED / "TAL-Vocoder-2.vst3", tmp_path / "TAL-Vocoder-2.vst3")
    output, _ = host.process([{"plugin": "TAL-Vocoder-2"}], speech_like(44100), 44100)  # no scan asked before
    assert rms(output) > 0


@pytest.mark.skipif(not (INSTALLED / "lsp-plugins.vst3").exists(), reason="LSP not installed")
def test_mono_plugins_are_supported():
    host = PluginHost(INSTALLED / "lsp-plugins.vst3")
    audio = speech_like(44100)
    output, _ = host.process([{"plugin": "Compressor Mono"}], audio, 44100)
    assert rms(output) > 0
    with pytest.raises(RequestError, match="mono"):
        host.process([{"plugin": "Compressor Mono", "carrier": {"frequency": 60}}], audio, 44100)


# --- live processing ---


def stream_blocks(session, audio, size=1024):
    return np.concatenate([session.process(audio[i : i + size]) for i in range(0, len(audio), size)])


def dominant_frequency(audio, sr):
    spectrum = np.abs(np.fft.rfft(audio))
    return np.fft.rfftfreq(len(audio), 1 / sr)[np.argmax(spectrum)]


def test_live_session_applies_a_new_chain_from_the_next_block():
    sr = 48000
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    session = pipeline.live_session(sr)
    session.configure([{"plugin": "Frequency Shifter", "parameters": {"shift": 0.0}}])
    before = stream_blocks(session, tone)
    session.configure([{"plugin": "Frequency Shifter", "parameters": {"shift": 100.0}}])
    after = stream_blocks(session, tone)
    assert abs(dominant_frequency(before[sr // 4 :], sr) - 440) < 2
    assert abs(dominant_frequency(after[sr // 4 :], sr) - 540) < 2


def test_live_session_keeps_the_previous_chain_when_a_new_one_is_invalid():
    session = pipeline.live_session(48000)
    good = [{"plugin": "Frequency Shifter", "parameters": {"shift": 50.0}}]
    session.configure(good)
    for bad in ([{"plugin": "nope"}], [{"plugin": "Frequency Shifter", "parameters": {"shift": 9999}}], "chain"):
        with pytest.raises(RequestError):
            session.configure(bad)
    assert session._chain is good
    assert session._plugins["Frequency Shifter"].shift == 50.0


@pytest.mark.parametrize("sr", [8000, 22050, 400000])
def test_live_session_needs_a_processing_rate(sr):
    with pytest.raises(RequestError, match="sample rate"):
        pipeline.live_session(sr)


def test_live_blocks_are_bounded():
    session = pipeline.live_session(48000)
    with pytest.raises(RequestError):
        session.process(np.zeros(48001, dtype=np.float32))


def test_live_mix_waits_for_the_latency_of_the_plugin():
    # The streamed shifter is late by its latency: with no shift, mixing it with an aligned dry signal is the input,
    # only delayed; a dry signal not delayed would comb-filter it instead
    sr = 48000
    noise = (0.1 * np.random.default_rng(1).standard_normal(sr)).astype(np.float32)
    session = pipeline.live_session(sr)
    session.configure([{"plugin": "Frequency Shifter", "mix": 0.5, "parameters": {"shift": 0.0}}])
    output = stream_blocks(session, noise)
    latency = pipeline.plugins.instantiate("Frequency Shifter").reported_latency_samples
    assert np.allclose(output[sr // 2 :], noise[sr // 2 - latency : sr - latency], atol=2e-3)


def test_streamed_flanger_is_the_flanger_of_the_whole_sound():
    sr = 48000
    audio = speech_like(sr)
    chain = [{"plugin": "RobotVoice Flanger", "parameters": {"delay": 20.0, "depth": 20.0, "frequency": 2.5}}]
    session = pipeline.live_session(sr)
    session.configure(chain)
    streamed = stream_blocks(session, audio, 777)
    flanger = pipeline.plugins.instantiate("RobotVoice Flanger")
    pipeline.plugins.configure(flanger, "RobotVoice Flanger", chain[0]["parameters"])
    whole = flanger(np.stack((audio, audio)), sr, reset=True).mean(axis=0)
    assert np.allclose(streamed, np.clip(whole, -1, 1), atol=1e-6)


@pytest.mark.skipif("Auburn Sounds Graillon 3" not in PLUGINS, reason="Graillon not installed")
def test_live_pitch_shift_with_a_vst():
    sr = 48000
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(2 * sr) / sr)).astype(np.float32)
    session = pipeline.live_session(sr)
    session.configure(
        [{"plugin": "Auburn Sounds Graillon 3", "parameters": {"correction": False, "pitch_shift_st": -5}}]
    )
    output = stream_blocks(session, tone)
    assert abs(dominant_frequency(output[sr:], sr) - 220 * 2 ** (-5 / 12)) < 3


@pytest.fixture
def live_server():
    """The app served on a free port, for WebSocket clients (built-in effects only: VSTs need the main thread)."""
    import threading

    from werkzeug.serving import make_server

    from voicedesigner.server import app

    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.server_port}/api/v1/stream"
    server.shutdown()


def test_websocket_stream(live_server):
    import json as json_lib

    from simple_websocket import Client

    sr = 48000
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr)).astype(np.float32)
    ws = Client.connect(live_server)
    try:
        ws.send(tone[:1024].tobytes())
        assert "before the audio" in json_lib.loads(ws.receive(timeout=5))["error"]

        ws.send(
            json_lib.dumps(
                {"sample_rate": sr, "chain": [{"plugin": "Frequency Shifter", "parameters": {"shift": 100}}]}
            )
        )
        blocks = []
        for i in range(0, len(tone), 1024):
            ws.send(tone[i : i + 1024].tobytes())
            blocks.append(np.frombuffer(ws.receive(timeout=5), dtype="<f4"))
        assert [len(b) for b in blocks] == [len(tone[i : i + 1024]) for i in range(0, len(tone), 1024)]
        assert abs(dominant_frequency(np.concatenate(blocks)[sr // 8 :], sr) - 540) < 3

        ws.send(json_lib.dumps({"chain": [{"plugin": "nope"}]}))
        assert "Unknown plugin" in json_lib.loads(ws.receive(timeout=5))["error"]
        ws.send(b"abc")  # not a whole number of float32
        assert json_lib.loads(ws.receive(timeout=5))["error"]
        ws.send(tone[:1024].tobytes())  # still going, with the previous chain
        assert len(np.frombuffer(ws.receive(timeout=5), dtype="<f4")) == 1024
    finally:
        ws.close()
