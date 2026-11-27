# VoiceDesigner

A web client and an HTTP API to synthesize speech and process it through a chain of VST3 plugins. The parameters of
the plugins are discovered automatically, and synthesis engines can be added without changing the code.

Derived from [RobotVoice](https://github.com/polvanrijn/RobotVoice) by Pol van Rijn.

## Architecture

Two independent parts, which can run on different machines:

- **`client/`**: a web page, static files only (no Python, no build step).
- **The backend** (`src/`, Python): a REST API under `/api/v1`, which holds the engines and the VST plugins.

## Backend

The environment is managed by [uv](https://docs.astral.sh/uv/): `pyproject.toml` and `uv.lock` define it, and
Python 3.12 is selected by `.python-version`.

```sh
uv sync --extra dev
uv run gunicorn voicedesigner.server:app -k gevent --worker-tmp-dir /dev/shm --workers 2 -b 0.0.0.0:5001 -t 600
```

Use gevent workers (`-k gevent`), never `--threads`: VST plugins only work on the main thread of a process, and gevent
keeps everything on it while serving live streams concurrently. Each worker loads its own plugins.
Run the tests with `uv run pytest`.

**The API has no authentication.** Listening on `0.0.0.0` lets anyone who can reach the port use it, including the
paid engines you configured: keep it on a trusted network, or behind a reverse proxy which authenticates. Use
`-b 127.0.0.1:5001` if both parts are on the same machine.

## Client

Serve `client/` with any static web server (nginx, Caddy, GitHub Pages...), then set the address of the backend, as
seen from the browser: in `client/config.js` for all users, or in the "Backend URL" field of the page for one browser.

On the backend, set `VOICEDESIGNER_CORS_ORIGINS` to the address of the client, such as `http://client-host:8080`.
A client served over HTTPS can only call a backend served over HTTPS.

### Backend on a machine only reachable through ssh

Start the backend there (`-b 127.0.0.1:5001` is enough, as it is only reached through the tunnel), then on this machine:

```sh
scripts/tunnel.sh SERVER
```

`SERVER` is what you give to ssh (a host, `user@host`, or a `Host` of `~/.ssh/config`). The script forwards the backend
to `localhost:5001`, serves the client on http://localhost:8080 and stops both with Ctrl+C. `BACKEND_PORT`,
`LOCAL_PORT` and `CLIENT_PORT` change the ports.

## Live processing

The client's **Play live** sends its input to the backend as it plays, and plays it back processed, block by block
(about 20 ms each). Changing a preset or a parameter while it plays applies from the next block, without interrupting
the sound. The input can be:

- **Text**: synthesized first, unprocessed, then streamed;
- **Microphone**: needs the client served from `localhost` or over HTTPS, and headphones (speakers would feed back);
- **Audio file**: WAV, FLAC, OGG or MP3, as the browser decodes them.

When it stops, what was heard becomes a take, to replay or save. **Generate** still renders a whole text at once:
normalised, with the full reverb tails. Live, the level isn't normalised (it can't be, the sound isn't known in
advance), and latency adds up: the network, about 0.1 s of buffering, and the latency of the plugins (Graillon and Lens
report 20-60 ms).

Live streams are WebSockets on `/api/v1/stream`: send `{"sample_rate": Hz, "chain": [...]}`, then mono 32-bit float
blocks, each answered by the processed block; send `{"chain": [...]}` again at any time. Each stream has its own plugin
instances.

### Things to know

- **Server:** gunicorn must run with gevent workers (`-k gevent`), never with `--threads`: VST plugins only work on the
  main thread of a process. Each worker loads its own plugins.
- **Level:** the live output isn't normalised as Generate's is, since the sound isn't known in advance: set the volume
  on your side.
- **Latency** adds up: the network, about 0.1 s of buffering in the client, and the latency of the plugins (Graillon
  about 22 ms, Lens about 54 ms at 48 kHz). The dry part of a step with a `mix` is delayed by the plugin's latency, so
  that they stay aligned.
- **What applies live:** the chain (presets, plugins, their parameters, `mix`, carriers). The engine, the voice and
  their parameters don't: a text is synthesised once, when it starts playing.
- **Errors:** an invalid change is refused and the stream goes on with the previous chain; the client shows the error.
- **Microphone:** browsers only allow it on pages served from `localhost` or over HTTPS (`scripts/tunnel.sh` serves the
  client on `localhost`). Use headphones: speakers would feed the processed voice back into the microphone.
- **Tails:** after a text or a file, the stream goes on for 3 s, for reverb and delay tails; longer tails are cut.
- **Built-in effects live:** the flanger gives the same result as on the whole sound. The frequency shifter uses a filter
  when streaming: it delays the sound by 256 samples, and is accurate above about 100 Hz.
- **Security:** like the rest of the API, the stream has no authentication. Keep the backend on a trusted network or
  behind the SSH tunnel. When `VOICEDESIGNER_CORS_ORIGINS` is set, the stream also refuses other origins (browsers
  don't apply CORS to WebSockets, so the backend checks it).
- **Tunnel:** `scripts/tunnel.sh` asks for any ssh password or passphrase before going to the background. If the backend
  restricts `VOICEDESIGNER_CORS_ORIGINS`, it must allow the client's address (`http://localhost:8080` by default).
- **After updating the client,** browsers may keep the old page in cache: reload it without the cache (Ctrl+Shift+R).

## With Docker

Runs both parts, the client on http://localhost:8080 and the backend on port 5001. The backend comes with espeak-ng and
the TAL vocoder plugin:

```sh
docker compose up -d --build
```

To only run one of them on a machine, name it: `docker compose up -d --build backend`.

### What needs to be installed separately

- **An engine.** The default ones are a VITS server listening on `localhost:5000` (not part of this repository, it
  receives `POST /synth {"text": ...}` and answers a WAV; `VITS_URL` changes its address), and
  [espeak-ng](https://github.com/espeak-ng/espeak-ng) if the program is installed.
- **VST3 plugins,** in `VSTs/` (or `VOICEDESIGNER_VST_DIR`). `scripts/install_plugins.sh` downloads the free ones the
  presets use: [LSP](https://lsp-plug.in), [Dragonfly Reverb](https://michaelwillis.github.io/dragonfly-reverb/) and
  [TAL-Vocoder-2](https://tal-software.com/products/tal-vocoder). The Auburn Sounds plugins (Graillon 3, Lens, Selene)
  have free editions to download from [their site](https://www.auburnsounds.com). Presets whose plugins are missing are
  hidden. The Docker image only includes TAL-Vocoder-2.

| Variable | Default | |
|---|---|---|
| `VOICEDESIGNER_CONFIG` | `src/voicedesigner/default_config.toml` | Engines and presets |
| `VOICEDESIGNER_VST_DIR` | `./VSTs` | Folder of `.vst3` plugins |
| `VOICEDESIGNER_CORS_ORIGINS` | `*` | Comma-separated addresses of the clients allowed to call the API from a browser |
| `VITS_URL` | `http://localhost:5000/synth` | Used by the default configuration |

## Levels of control

There is only one request: every field is optional, so a level is just how many fields you use. In the client,
switch with the buttons or the keys `1` `2` `3`. All the levels edit the same settings, so nothing is lost by
switching, and the level is part of the URL (`/#expert`).

| Level | Client | Request to `POST /api/v1/synthesize` |
|---|---|---|
| Simple | Pick a preset | `{"text": "Hello", "preset": "hall"}` |
| Guided | Engine, voice, chain order, and the main parameters of each plugin | `{"text": "Hello", "voice": "en-gb", "chain": [{"plugin": "TAL-Vocoder-2"}]}` |
| Expert | All the discovered parameters, and the equivalent `curl` | `{"text": "Hello", "chain": [{"plugin": "TAL-Vocoder-2", "parameters": {"harmonics": 0.5}}]}` |

Discovery doesn't tell which parameters matter most, so Guided shows the choices and the first numeric parameters of
each plugin. Parameters reaching -inf are exposed from -96: this value stands for -inf. The factory presets of the
plugins (`preset`, `program`) are not exposed, as they are unreliable through this host: a chain is described by
explicit parameters instead.

Chains run at 44.1 kHz or more, whatever the engine produces, as some plugins silently stop working at low rates (Selene
at 22 kHz only outputs its input). The answer is at this rate, and is longer than the speech by the tail of the effects.

## REST API

All under `/api/v1`. Errors are `{"error": ...}`: 400 for an invalid request, 502 if the engine fails.

| Endpoint | |
|---|---|
| `POST /synthesize` | Takes a JSON body, answers a WAV |
| `GET /plugins` | The names of the available plugins, from the plugin folder as it is now |
| `GET /plugins/<name>` | The discovered parameters of one plugin, which is loaded if it wasn't |
| `GET /engines` | Engines with availability, voices and parameters |
| `GET /presets` | Named chains whose plugins are all installed |
| `GET /` | This list |
| `/stream` (WebSocket) | Live processing, see [Live processing](#live-processing) |

```sh
curl -X POST http://host:5001/api/v1/synthesize -H 'Content-Type: application/json' \
  -d '{"text": "Hello", "preset": "hall"}' -o voice.wav
```

A step of a chain is `{"plugin": name, "parameters": {...}}`, and can also set:

- `mix`: from 0 to 1, the share of the output of the step against its input (1 by default).
- `carrier`: `{"frequency": Hz, "amplitude": 0 to 1}`, a square wave which replaces the left input of the plugin, the
  carrier input of a vocoder such as TAL-Vocoder-2 (amplitude 0.2 by default).

Settings only apply to the request which holds them: plugins go back to their initial state for each request.

The `robotvoice_flanger_1` to `5` and `robotvoice_vocoder_1` to `5` presets are the flanger and vocoder types of
[RobotVoice](https://github.com/polvanrijn/RobotVoice) (its `update_parameters`), each mixed at the strongest level
its sliders allowed: 0.78 for the flanger, 0.35 for the vocoder. The vocoders are its TAL vocoder settings on a 10, 30,
60, 90 or 120 Hz carrier. Its flanger isn't a VST: it is built in, as the `RobotVoice Flanger` plugin, which can be
chained and edited like the others. To combine a flanger type with a vocoder type, as RobotVoice did, chain the two
steps (flanger first).

## Add a plugin

Drop a `.vst3` in `VSTs/` (or `VOICEDESIGNER_VST_DIR`): it appears in the API at once, and in the client after pressing
"Connect" again, with all its parameters and without configuration or restart. Removing a bundle removes its plugins,
and replacing one reloads them.

Plugins are only loaded when first used (by a chain, or when the client shows their parameters), as some take a second:
every plugin of a bundle holding many, such as LSP's 198, is available without slowing the startup down. Mono plugins
(LSP's "... Mono") are supported, without a carrier.

Plugins whose parameters are generic slots, renamed by the effect chosen in them (Surge XT Effects, Airwindows
Consolidated), can't be driven this way.

Two effects are built in: `RobotVoice Flanger` and `Frequency Shifter`, which moves every frequency by the same number
of hertz, so that harmonics are no longer multiples of the pitch. To name a chain, add it to the presets of the configuration:

```toml
[presets.compressed_room]
label = "Compressed, small room"
description = "Compression into a short reverb"
chain = [
  { plugin = "Auburn Sounds Lens", parameters = { comp_thr_db = -30.0, comp_ratio = 3.0, makeup_db = 6.0 } },
  { plugin = "Auburn Sounds Selene", parameters = { dry_db = 0.0, reverb_db = -14.0, size = 50.0, decay = 40.0 } },
]
```

## Add a synthesis engine

Engines are declared in the configuration. Copy
[default_config.toml](src/voicedesigner/default_config.toml) and point `VOICEDESIGNER_CONFIG` to the copy.

**Behind a REST API, no code needed.** `{text}`, `{voice}` and the declared parameters can be used in `url` and
`body`. Any answer with an `audio/*` type readable by libsndfile works (WAV, FLAC, OGG, MP3):

```toml
[engines.openai]
label = "OpenAI"
type = "rest"
url = "https://api.openai.com/v1/audio/speech"
headers = { Authorization = "Bearer ${OPENAI_API_KEY}" }   # skipped if the variable is not set
body = { model = "tts-1", input = "{text}", voice = "{voice}", speed = "{speed}", response_format = "wav" }
voices = ["alloy", "echo", "fable", "nova", "onyx", "shimmer"]
parameters = [{ name = "speed", label = "Speed", min = 0.25, max = 4, step = 0.05, default = 1 }]
```

**In Python,** subclass `Synthesizer` in any importable module:

```python
from voicedesigner.synthesizer.base import Synthesizer

class MyEngine(Synthesizer):
    def __init__(self, checkpoint, **kwargs):
        super().__init__(**kwargs)
        self.model = load(checkpoint)

    def synth(self, text, voice=None, **params):
        return self.model(text), 24000  # any dtype and channel layout
```

```toml
[engines.mine]
label = "My engine"
type = "my_package.my_module:MyEngine"
checkpoint = "model.pth"   # given to the constructor
```

In both cases the voices and parameters appear in the client and are validated by the API, without other changes.

## Scraping for robots

The scripts of the original project, including its robot voice effects, are in `to_sort/`. Install their dependencies with `uv sync --extra scrape`.

To create a json with all meta information from the robots listed at https://robots.ieee.org/robots/, run:

```sh
uv run python to_sort/scrape_ieee.py
```

To select the images for the robots, run the following script:

```sh
mkdir images
uv run python to_sort/select_robots.py
```

An array with images will pop up. Either specify the image index (starts at 1!) or reject the image by entering `n`.
