import io
import os

import soundfile as sf
from flask import Blueprint, Flask, Response, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from voicedesigner import pipeline
from voicedesigner.errors import RequestError, SynthesisError

api = Blueprint("api", __name__, url_prefix="/api/v1")


@api.route("/")
def list_endpoints() -> Response:
    """The available endpoints."""
    return jsonify({rule.rule: app.view_functions[rule.endpoint].__doc__ for rule in app.url_map.iter_rules()})


@api.route("/engines")
def list_engines() -> Response:
    """The synthesis engines, with their voices and parameters."""
    return jsonify(
        default=pipeline.default_engine(),
        engines=[engine.describe(name) for name, engine in pipeline.engines.items()],
    )


@api.route("/plugins")
def list_plugins() -> Response:
    """The names of the available plugins, from the plugin folder as it is now. They are loaded when first used."""
    return jsonify(pipeline.plugins.names())


@api.route("/plugins/<name>")
def get_plugin(name: str) -> Response:
    """The discovered parameters of one plugin, loading it if needed."""
    return jsonify(pipeline.plugin_parameters(name))


@api.route("/presets")
def list_presets() -> Response:
    """The named chains accepted by the `preset` field of /synthesize."""
    return jsonify({name: {"name": name, **preset} for name, preset in pipeline.presets().items()})


@api.route("/synthesize", methods=["POST"])
def synthesize() -> Response:
    """Text to WAV. The JSON body needs `text`, and optionally: engine, voice, params, preset, chain."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise RequestError("The body of the request must be a JSON object")
    audio, sr = pipeline.synthesize(data.pop("text", ""), data)

    wav = io.BytesIO()
    sf.write(wav, audio, sr, format="WAV", subtype="PCM_16")
    wav.seek(0)
    return send_file(wav, mimetype="audio/wav", download_name="voice.wav")


app = Flask(__name__, static_folder=None)
app.json.sort_keys = False  # engines and presets are listed by the priority set in the configuration
app.register_blueprint(api)
# The client is served from elsewhere, so browsers need this to let it call the API
CORS(app, origins=os.environ.get("VOICEDESIGNER_CORS_ORIGINS", "*").split(","))


@app.errorhandler(RequestError)
def _bad_request(error: RequestError):
    return jsonify(error=str(error)), 400


@app.errorhandler(SynthesisError)
def _bad_gateway(error: SynthesisError):
    return jsonify(error=str(error)), 502


@app.errorhandler(HTTPException)
def _http_error(error: HTTPException):
    return jsonify(error=error.description), error.code


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, threaded=False)  # plugins need the main thread
