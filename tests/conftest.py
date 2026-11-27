import os
from pathlib import Path

import pytest

os.environ["VOICEDESIGNER_CONFIG"] = str(Path(__file__).with_name("config.toml"))
# Real plugins if they are installed: tests needing them are skipped otherwise
os.environ.setdefault("VOICEDESIGNER_VST_DIR", str(Path(__file__).parents[1] / "VSTs"))


@pytest.fixture
def client():
    from voicedesigner.server import app

    return app.test_client()
