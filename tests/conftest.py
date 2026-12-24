"""Settings for every test, made before the package is imported."""

import os

import pytest

# The viewer answers only to the names of this computer (see OriginGuardMiddleware),
# and Starlette's TestClient calls its server "testserver".
os.environ.setdefault("OCDKIT_VIEWER_ALLOWED_HOSTS", "testserver")


@pytest.fixture(scope="session", autouse=True)
def _own_state_dir(tmp_path_factory):
    """The viewer keeps edits and sessions on disk: not in the user's folder during tests."""
    os.environ["OCDKIT_VIEWER_STATE_DIR"] = str(tmp_path_factory.mktemp("viewer_state"))
