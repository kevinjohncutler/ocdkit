"""Settings for every test."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _own_state_dir(tmp_path_factory):
    """The viewer keeps edits and sessions on disk: not in the user's folder during tests."""
    os.environ["OCDKIT_VIEWER_STATE_DIR"] = str(tmp_path_factory.mktemp("viewer_state"))
