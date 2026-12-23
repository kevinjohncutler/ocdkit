"""Run the Node tests of the viewer's JavaScript, ``tests/js/*.test.mjs``."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

FILES = sorted((Path(__file__).parent / "js").glob("*.test.mjs"))
if not (Path(__file__).resolve().parents[1] / "src" / "ocdkit").is_dir():
    pytest.skip("the Node tests load the scripts from src/", allow_module_level=True)


def test_files_were_found():
    assert FILES


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_js(path):
    node = shutil.which("node")
    if node is None:
        # a build machine without node must not pass quietly
        (pytest.fail if os.environ.get("CI") else pytest.skip)("node is not installed")
    run = subprocess.run([node, str(path)], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=60)
    assert run.returncode == 0, f"\n{run.stdout}\n{run.stderr}"
