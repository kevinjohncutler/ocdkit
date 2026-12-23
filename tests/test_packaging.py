"""Every file of the package reaches a release, also when it is built without git.

setuptools_scm takes the file list from git. A build from a source archive has no git
data, so it only gets what the package data in pyproject.toml and MANIFEST.in name.
"""

import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "ocdkit"
NOT_SHIPPED = "src/ocdkit/viewer/web/icons/_unused/"   # spare icons, pruned in MANIFEST.in


@pytest.fixture(scope="module")
def data_files():
    """Tracked files of the package that are not Python, relative to the repository."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "src/ocdkit"], cwd=ROOT, check=True,
                                capture_output=True, text=True, encoding="utf-8").stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git cannot list the files: {exc}")
    names = [name for name in listed.split("\0") if name and not name.endswith(".py")]
    # a file that is deleted but not committed yet is still in the list
    names = [name for name in names if not name.startswith(NOT_SHIPPED) and (ROOT / name).exists()]
    assert names
    return names


def test_package_data_names_every_file(data_files):
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    named = set()
    for package, patterns in config["tool"]["setuptools"]["package-data"].items():
        folder = ROOT / "src" / Path(*package.split("."))
        for pattern in patterns:
            found = {path.relative_to(ROOT).as_posix() for path in folder.glob(pattern) if path.is_file()}
            assert found, f"{package}: {pattern} matches nothing"
            named |= found
    assert not [name for name in data_files if name not in named]


def test_manifest_names_every_file(data_files, monkeypatch):
    egg_info = pytest.importorskip("setuptools.command.egg_info")
    monkeypatch.chdir(ROOT)
    files = egg_info.FileList()
    files.findall = lambda directory=None: None
    files.allfiles = [str(Path(name)) for name in data_files]
    for line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            files.process_template_line(line)
    named = {Path(name).as_posix() for name in files.files}
    assert not [name for name in data_files if name not in named]
