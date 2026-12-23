"""What README.md promises exists: extras, modules, names, imports, and commands."""

import ast
import importlib
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
if not README.exists() or not (ROOT / "pyproject.toml").exists():
    pytest.skip("runs from a source checkout", allow_module_level=True)

TEXT = README.read_text(encoding="utf-8")
EXTRAS = set(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
             ["project"]["optional-dependencies"])
MODULE_ROWS = re.findall(r"^\| `(ocdkit[\w.]*)` \| (.*) \|$", TEXT, re.M)


def _blocks(language):
    return re.findall(rf"^```{language}\n(.*?)^```", TEXT, re.M | re.S)


def _commands(program):
    lines = "\n".join(_blocks("bash")).splitlines()
    argvs = [shlex.split(line, comments=True) for line in lines]
    return [argv[1:] for argv in argvs if argv and argv[0] == program]


def test_extras_match_pyproject():
    named = {name.strip() for group in re.findall(r"ocdkit\[([\w, ]+)\]", TEXT)
             for name in group.split(",")}
    assert named == EXTRAS


def test_module_table_was_found():
    assert len(MODULE_ROWS) >= 6


@pytest.mark.parametrize("module, description", MODULE_ROWS, ids=[row[0] for row in MODULE_ROWS])
def test_module_row(module, description):
    # none of the listed modules needs an extra just to be imported
    imported = importlib.import_module(module)
    names = re.findall(r"`(\w+)`", description)
    assert names
    missing = [name for name in names if not hasattr(imported, name)]
    assert not missing


def test_python_blocks_import():
    blocks = _blocks("python")
    assert blocks
    for block in blocks:
        imports = [node for node in ast.parse(block).body
                   if isinstance(node, (ast.Import, ast.ImportFrom))]
        exec(compile(ast.Module(imports, []), str(README), "exec"), {})


def test_commands_parse():
    from ocdkit.cli.main import build_parser
    from ocdkit.viewer.cli import parse_args

    viewer, tools = _commands("ocdkit-viewer"), _commands("ocdkit")
    assert viewer and tools
    for argv in viewer:
        parse_args(argv)
    for argv in tools:
        build_parser().parse_args(argv)


@pytest.mark.parametrize("page", ["README.md", "docs/plugin-authoring.md"])
def test_links_and_modules_exist(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    # README.md is also the PyPI page, where a relative link leads nowhere
    linked = re.findall(r"github\.com/kevinjohncutler/ocdkit/blob/main/([\w./-]+)", text)
    assert not [path for path in linked if not (ROOT / path).exists()]
    package = ROOT / "src" / "ocdkit"
    subpackages = set(re.findall(r"\bocdkit\.([a-z]\w*)", text)) - {"plugins"}  # entry-point group
    assert not [name for name in subpackages
                if not (package / name).is_dir() and not (package / f"{name}.py").exists()]


def test_quick_start_runs_without_extras():
    """``pip install ocdkit`` alone has no web server and no WebGPU package."""
    blocked = "import sys\nfor name in ('fastapi', 'uvicorn', 'wgpu'): sys.modules[name] = None\n"
    run = subprocess.run([sys.executable, "-c", blocked + "\n".join(_blocks("python"))],
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
