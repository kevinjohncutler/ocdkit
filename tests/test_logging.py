"""The shared console handler leaves messages, records, and other handlers alone."""
import io
import logging
import re
import sys

import pytest
from rich.console import COLOR_SYSTEMS
from rich.logging import RichHandler
from rich.style import Style

import ocdkit.logging.handler as handler_module
from ocdkit.logging import get_logger, set_color


class _Keep(logging.Handler):
    """A handler of the application that stores what it receives."""

    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))


@pytest.fixture
def root(monkeypatch):
    """The root logger as in a new process, with the module state reset."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    root.handlers[:] = []
    root.setLevel(logging.WARNING)
    monkeypatch.setattr(handler_module, "_rich_handler", None)
    monkeypatch.setattr(handler_module, "_PALETTE", {})
    monkeypatch.delenv("OCDKIT_LOG_LEVEL", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setenv("COLUMNS", "200")        # wide enough that no line wraps
    for cached in (Style.parse, Style._add):    # a style keeps the codes of the console that used it first
        cached.cache_clear()
    yield root
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.parametrize("message", [
    "wrote [/data/out.tif]", "crop [channel] shape [3, 4]", "[red]not a color[/red]", "tail \\[x]",
])
def test_brackets_reach_the_console(root, capsys, message):
    log = get_logger("demo", color="#ff0000")
    log.info(message)
    log.info("%s", message)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert plain.count(message) == 2


def test_other_handlers_get_the_plain_record(root, capsys):
    log = get_logger("demo", color="#ff0000")
    keep = _Keep()
    root.addHandler(keep)
    log.info("saved %d cells", 5)
    assert keep.lines == ["saved 5 cells"]


def test_log_file_of_the_application_keeps_working(root, capsys, tmp_path):
    path = tmp_path / "app.log"
    file_handler = logging.FileHandler(path, encoding="utf-8")
    root.addHandler(file_handler)
    try:
        logging.warning("before")
        get_logger("demo").info("after")
    finally:
        file_handler.close()
    assert path.read_text(encoding="utf-8").split() == ["before", "after"]


def test_console_handlers_are_replaced_and_others_stay(root, capsys):
    memory = logging.StreamHandler(io.StringIO())
    keep = _Keep()
    root.handlers[:] = []                       # pytest adds its own for each test
    for handler in (logging.StreamHandler(), logging.StreamHandler(sys.stdout), RichHandler(), memory, keep):
        root.addHandler(handler)
    get_logger("demo").info("once")
    assert root.handlers == [memory, keep, handler_module._rich_handler]
    captured = capsys.readouterr()
    assert (captured.out + captured.err).count("once") == 1


@pytest.mark.parametrize("before, env, after", [
    (logging.WARNING, None, logging.INFO),        # the default of a new process
    (logging.WARNING, "ERROR", logging.ERROR),
    (logging.DEBUG, None, logging.DEBUG),
    (logging.ERROR, None, logging.INFO),
])
def test_root_level(root, capsys, monkeypatch, before, env, after):
    root.setLevel(before)
    if env:
        monkeypatch.setenv("OCDKIT_LOG_LEVEL", env)
    get_logger("demo")
    assert root.level == after


def test_color_follows_the_longest_matching_name(root, capsys):
    get_logger("app", color="#ff0000")
    set_color("app.io", "#00ff00")

    def codes(name):
        logging.getLogger(name).info("text")
        return capsys.readouterr().out

    # On Windows, Rich asks the console of the process what it can show, not the
    # environment: without a console, as in a build job, it has the 16 basic colors.
    system = COLOR_SYSTEMS[handler_module._rich_handler.console.color_system]
    red, green, default = (Style(color=color).render("text", color_system=system)
                           for color in ("#ff0000", "#00ff00", "#cccccc"))
    assert len({red, green, default, "text"}) == 4
    for name, shown in (("app", red), ("app.core", red), ("app.io", green),
                        ("app.io.tiff", green), ("app.io:read", green), ("application", default)):
        assert shown in codes(name), name


def test_bad_arguments_do_not_raise_in_the_caller(root, capsys):
    root.handlers[:] = []                       # the handler of pytest raises on purpose
    get_logger("demo").info("%d cells", "five")
    assert "five" in capsys.readouterr().err


@pytest.mark.parametrize("encoding, message, shown", [
    ("cp1252", "mask \u2192 file", "mask \\u2192 file"),
    ("utf-8", "read a\udce9.tif", "read a\\udce9.tif"),     # a file name that is not valid UTF-8
])
def test_characters_the_console_cannot_encode(root, monkeypatch, encoding, message, shown):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding))
    log = get_logger("demo")
    log.info(message)
    try:
        raise ValueError(message)
    except ValueError:
        log.exception("failed")
    log.info("next")
    sys.stdout.flush()
    lines = re.sub(r"\x1b\[[0-9;]*m", "", raw.getvalue().decode(encoding))
    assert f"INFO     {shown}" in lines
    assert f"ValueError: {shown}" in lines
    assert "next" in lines
