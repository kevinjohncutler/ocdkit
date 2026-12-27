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
from ocdkit.logging import get_logger, progress, set_color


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
    monkeypatch.setenv("FORCE_COLOR", "1")      # the output of a test is not a terminal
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
    logging.getLogger("demo.core").info("%s", message)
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
    red, green = "#ff0000", "#00ff00"
    for name, tag, color in (("app", "app", red), ("app.core", "core", red), ("app.io", "io", green),
                             ("app.io.tiff", "io", green), ("app.io:read", "io", green),
                             ("application", "application", handler_module._color_for("application"))):
        assert Style(color=color).render(f"{tag:<12}  ", color_system=system) in codes(name), name
    assert handler_module._color_for("application") not in (red, green)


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
    assert f"demo          {shown}" in lines
    assert f"ValueError: {shown}" in lines
    assert "next" in lines


def _plain(capsys):
    return re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out).splitlines()


def test_one_aligned_line_for_each_message(root, capsys):
    get_logger("package.models.train").info("loaded")
    get_logger("package.io").warning("no labels")
    lines = _plain(capsys)
    assert [line[8:] for line in lines] == ["  models        loaded", "  io            warning  no labels"]
    assert all(re.match(r"\d\d:\d\d:\d\d", line) for line in lines)


def test_more_lines_of_a_message_are_indented(root, capsys):
    get_logger("demo").info("first\nsecond")
    first, second = _plain(capsys)
    assert second == " " * first.index("first") + "second"


def test_a_long_line_is_not_broken(root, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    path = "/data/" + "folder/" * 30 + "masks.tif"
    get_logger("demo").info("saved %s", path)
    line, = _plain(capsys)
    assert line.endswith(path)


def test_repeats_are_counted(root, capsys):
    log = get_logger("demo")
    for _ in range(4):
        log.info("same")
    log.info("other")
    assert [line.split("  ", 1)[-1].strip() for line in _plain(capsys)] == ["demo          same", "3 more times", "demo          other"]


def test_a_repeat_after_a_while_is_printed(root, capsys, monkeypatch):
    monkeypatch.setattr(handler_module, "_REPEAT_S", 0)
    log = get_logger("demo")
    log.info("still waiting")
    log.info("still waiting")
    assert len(_plain(capsys)) == 2


def test_no_color_codes_outside_a_terminal(root, capsys, monkeypatch):
    monkeypatch.delenv("FORCE_COLOR")
    log = get_logger("demo", color="#ff0000")
    log.warning("5 cells")
    try:
        raise ValueError("bad")
    except ValueError:
        log.exception("failed")
    out = capsys.readouterr().out
    assert "\x1b" not in out and "ValueError: bad" in out


class _Terminal(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def test_progress_shows_one_bar_at_a_time():
    outer, inner = _Terminal(), _Terminal()
    for _ in progress(range(2), "images", file=outer, mininterval=0):
        assert list(progress(range(3), "tiles", file=inner, mininterval=0)) == [0, 1, 2]
    assert "images" in outer.getvalue() and "2/2" in outer.getvalue()
    assert inner.getvalue() == ""
    list(progress(range(3), "tiles", file=inner, mininterval=0))        # not inside another one
    assert "tiles" in inner.getvalue()


def test_progress_is_silent_in_a_file():
    out = io.StringIO()
    assert list(progress(range(3), "images", file=out)) == [0, 1, 2]
    assert out.getvalue() == ""
