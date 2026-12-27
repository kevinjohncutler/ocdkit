"""
ocdkit.logging
==============

One look for the messages of every package that uses it: a dim time, the source in its own color, and the message.

::

    12:04:31  models        bact_phase_omni on Apple GPU
    12:04:33  io            warning  no labels for b.tif
    12:04:33  io            saved 2 masks in /data/run1

Only problems name their level. A message that repeats right away is counted instead of printed again. Colors are used
where they can be seen (a terminal or a notebook); a file or a pipe gets plain text.

Usage
-----
::

    from ocdkit.logging import get_logger, progress

    log = get_logger(__name__)                       # the color follows from the name
    log = get_logger(__name__, color="#5c9edc")      # or is chosen
    log.info("loaded %d items", n)

    for path in progress(paths, "segmenting"):       # one bar at a time, in the same look
        ...

A library that should not touch the log output of its program uses ``logging.getLogger`` and ``set_color`` instead.

``OCDKIT_LOG_LEVEL`` (or ``LOG_LEVEL``) sets the level, ``NO_COLOR`` and ``FORCE_COLOR`` do what they do everywhere.
"""

from __future__ import annotations

import atexit
import io
import logging
import os
import sys
import threading
import traceback
import zlib
from typing import Dict, Optional

# Rich is only loaded when the handler is first needed, which keeps the import fast.
_rich_handler: Optional[logging.Handler] = None

# Logger name -> hex color, from ``set_color`` and ``get_logger``.
_PALETTE: Dict[str, str] = {}

# For names without a color: medium tones that are readable on dark and on light backgrounds.
_AUTO_COLORS = ("#5c9edc", "#3fb37f", "#d98a3d", "#b07ce8", "#d9669b", "#2fa8b5", "#a3a03a", "#e0705f")

# Styles for the parts of a line, and for what Rich finds in a message: numbers and values stand out a little, and
# brackets, names, and paths stay as they are.
_THEME: Dict[str, str] = {
    "log.time": "bright_black", "log.repeat": "bright_black", "log.debug": "bright_black",
    "log.warning": "yellow", "log.error": "bold red", "log.critical": "bold reverse red",
    "repr.number": "cyan", "repr.number_complex": "cyan", "repr.bool_true": "green", "repr.bool_false": "red",
    "repr.none": "magenta", "repr.str": "green", "repr.url": "blue underline",
    **{f"repr.{k}": "none" for k in ("brace", "comma", "ellipsis", "tag_start", "tag_name", "tag_contents", "tag_end",
                                     "attrib_name", "attrib_equal", "attrib_value", "call", "path", "filename", "ipv4",
                                     "ipv6", "eui48", "eui64", "uuid", "indent", "error")},
}
_TAG_WIDTH = 12      # longer names push the message to the right
_REPEAT_S = 5        # the same message within this many seconds is counted, later it is printed again

# Logger names whose parts say nothing to a reader.
_TAGS = {"__main__": "main", "uvicorn": "server"}


def set_color(name: str, hex_color: str) -> None:
    """Register *hex_color* for logger *name* and everything below it, before or after ``get_logger``."""
    _PALETTE[name] = hex_color


def set_colors(mapping: Dict[str, str]) -> None:
    """Register colors from a ``{name: hex}`` dict."""
    _PALETTE.update(mapping)


def _tag(name: str) -> str:
    """The part of a logger name that says where a message is from: ``package.models.train`` -> ``models``."""
    parts = [p for p in name.replace(":", ".").split(".") if p]
    if parts and parts[0] in _TAGS:
        return _TAGS[parts[0]]
    return parts[1] if len(parts) > 1 else (parts or ["root"])[0]


def _color_for(name: str) -> str:
    """Color of the longest registered name that is *name* or a prefix of it, else one that follows from the tag."""
    keys = [k for k in _PALETTE if name == k or name.startswith((k + ".", k + ":"))]
    return _PALETTE[max(keys, key=len)] if keys else _AUTO_COLORS[zlib.crc32(_tag(name).encode()) % len(_AUTO_COLORS)]


# ---------------------------------------------------------------------------
# The handler
# ---------------------------------------------------------------------------

def _install_jupyter_css() -> None:
    """Remove the margin that browsers put around each message in a notebook (Rich writes one ``<pre>`` for each)."""
    try:
        from IPython import get_ipython
        if get_ipython() is None:
            return
        from IPython.display import display, HTML
    except ImportError:
        return

    display(HTML(
        "<style>"
        ".jp-RenderedHTML > pre[style*='line-height:normal'],"
        ".rendered_html > pre[style*='line-height:normal']"
        "{ margin: 0; }"
        "</style>"
    ))


def _writes_to_console(handler: logging.Handler) -> bool:
    """True for a stream or Rich handler that prints to stdout or stderr."""
    stream = getattr(handler, "stream", None) or getattr(getattr(handler, "console", None), "file", None)
    return stream is not None and stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__)


def _ensure_handler(level: str | int = "INFO") -> logging.Handler:
    """Install the handler on the root logger exactly once."""
    global _rich_handler

    if _rich_handler is not None:
        return _rich_handler

    from rich.console import Console
    from rich.highlighter import ReprHighlighter
    from rich.text import Text
    from rich.theme import Theme
    from rich.traceback import Traceback

    _install_jupyter_css()

    class _AnyTextConsole(Console):
        """Escape the characters that the output cannot encode.

        Rich keeps text that it could not write, and would fail on it again with
        every later message. It happens with file names that are not valid UTF-8,
        and with every traceback when Windows sends the output to a file.
        """

        def _render_buffer(self, buffer):
            text = super()._render_buffer(buffer)
            return text.encode(self.encoding, "backslashreplace").decode(self.encoding)

    class _LineHandler(logging.Handler):
        """Print each record as one line. The record itself stays as it is, for the other handlers."""

        def __init__(self, console):
            super().__init__()
            self.console = console
            self._highlight = ReprHighlighter()
            self._last, self._shown, self._repeats = None, 0.0, 0

        def emit(self, record):
            try:
                self._emit(record)
            except Exception:
                self.handleError(record)      # a log call must not raise

        def _emit(self, record):
            message = self.format(record) if self.formatter else record.getMessage()
            key = (record.name, record.levelno, message)
            if key == self._last and not record.exc_info and record.created - self._shown < _REPEAT_S:
                self._repeats += 1
                return
            self.flush_repeats()
            self._last, self._shown = key, record.created

            line = Text(f"{logging.Formatter().formatTime(record, '%H:%M:%S')}  ", "log.time")
            line.append(f"{_tag(record.name):<{_TAG_WIDTH}}  ", _color_for(record.name))
            indent = " " * len(line)
            if record.levelno >= logging.WARNING:
                line.append(f"{record.levelname.lower()}  ", f"log.{record.levelname.lower()}"
                            if record.levelname.lower() in ("warning", "error", "critical") else "log.error")
            message = message.strip("\n").replace("\n", "\n" + indent)
            line.append(Text(message, "log.debug") if record.levelno < logging.INFO else
                        self._highlight(Text(message, "default")))
            self._print(line)
            if record.exc_info and record.exc_info[0] is not None:
                self._print(Traceback.from_exception(*record.exc_info) if self.console.is_terminal or self.console.is_jupyter
                            else Text("".join(traceback.format_exception(*record.exc_info)).rstrip()))

        def flush_repeats(self):
            """Say how often the last message came again."""
            n, self._repeats = self._repeats, 0
            if n:
                self._print(Text(" " * (12 + _TAG_WIDTH) + f"{n} more time{'s' if n > 1 else ''}", "log.repeat"))

        def _print(self, what):
            # the terminal wraps long lines, so that a path can still be copied in one piece
            show = lambda: self.console.print(what, soft_wrap=isinstance(what, Text), highlight=False)  # noqa: E731
            bars = sys.modules.get("tqdm")
            if bars is None or not getattr(bars.tqdm, "_instances", None):
                show()
            else:                             # above a progress bar, not through it
                with bars.tqdm.external_write_mode(file=self.console.file):
                    show()

    console = _AnyTextConsole(theme=Theme(_THEME))
    _rich_handler = _LineHandler(console)
    atexit.register(_say_last_repeats, _rich_handler)

    root = logging.getLogger()
    if not isinstance(level, int):
        level = getattr(logging, str(level).upper(), logging.INFO)
    # WARNING is the level of a root logger that nobody has set. A lower one
    # was chosen by the application, whose log file may need it.
    if root.level >= logging.WARNING or level < root.level:
        root.setLevel(level)

    # Replace console handlers, so lines are not printed twice. Log files and
    # other handlers belong to the application and stay.
    for handler in [h for h in root.handlers if _writes_to_console(h)]:
        root.removeHandler(handler)
    root.addHandler(_rich_handler)

    return _rich_handler


def _say_last_repeats(handler) -> None:
    try:
        handler.flush_repeats()
    except Exception:       # the output can be closed at exit
        pass


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def silence(*names: str, level: int = logging.WARNING) -> None:
    """Show only messages of *level* and above from other packages, for example ``silence("OpenGL", "bfio")``."""
    for name in names:
        logging.getLogger(name).setLevel(level)


def get_logger(
    name: str | None = None,
    color: str | None = None,
) -> logging.Logger:
    """Return a :class:`logging.Logger`, and show the messages of this program in the shared look.

    Parameters
    ----------
    name : str
        Logger name, typically ``__name__``. Its second part is shown: ``package.models.train`` -> ``models``.
    color : str, optional
        Hex color (e.g. ``"#5c9edc"``) for this logger and those below it. Without one, the color follows from the name.
    """
    if color and name:
        set_color(name, color)

    level = os.environ.get("OCDKIT_LOG_LEVEL",
                           os.environ.get("LOG_LEVEL", "INFO"))
    _ensure_handler(level=level)

    return logging.getLogger(name or "ocdkit")


_bars = threading.local()


def progress(items=None, label: str = "", total: int | None = None, **kwargs):
    """A progress bar that lines up with the log messages (a ``tqdm`` object, with its arguments).

    A bar that starts inside another one stays hidden, and so does every bar when the output is not a terminal or a
    notebook. ``disable=False`` shows it anyway.
    """
    from tqdm.auto import tqdm

    class _Bar(tqdm):
        def close(self):
            if getattr(self, "_counted", False):
                self._counted = False
                _bars.open -= 1
            super().close()

    notebook = "notebook" in tqdm.__mro__[1].__module__
    stream = kwargs.get("file") or sys.stderr
    seen = notebook or getattr(stream, "isatty", lambda: False)()
    kwargs.setdefault("disable", getattr(_bars, "open", 0) > 0 or not seen)
    if notebook:
        kwargs.setdefault("desc", label)
    else:
        count = "{n_fmt}/{total_fmt}  {elapsed}<{remaining}" if total or hasattr(items, "__len__") else "{n_fmt}  {elapsed}"
        kwargs.setdefault("bar_format", " " * 10 + f"{label:<{_TAG_WIDTH}}  {{bar:24}}  {count}")
        kwargs.setdefault("ascii", " \u2501" if _shows_unicode(stream) else " -")
    kwargs.setdefault("colour", _AUTO_COLORS[0])
    kwargs.setdefault("leave", False)
    bar = _Bar(items, total=total, **kwargs)
    if not bar.disable:
        bar._counted = True
        _bars.open = getattr(_bars, "open", 0) + 1
    return bar


def _shows_unicode(stream) -> bool:
    try:
        "\u2501".encode(getattr(stream, "encoding", None) or "ascii")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


class TqdmToLogger(io.StringIO):
    """File-like object that sends the output of ``tqdm`` to a logger, for log files. :func:`progress` is for people.

    Usage::

        for item in tqdm(items, file=TqdmToLogger(get_logger(__name__))):
            ...
    """

    def __init__(self, logger: logging.Logger, level: int | None = None):
        super().__init__()
        self.logger = logger
        self.level = level or logging.INFO
        self._buf = ""

    def write(self, buf: str) -> int:
        self._buf = buf.strip("\r\n\t ")
        return len(buf)

    def flush(self) -> None:
        if self._buf:
            self.logger.log(self.level, self._buf)
            self._buf = ""
