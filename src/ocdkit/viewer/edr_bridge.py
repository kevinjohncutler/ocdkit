"""Feed the live macOS EDR (HDR) headroom into a native-webview page.

Browsers deliberately hide the display's HDR headroom from JavaScript (it leaks
viewing conditions — a fingerprinting vector). But a *native* host can read it:
on macOS, ``NSScreen.maximumExtendedDynamicRangeColorComponentValue`` is the
current headroom (a multiple of SDR white, 1.0 = SDR, brightness-dependent). A
pywebview / WKWebView app can read it via PyObjC and inject it into the page.

The shared ``plot/web/hdr_headroom.js`` (``HdrHeadroom``) consumes the injected
``window.__edrHeadroom``, so an HdrColormapRenderer then drives the colormap peak
to the real, live display headroom — never clipping, re-adapting as the user
changes screen brightness.

Usage with any pywebview window::

    import webview
    from ocdkit.viewer.edr_bridge import start_edr_pump
    win = webview.create_window("…", url)
    webview.start(lambda: start_edr_pump(win))

Generic and macOS-specific only in ``read_edr_headroom`` — on other platforms it
returns ``None`` and the page falls back to a fixed headroom.
"""
from __future__ import annotations

import threading
import time


# The last live (in-use) headroom seen, per process: the fallback while nothing
# on screen is using EDR (then the live value reads 1.0).
_last_live = None


def _headroom_from(scr):
    """``(headroom, potential, current)`` for one NSScreen.

    ``current`` (maximumExtendedDynamicRangeColorComponentValue) is what the
    display delivers right now: Apple's documented ceiling, above which content
    is clipped. It reads 1.0 until something on screen uses EDR, so a page that
    sized its output from it alone would render SDR and keep it at 1.0 (a
    deadlock). ``potential`` breaks that, but it is NOT brightness-dependent on
    every display: a Studio Display XDR reports a fixed 16.0 while delivering
    about 7x at moderate brightness and less at maximum, so rendering up to the
    potential clips everything above the live value. So: the live value whenever
    EDR is in use, else the last live value seen, else the potential (the first
    frame only; the page re-reads within a poll)."""
    global _last_live
    pot = float(scr.maximumPotentialExtendedDynamicRangeColorComponentValue())
    cur = float(scr.maximumExtendedDynamicRangeColorComponentValue())
    if cur > 1.001:
        _last_live = cur
        hr = cur
    else:
        hr = _last_live if _last_live else pot
    return min(hr, pot) if pot > 1.0 else hr, pot, cur


def read_edr_headroom():
    """EDR headroom of the main screen to render up to, as a multiple of SDR
    white, or ``None`` if unavailable (non-macOS, no PyObjC, or no EDR
    display). See :func:`_headroom_from` for which value and why."""
    try:
        from AppKit import NSScreen
    except Exception:
        return None
    try:
        scr = NSScreen.mainScreen()
        if scr is None:
            return None
        return _headroom_from(scr)[0]
    except Exception:
        return None


def read_edr_headroom_info():
    """``{"headroom", "current", "potential"}`` of the main screen (multiples of
    SDR white), or ``None`` if unavailable. ``headroom`` is the value to render
    up to (:func:`_headroom_from`); ``current`` is what is in use right now
    (1.0 while nothing shows EDR content); ``potential`` is the display's stated
    maximum. Works from a process with no window (e.g. the viewer server), so a
    browser on the same Mac can be told the real value that it is not allowed
    to read."""
    try:
        from AppKit import NSScreen
    except Exception:
        return None
    try:
        scr = NSScreen.mainScreen()
        if scr is None:
            return None
        hr, pot, cur = _headroom_from(scr)
        return {"headroom": hr, "potential": pot, "current": cur}
    except Exception:
        return None


def start_edr_pump(window, interval: float = 0.5, on_value=None):
    """Poll the EDR headroom and inject it into ``window`` as
    ``window.__edrHeadroom`` every ``interval`` seconds (only when it changes).

    ``window`` is a pywebview Window (anything with ``evaluate_js(str)``).
    ``on_value(hr)`` is an optional callback (e.g. to log). Returns the daemon
    thread. If the platform can't report a headroom the thread idles harmlessly
    and the page keeps its fallback.
    """
    def _run():
        last = None
        while True:
            hr = read_edr_headroom()
            if hr is not None and hr != last:
                try:
                    window.evaluate_js(f"window.__edrHeadroom = {hr};")
                except Exception:
                    pass
                if on_value is not None:
                    try:
                        on_value(hr)
                    except Exception:
                        pass
                last = hr
            time.sleep(interval)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t
