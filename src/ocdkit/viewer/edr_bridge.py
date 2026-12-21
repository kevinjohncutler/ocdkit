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


# The headroom the page is rendering up to, per process (None: not settled yet,
# render up to the potential); since when the live value has been below it, and
# the live readings since then.
_last_live = None
_low_since = None
_low_readings: list = []
# How long the live value has to stay below what the page asks for, and stop
# rising, before the page follows it down.
LOWER_AFTER_S = 1.0
# A rise of more than this (3 %) within the last half of that time is a ramp.
_RISING = 1.03
# What to render up to when macOS reports the display's stated maximum (see
# _headroom_from): a value the panel was seen to deliver.
SAFE_CAP = 4.0


def _headroom_from(scr, now=None):
    """``(headroom, potential, current)`` for one NSScreen.

    ``current`` (maximumExtendedDynamicRangeColorComponentValue) is what the
    display delivers right now: Apple's documented ceiling, above which content
    is clipped. It reads 1.0 until something on screen uses EDR, so a page that
    sized its output from it alone would render SDR and keep it at 1.0 (a
    deadlock). ``potential`` breaks that, but it is NOT brightness-dependent on
    every display: a Studio Display XDR reports a fixed 16.0 while delivering
    about 7x at moderate brightness and less at maximum, so rendering up to the
    potential clips everything above the live value. So: the live value whenever
    EDR is in use, else the last live value seen, else the potential.

    The live value is also a feedback loop: macOS ramps it up over a fraction of
    a second when EDR content (re)appears (after a theme switch, for one), and
    it settles at what the content asks for, or at what the display can do if
    that is less. Following a mid-ramp reading down (say 1.3x) makes the page
    ask for 1.3x, and the display then stays there. So a higher live value is
    taken at once, and a lower one once it has stayed below what the page asks
    for for ``LOWER_AFTER_S`` and has stopped rising: a ramp keeps rising, a
    display's limit does not (it may jitter, so the highest reading of that
    time is taken). Requiring the readings to be equal never settled on an XDR,
    whose live value moves with the content, and the image stayed clipped."""
    global _last_live, _low_since, _low_readings
    now = time.monotonic() if now is None else now
    pot = float(scr.maximumPotentialExtendedDynamicRangeColorComponentValue())
    cur = float(scr.maximumExtendedDynamicRangeColorComponentValue())
    asked = _last_live if _last_live else pot
    if cur <= 1.001:
        _low_since, _low_readings = None, []     # nothing on screen uses EDR right now
    elif cur >= asked * 0.98:
        _last_live, _low_since, _low_readings = cur, None, []   # as high as asked, or higher
    else:
        if _low_since is None:
            _low_since, _low_readings = now, []
        _low_readings.append((now, cur))
        if now - _low_since >= LOWER_AFTER_S - 1e-9:
            half = now - LOWER_AFTER_S / 2
            older = [c for t, c in _low_readings if t <= half + 1e-9]
            newer = [c for t, c in _low_readings if t > half + 1e-9]
            rising = bool(older and newer) and max(newer) > max(older) * _RISING
            if not rising:
                recent = [c for t, c in _low_readings if now - t <= LOWER_AFTER_S + 1e-9]
                _last_live, _low_since, _low_readings = max(recent), None, []
    hr = _last_live if _last_live else pot
    if pot > 1.0:
        hr = min(hr, pot)
        # macOS reporting the stated maximum is not a measurement: a Studio
        # Display XDR at 37.5 % brightness reported 16x (live and potential)
        # while its panel stopped getting brighter at 4 to 5x (a patch test,
        # 2026-12-15), so an image rendered up to 16x clipped its top two
        # thirds. Then render up to SAFE_CAP instead.
        if hr >= pot * 0.98 and pot > SAFE_CAP:
            hr = SAFE_CAP
    return hr, pot, cur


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
    ``window.__edrHeadroom`` (when it changes, and every 2 s), polled every
    ``interval`` seconds.

    ``window`` is a pywebview Window (anything with ``evaluate_js(str)``).
    ``on_value(hr)`` is an optional callback (e.g. to log). Returns the daemon
    thread. If the platform can't report a headroom the thread idles harmlessly
    and the page keeps its fallback.
    """
    def _run():
        last, last_t = None, 0.0
        while True:
            hr = read_edr_headroom()
            # on a change, and every 2 s anyway: the page can be replaced (the
            # desktop window opens on a placeholder, a reload) and needs it again
            if hr is not None and (hr != last or time.monotonic() - last_t >= 2.0):
                last_t = time.monotonic()
                try:
                    # (__edrNative: the page then stops asking the server, whose
                    # process keeps its own reading history and could disagree)
                    window.evaluate_js(f"window.__edrHeadroom = {hr}; window.__edrNative = true;")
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
