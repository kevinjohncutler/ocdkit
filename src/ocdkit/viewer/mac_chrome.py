"""Native macOS window chrome for the desktop viewer.

The page draws its own title bar: a translucent pill (``.window-bar``) in the
top-left corner, styled like the panels. This module makes the native window
match it:

* the title bar becomes transparent and the page extends under it;
* the traffic lights move into the pill, and stay there when AppKit lays the
  title bar out again (on resize, leaving full screen);
* a transparent native view over the pill lets it drag the window, and a
  double-click on it zooms or minimizes, following the system setting;
* WebKit's system appearance is switched on, which enables the
  ``-apple-visual-effect`` CSS property, so the panels can use the system's
  Liquid Glass material (``-apple-system-glass-material``) instead of a CSS blur;
* the window's appearance follows the page's theme, because the glass (and the
  traffic lights) follow the window's appearance, not the page's CSS: a light
  page over dark glass would otherwise read as muddy gray.

The page reports where it drew the pill through ``TitlebarBridge`` (the window's
JavaScript API), so CSS stays the one place that sets the pill's geometry.
Everything here is best effort: on any failure the window keeps the standard
title bar and the page does not draw the pill.
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any, Callable, Optional

# The pill's geometry before the page reports it (it matches layout.css:
# the panels' 20 px inset and the 36 px pane icon size).
_DEFAULT_BAR = (20.0, 20.0, 220.0, 36.0)  # left, top, width, height (CSS px)

_state: dict[str, Any] = {}


def supported() -> bool:
    """Whether the native chrome can be installed (macOS with PyObjC)."""
    if sys.platform != "darwin":
        return False
    try:
        import AppKit  # noqa: F401
        import WebKit  # noqa: F401
    except ImportError:
        return False
    return True


class TitlebarBridge:
    """The JavaScript API of the desktop window (``window.pywebview.api``)."""

    def set_window_bar_rect(self, left, top, width, height):
        """The page reports where it drew the title bar pill (CSS px)."""
        try:
            rect = tuple(float(v) for v in (left, top, width, height))
        except (TypeError, ValueError):
            return False
        if rect[2] <= 0 or rect[3] <= 0:
            return False
        _state["bar"] = rect
        _call_on_main(_relayout)
        return True

    def set_appearance(self, theme, fade=False):
        """The page's theme: 'light', 'dark', or '' to follow the system.

        Returns once the window has its new appearance (so the page can switch
        its own colors and rebuild the glass right after, in one frame). With
        ``fade``, the window crossfades from how it looks now to the new look,
        which hides the frames in between."""
        theme = theme if theme in ("light", "dark") else None
        done = threading.Event()

        def run():
            try:
                _set_appearance(theme, fade=bool(fade))
            finally:
                done.set()

        _call_on_main(run)
        done.wait(1.0)
        return True


def install(window) -> bool:
    """Set up the window chrome. Call from ``window.events.before_show``.

    pywebview runs that event on the main thread, after it creates the web view
    and before it loads the first page, which is when the WebKit preference has
    to be set for the page's CSS to see it.
    """
    if not supported():
        return False
    try:
        return _install(window)
    except Exception as exc:  # keep the standard title bar
        logging.getLogger("ocdkit.viewer").warning("native title bar not installed: %s", exc)
        return False


def _install(window) -> bool:
    import AppKit

    win = window.native
    webview = _find_webview(window)
    if win is None or webview is None:
        return False

    # WebKit's system appearance enables -apple-visual-effect (Liquid Glass).
    prefs = webview.configuration().preferences()
    if prefs.respondsToSelector_(b"_setUseSystemAppearance:"):
        prefs._setUseSystemAppearance_(True)

    buttons = [win.standardWindowButton_(k) for k in (
        AppKit.NSWindowCloseButton,
        AppKit.NSWindowMiniaturizeButton,
        AppKit.NSWindowZoomButton,
    )]
    if any(b is None for b in buttons):
        return False

    win.setStyleMask_(win.styleMask() | AppKit.NSWindowStyleMaskFullSizeContentView)
    win.setTitlebarAppearsTransparent_(True)
    win.setTitleVisibility_(AppKit.NSWindowTitleHidden)
    # pywebview paints the title bar with the window background color; clear it
    titlebar_container = buttons[0].superview().superview()
    if titlebar_container is not None and titlebar_container.respondsToSelector_(b"setBackgroundColor:"):
        titlebar_container.setBackgroundColor_(AppKit.NSColor.clearColor())

    # the native spacing of the traffic lights, kept when they move
    pitch = buttons[1].frame().origin.x - buttons[0].frame().origin.x

    strip = _drag_strip_class().alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 0, 0))
    webview.addSubview_positioned_relativeTo_(strip, AppKit.NSWindowAbove, None)

    _state.update(window=win, webview=webview, buttons=buttons, pitch=pitch,
                  strip=strip, bar=_DEFAULT_BAR, fullscreen=False, observers=[])

    center = AppKit.NSNotificationCenter.defaultCenter()

    def observe(name, handler):
        token = center.addObserverForName_object_queue_usingBlock_(
            name, win, None, lambda _note: handler())
        _state["observers"].append(token)

    def entering_fullscreen():
        _state["fullscreen"] = True
        strip.setHidden_(True)
        _set_page_flag("fullscreen", True)

    def left_fullscreen():
        _state["fullscreen"] = False
        strip.setHidden_(False)
        _set_page_flag("fullscreen", False)
        _relayout()

    observe(AppKit.NSWindowDidResizeNotification, _relayout)
    observe(AppKit.NSWindowDidEndLiveResizeNotification, _relayout)
    observe(AppKit.NSWindowWillEnterFullScreenNotification, entering_fullscreen)
    observe(AppKit.NSWindowDidExitFullScreenNotification, left_fullscreen)
    _relayout()
    return True


def _find_webview(window):
    """The window's WKWebView. (pywebview makes it the window's content view only
    once the first page has loaded, after ``before_show``.)"""
    try:
        from webview.platforms.cocoa import BrowserView
        instance = BrowserView.instances.get(window.uid)
        if instance is not None and getattr(instance, "webview", None) is not None:
            return instance.webview
    except Exception:
        pass
    view = window.native.contentView() if window.native is not None else None
    return view if view is not None and hasattr(view, "configuration") else None


def _relayout() -> None:
    """Put the traffic lights and the drag strip where the page drew the pill."""
    win = _state.get("window")
    if win is None or _state.get("fullscreen"):
        return
    import AppKit

    left, top, width, height = _state["bar"]
    buttons = _state["buttons"]
    close = buttons[0]
    size = close.frame().size
    pad = (height - size.height) / 2.0          # the same space above, below, and before them
    win_h = win.frame().size.height

    # The title bar's container clips the buttons: make it reach the pill's bottom.
    titlebar_view = close.superview()
    container = titlebar_view.superview()
    needed = top + height
    frame = container.frame()
    if abs(frame.size.height - needed) > 0.5:
        frame.size.height = needed
        frame.origin.y = win_h - needed
        container.setFrame_(frame)
        titlebar_view.setFrame_(container.bounds())

    for i, button in enumerate(buttons):
        x = left + pad + i * _state["pitch"]
        y_top = top + pad
        in_window = AppKit.NSMakeRect(x, win_h - y_top - size.height, size.width, size.height)
        origin = titlebar_view.convertRect_fromView_(in_window, None).origin
        button.setFrameOrigin_(origin)

    # the drag strip: the web view is flipped (top-left origin), like the page
    _state["strip"].setFrame_(AppKit.NSMakeRect(left, top, width, height))


# How long a theme switch crossfades (s).
THEME_FADE_S = 0.3


def _crossfade(duration: float) -> None:
    """Crossfade the whole window (title bar included) from what it shows now to
    whatever it shows next: Core Animation keeps the current frame and blends it
    into the live content over ``duration``."""
    import Quartz
    win = _state.get("window")
    view = win.contentView() if win is not None else None
    frame_view = view.superview() if view is not None else None
    layer = (frame_view or view).layer() if (frame_view or view) is not None else None
    if layer is None:
        return
    fade = Quartz.CATransition.animation()
    fade.setType_(Quartz.kCATransitionFade)
    fade.setDuration_(duration)
    fade.setTimingFunction_(Quartz.CAMediaTimingFunction.functionWithName_(
        Quartz.kCAMediaTimingFunctionEaseInEaseOut))
    layer.addAnimation_forKey_(fade, "ocdkitThemeFade")


def _set_appearance(theme: Optional[str], fade: bool = False) -> None:
    win = _state.get("window")
    if win is None:
        return
    import AppKit
    if fade:
        try:
            _crossfade(THEME_FADE_S)
        except Exception:
            pass
    name = {"light": AppKit.NSAppearanceNameAqua,
            "dark": AppKit.NSAppearanceNameDarkAqua}.get(theme)
    win.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name) if name else None)
    # A new appearance makes AppKit lay out the title bar again, which puts the
    # traffic lights back in their stock place: move them into the pill now and
    # again once that layout pass has run.
    _relayout()
    from PyObjCTools import AppHelper
    for delay in (0.05, 0.3):
        AppHelper.callLater(delay, _relayout)
    # (WebKit keeps the glass it already built in the old appearance; the page
    # rebuilds it once this returns: app.js, __switchNativeAppearance.)


def _set_page_flag(name: str, on: bool) -> None:
    webview = _state.get("webview")
    if webview is None:
        return
    js = (f"document.documentElement.dataset.{name} = ''" if on
          else f"delete document.documentElement.dataset.{name}")
    webview.evaluateJavaScript_completionHandler_(js, None)


def _call_on_main(fn: Callable[[], None]) -> None:
    from Foundation import NSThread
    if NSThread.isMainThread():
        fn()
        return
    from PyObjCTools import AppHelper
    AppHelper.callAfter(fn)


_DRAG_STRIP_CLASS: Optional[type] = None


def _drag_strip_class():
    """A transparent view that drags the window, and zooms it on a double-click."""
    global _DRAG_STRIP_CLASS
    if _DRAG_STRIP_CLASS is not None:
        return _DRAG_STRIP_CLASS
    import AppKit

    class OcdkitTitlebarDragStrip(AppKit.NSView):
        def mouseDownCanMoveWindow(self):
            return True

        def acceptsFirstMouse_(self, event):
            return True

        def mouseDown_(self, event):
            win = self.window()
            if win is None:
                return
            if event.clickCount() == 2:
                action = AppKit.NSUserDefaults.standardUserDefaults().stringForKey_(
                    "AppleActionOnDoubleClick")
                if action == "Minimize":
                    win.performMiniaturize_(None)
                elif action != "None":
                    win.performZoom_(None)
                return
            win.performWindowDragWithEvent_(event)

    _DRAG_STRIP_CLASS = OcdkitTitlebarDragStrip
    return _DRAG_STRIP_CLASS


def on_quit(callback) -> None:
    """Call ``callback`` when the user quits the app (Command-Q). Cocoa then ends the
    process: ``webview.start()`` does not return, and Python runs none of its exit code."""
    if sys.platform != "darwin":
        return
    import AppKit
    AppKit.NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
        AppKit.NSApplicationWillTerminateNotification, None, None, lambda _note: callback())
