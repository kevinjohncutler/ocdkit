"""Tests for ocdkit.io.LiveFigure — the generic lazy live-figure handle."""
import pytest

from ocdkit.io import LiveFigure, SvgFigure

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><rect width="5" height="5"/></svg>'


class TestLiveFigure:
    def test_construction_is_lazy(self):
        calls = []

        def render(*, as_svg=True, out=None):
            calls.append((as_svg, out))
            return "SVG"

        lf = LiveFigure(render=render, title="t")
        assert calls == []          # constructing the handle does NOT render
        assert lf.title == "t"

    def test_to_svg_renders_once_and_memoizes(self):
        calls = []

        def render(*, as_svg=True, out=None):
            calls.append((as_svg, out))
            return object()

        lf = LiveFigure(render=render)
        a = lf.to_svg()
        b = lf.to_svg()
        assert a is b                       # memoized, same object
        assert calls == [(True, None)]      # rendered exactly once, as_svg=True/out=None

    def test_save_routes_as_svg_by_extension(self):
        seen = {}

        def render(*, as_svg=True, out=None):
            seen["as_svg"], seen["out"] = as_svg, out
            return out

        lf = LiveFigure(render=render)
        lf.save("/tmp/x.pptx")
        assert seen == {"as_svg": True, "out": "/tmp/x.pptx"}
        lf.save("/tmp/x.svg")
        assert seen["as_svg"] is True
        lf.save("/tmp/x.png")
        assert seen["as_svg"] is False

    def test_repr_html_prefers_live_display(self):
        class Live:
            def _repr_html_(self):
                return "<div>live</div>"

        rendered = []
        lf = LiveFigure(render=lambda **k: rendered.append(1), display=lambda: Live())
        assert lf._repr_html_() == "<div>live</div>"
        assert rendered == []               # live display path does not render the static figure

    def test_repr_html_falls_back_to_static_svg(self):
        class Svg:
            def _repr_html_(self):
                return "<svg>static</svg>"

        lf = LiveFigure(render=lambda *, as_svg=True, out=None: Svg())  # no display supplied
        assert "static" in lf._repr_html_()

    def test_meta_and_repr(self):
        lf = LiveFigure(render=lambda **k: None, title="A", foo=1, bar=2)
        assert lf.meta == {"foo": 1, "bar": 2}
        assert "A" in repr(lf)


class TestNotebookOutput:
    """What a cell that ends with the handle shows."""

    def _show(self, handle):
        """The output bundle, built by IPython exactly as for a cell."""
        formatters = pytest.importorskip("IPython.core.formatters")
        return formatters.DisplayFormatter().format(handle)[0]

    @pytest.mark.parametrize("interactive", [True, False])
    def test_static_svg_figure(self, interactive):
        lf = LiveFigure(render=lambda *, as_svg, out: SvgFigure(SVG, interactive=interactive))
        assert "<rect" in self._show(lf)["text/html"]
        assert "<rect" in lf._repr_html_()

    @pytest.mark.parametrize("interactive", [True, False])
    def test_live_view_is_an_svg_figure(self, interactive):
        built = []

        def display():
            built.append(1)
            return SvgFigure(SVG, interactive=interactive)

        lf = LiveFigure(render=None, display=display)
        assert "<rect" in self._show(lf)["text/html"]
        assert built == [1]                 # one live view for each time it is shown
        assert "<rect" in lf._repr_html_()

    @pytest.mark.parametrize("metadata", [None, {"view": {"height": 5}}])
    def test_live_view_is_a_widget(self, metadata):
        """A widget has its own output type and no HTML."""
        built = []

        class Widget:
            def __init__(self):
                built.append(1)

            def _repr_mimebundle_(self, include=None, exclude=None):
                data = {"view": {"model_id": "a"}, "text/plain": "Widget()"}
                return (data, metadata) if metadata else data

        lf = LiveFigure(render=None, display=Widget, title="A")
        shown = self._show(lf)
        assert shown["view"] == {"model_id": "a"}
        assert shown["text/plain"] == "Widget()"
        assert built == [1]
        if metadata:
            assert lf._repr_mimebundle_()[1] == metadata

    @pytest.mark.parametrize("display", [None, lambda: object()])
    def test_text_is_escaped(self, display):
        """With nothing to draw, the text that takes its place has to be readable, and never run."""
        lf = LiveFigure(render=lambda *, as_svg, out: object(), display=display, title="<img src=x onerror=alert(1)>")
        for html in (self._show(lf)["text/html"], lf._repr_html_()):
            assert html.startswith("&lt;") and "<" not in html
