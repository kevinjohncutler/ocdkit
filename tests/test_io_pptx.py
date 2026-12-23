"""Tests for ocdkit.io.pptx.figs_to_deck — mpl Figures, SvgFigure, and the
LiveFigure (duck-typed ``to_svg()``) handle, plus per-slide title-pull."""
import io
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from pptx import Presentation  # noqa: E402

from ocdkit.io import (  # noqa: E402
    LiveFigure, SvgFigure, figs_to_deck, figs_to_deck_precise, figs_to_deck_precise_combined)


def _mpl_fig(label="x"):
    f = plt.figure(figsize=(4, 3))
    ax = f.add_subplot(111)
    ax.plot([0, 1, 2], [0, 1, 0])
    ax.set_title(label)
    return f


def _live(label):
    # to_svg() returns an mpl Figure, which _unwrap_figs handles via the
    # MplFigure branch — exercises the duck-typed handle path without wgpu.
    return LiveFigure(render=lambda *, as_svg=True, out=None: _mpl_fig(label), title=label)


class TestFigsToDeck:
    def test_mpl_figures(self, tmp_path):
        out = tmp_path / "deck.pptx"
        figs_to_deck([_mpl_fig("a"), _mpl_fig("b")], str(out),
                     verbose=False, save_debug=False, save_crops=False)
        assert out.exists() and out.stat().st_size > 0
        assert len(Presentation(str(out)).slides) == 2

    def test_livefigure_handles(self, tmp_path):
        out = tmp_path / "live.pptx"
        figs = [_live("Slide A"), _live("Slide B"), _live("Slide C")]
        figs_to_deck(figs, str(out), verbose=False, save_debug=False, save_crops=False)
        assert out.exists()
        assert len(Presentation(str(out)).slides) == 3

    def test_titles_pulled_from_handles(self, tmp_path):
        out = tmp_path / "titled.pptx"
        # no titles= kwarg -> figs_to_deck pulls each slide title from the handle
        figs_to_deck([_live("My Unique Slide Title")], str(out),
                     verbose=False, save_debug=False, save_crops=False)
        with zipfile.ZipFile(out) as z:
            blob = b"".join(z.read(n) for n in z.namelist() if n.endswith(".xml"))
        assert b"My Unique Slide Title" in blob

    def test_rejects_unsupported_input(self, tmp_path):
        with pytest.raises(TypeError):
            figs_to_deck([12345], str(tmp_path / "bad.pptx"),
                         verbose=False, save_debug=False, save_crops=False)


SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 48" width="96" height="48">'
       '<rect class="fig-background" width="96" height="48" fill="white"/>'
       '<text x="9" y="30" font-size="20" fill="black">Hello</text></svg>')
GREEN = dict(fontcolor="#00ff00", axcolor="#00ff00")


def _picture(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=50)
    return buffer.getvalue()


def _parts(path, ending):
    with zipfile.ZipFile(path) as deck:
        return [deck.read(name) for name in deck.namelist() if name.endswith(ending)]


def _share_of_green(pngs):
    images = [mpimg.imread(io.BytesIO(png)) for png in pngs]
    return [float((image[..., :3] == (0, 1, 0)).all(axis=-1).mean()) for image in images]


def _figure():
    """A figure with all kinds of text, and with ticks left over from wider limits."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6, 3))
    left.plot([0, 5], [0, 1], label="line")
    left.set(title="title", xlabel="x", ylabel="y", xlim=(0, 9))
    left.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    left.minorticks_on()
    left.legend()
    left.annotate("note", (1, .5), color="tab:blue")
    left.spines["left"].set_color("tab:red")
    right.imshow([[0, 1e6]])
    right.tick_params(colors="tab:orange")
    fig.suptitle("both")
    fig.canvas.draw()
    left.set_xlim(0, 2)
    return fig


class TestFiguresAreLeftAlone:
    """An export is a copy: the figures that went into it look and work as before."""

    @pytest.fixture(autouse=True)
    def close(self):
        yield
        plt.close("all")

    def _assert_unchanged(self, export):
        fig, twin = _figure(), _figure()
        windows, canvas, sizes = plt.get_fignums(), fig.canvas, []
        fig.set_dpi(80)
        canvas.manager.resize = lambda *size: sizes.append(size)
        export(fig)
        assert plt.get_fignums() == windows
        assert fig.canvas is canvas and canvas.manager is not None       # fig.show() needs both
        assert fig.dpi == 80 and sizes == []                             # a window keeps its size
        assert fig.axes[0].xaxis.get_tick_params() == twin.axes[0].xaxis.get_tick_params()
        for limit in (2, 9, 20):                                         # also with more ticks
            for each in (fig, twin):
                each.set_dpi(100)
                each.axes[0].set_xlim(0, limit)
            assert _picture(fig) == _picture(twin)

    @pytest.mark.parametrize("options", [{}, GREEN], ids=["plain", "colors"])
    def test_matplotlib_figures(self, tmp_path, options):
        self._assert_unchanged(lambda fig: figs_to_deck([fig, fig], str(tmp_path / "a.pptx"), **options))

    def test_precise_deck(self, tmp_path):
        self._assert_unchanged(lambda fig: figs_to_deck_precise([fig], str(tmp_path / "a.pptx")))

    def test_after_an_error(self, tmp_path):
        def export(fig):
            with pytest.raises(ValueError, match="content area"):
                figs_to_deck([fig], str(tmp_path / "a.pptx"), content_box_inches=(0, 0, -1, -1), **GREEN)

        self._assert_unchanged(export)

    def test_ticks_that_the_export_adds(self, tmp_path):
        fig, twin = [plt.subplots(figsize=(3, 2), layout="constrained")[0] for _ in range(2)]
        for each in (fig, twin):
            each.axes[0].set_xlim(0, 60)
        before = len(fig.axes[0].get_xticks())
        figs_to_deck([fig], str(tmp_path / "a.pptx"), **GREEN)
        assert len(fig.axes[0].get_xticks()) > before        # the first drawing made room for them
        assert _picture(fig) == _picture(twin)

    @pytest.mark.parametrize("handle", [False, True], ids=["figure", "live handle"])
    def test_svg_figures(self, tmp_path, handle):
        pytest.importorskip("resvg_py")
        windows = plt.get_fignums()
        svg = SvgFigure(SVG)
        before = svg.to_string()
        figs = [LiveFigure(render=lambda *, as_svg, out: svg) if handle else svg] * 3
        figs_to_deck(figs, str(tmp_path / "a.pptx"), **GREEN)
        assert svg.to_string() == before
        assert plt.get_fignums() == windows
        # the slides have the new colors, without the white card
        embedded = _parts(tmp_path / "a.pptx", ".svg")
        assert len(embedded) == 3
        for text in embedded:
            assert b'fill="#00ff00">Hello' in text and b"white" not in text and b"black" not in text
        assert min(_share_of_green(_parts(tmp_path / "a.pptx", ".png"))) > 0.001

    def test_slides_have_the_new_colors(self, tmp_path):
        fig = _figure()
        figs_to_deck([fig], str(tmp_path / "plain.pptx"))
        figs_to_deck([fig], str(tmp_path / "green.pptx"), **GREEN)
        assert max(_share_of_green(_parts(tmp_path / "plain.pptx", ".png"))) == 0
        assert min(_share_of_green(_parts(tmp_path / "green.pptx", ".png"))) > 0.001

    def test_colors_per_slide(self, tmp_path):
        slides = [(_figure(), GREEN), (_figure(), {}), (_figure(), GREEN)]
        figs_to_deck_precise_combined(slides, tmp_path / "a.pptx")
        green = [min(_share_of_green(shape.image.blob for shape in slide.shapes if hasattr(shape, "image"))) > 0
                 for slide in Presentation(str(tmp_path / "a.pptx")).slides]
        assert green == [True, False, True]
