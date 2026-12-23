"""Tests for ocdkit.plot.grid and ocdkit.plot.composite_grid: layout and rendering."""

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from ocdkit.plot.composite_grid import build_grid_layout
from ocdkit.plot.grid import color_swatches, image_grid_matplotlib


class TestImageGrid:
    def _rand_imgs(self, nrow, ncol, h=8, w=8):
        """Create a grid of random RGB images."""
        return [[np.random.rand(h, w, 3).astype(np.float32)
                 for _ in range(ncol)] for _ in range(nrow)]

    def test_basic_grid(self):
        imgs = self._rand_imgs(2, 3)
        fig = image_grid_matplotlib(imgs)
        assert isinstance(fig, Figure)
        assert len(fig.get_axes()) == 6

    def test_single_row(self):
        imgs = self._rand_imgs(1, 4)
        fig = image_grid_matplotlib(imgs)
        assert len(fig.get_axes()) == 4

    def test_single_image(self):
        imgs = self._rand_imgs(1, 1)
        fig = image_grid_matplotlib(imgs)
        assert len(fig.get_axes()) == 1

    def test_column_titles(self):
        imgs = self._rand_imgs(2, 2)
        fig = image_grid_matplotlib(imgs, column_titles=['A', 'B'])
        assert isinstance(fig, Figure)

    def test_row_titles(self):
        imgs = self._rand_imgs(2, 2)
        fig = image_grid_matplotlib(imgs, row_titles=['Row1', 'Row2'])
        assert isinstance(fig, Figure)

    def test_plot_labels(self):
        imgs = self._rand_imgs(1, 3)
        labels = [['a', 'b', 'c']]
        fig = image_grid_matplotlib(imgs, plot_labels=labels)
        assert isinstance(fig, Figure)

    def test_return_axes(self):
        imgs = self._rand_imgs(2, 2)
        fig, axes, pos = image_grid_matplotlib(imgs, return_axes=True)
        assert isinstance(fig, Figure)
        assert len(axes) == 4

    def test_xy_order(self):
        imgs = self._rand_imgs(2, 3)
        fig = image_grid_matplotlib(imgs, order='xy')
        assert isinstance(fig, Figure)

    def test_outline(self):
        imgs = self._rand_imgs(1, 2)
        fig = image_grid_matplotlib(imgs, outline=True, outline_color=[1, 0, 0])
        assert isinstance(fig, Figure)

    def test_ragged_grid(self):
        imgs = [[np.random.rand(8, 8, 3).astype(np.float32) for _ in range(3)],
                [np.random.rand(8, 8, 3).astype(np.float32) for _ in range(2)]]
        fig = image_grid_matplotlib(imgs)
        assert isinstance(fig, Figure)


class TestCompositeGrid:
    H, W = 12, 16

    def _tiles(self, channels=()):
        """Two float tiles whose pixel (3, 4) is 0, so it never sets the maximum."""
        rng = np.random.default_rng(0)
        tiles = [rng.random((self.H, self.W, *channels)) * top for top in (90.0, 200.0)]
        for t in tiles:
            t[3, 4] = 0
        return tiles

    def _build(self, tiles):
        return build_grid_layout([tiles], ncol=len(tiles), outline=False)

    @pytest.mark.parametrize('channels', [(), (3,)], ids=['2D', 'RGB'])
    @pytest.mark.parametrize('where', [0, 1])
    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    def test_a_pixel_without_a_number_changes_only_itself(self, bad, where, channels):
        tiles = self._tiles(channels)
        clean = self._build(tiles).composite
        tiles[where][3, 4] = bad
        layout = self._build(tiles)

        y, x = layout.tiles[where].y0 + 3, layout.tiles[where].x0 + 4
        others = np.ones(clean.shape[:2], bool)
        others[y, x] = False
        np.testing.assert_array_equal(layout.composite[others], clean[others])
        assert clean[others][:, :3].max() > 0.5
        if not channels and np.isnan(bad):
            assert layout.composite[y, x, 3] == 0      # nothing is drawn there

    def test_an_empty_tile_does_not_dim_the_others(self):
        tile = self._tiles()[0] / 1000                 # brightest pixel far below 1
        alone = self._build([tile]).composite
        layout = self._build([np.full_like(tile, np.nan), tile])
        t = layout.tiles[1]
        np.testing.assert_array_equal(layout.composite[t.y0:t.y1, t.x0:t.x1], alone)


class TestColorSwatches:
    @staticmethod
    def _colors(fig):
        return [tuple(np.round(to_rgba(ax.images[0].get_array()[0, 0]), 3).tolist())
                for ax in fig.axes]

    @pytest.mark.parametrize('colors, expected', [
        ([(1, 0, 0), (0, .5, 0)], [(1, 0, 0, 1), (0, .5, 0, 1)]),
        (np.array([[1, 0, 0], [0, .5, 0]]), [(1, 0, 0, 1), (0, .5, 0, 1)]),
        ([(1, 0, 0, .25), (0, 0, 1, 1)], [(1, 0, 0, .25), (0, 0, 1, 1)]),
        (['red', 'C0', '#0000ff80'], [(1, 0, 0, 1), (.122, .467, .706, 1), (0, 0, 1, .502)]),
        (['red', (0, 0, 1)], [(1, 0, 0, 1), (0, 0, 1, 1)]),
        ('red', [(1, 0, 0, 1)]),
        ((1, 0, 0), [(1, 0, 0, 1)]),
    ], ids=['rgb', 'array', 'rgba', 'names', 'mixed', 'one-name', 'one-rgb'])
    def test_every_way_to_name_a_color(self, colors, expected):
        fig = color_swatches(colors)
        assert self._colors(fig) == expected
        assert fig.get_figwidth() == pytest.approx(0.5 * len(expected))   # figsize per swatch

    def test_padding_sets_the_gap(self):
        def gap(**kw):
            a, b = (ax.get_position() for ax in color_swatches(['r', 'g'], **kw).axes)
            return (b.x0 - a.x1) / a.width
        assert gap() == pytest.approx(0.05)
        assert gap(padding=0.5) == pytest.approx(0.5)

    def test_titles_and_rows(self):
        fig = color_swatches(['r', 'g', 'b'], titles=['one', 'two', 'three'], ncol=2)
        assert len({round(ax.get_position().y0, 3) for ax in fig.axes}) == 2
        assert [t.get_text() for ax in fig.axes for t in ax.texts] == ['one', 'two', 'three']
