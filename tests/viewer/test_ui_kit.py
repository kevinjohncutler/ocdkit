"""ui_kit(): the viewer's look, controls, and label pane for any other page."""
import json
import re

from ocdkit.viewer import assets


def test_kit_needs_no_server():
    kit = assets.ui_kit()
    assert not re.search(r"url\(['\"]?/static/", kit["css"])
    assert "url('data:image/svg+xml," in kit["css"]


def test_label_pane_is_the_one_of_the_viewer():
    kit = assets.ui_kit()
    markup = json.loads(re.search(r"ViewerLabelPane\.markup = (\".*\");", kit["js"])[1])
    assert markup in assets._get_layout_markup()
    assert "<!-- include" not in assets._get_layout_markup()
    for name in ("maskStyleToggle", "maskOpacity", "cmapSelect", "cmapHueOffset", "labelColorMode", "ncolorSwatches", "labelShuffleSeed"):
        assert markup.count(f' id="{name}"') == 1
    assert "</" not in re.search(r"ViewerLabelPane\.markup = .*", kit["js"])[0]
