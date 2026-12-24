"""Tests for ocdkit.io.SvgFigure: SVG files of other programs, and text beyond ASCII."""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from ocdkit.io import SvgFigure  # noqa: E402

TEXT = "5 \u00b5m \u2192"
SVG = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 48"><text>{TEXT}</text></svg>'


def _texts(fig):
    return [el.text for el in fig.root.iter("{*}text")]


@pytest.fixture(scope="module")
def mpl_svg(tmp_path_factory):
    path = tmp_path_factory.mktemp("svg") / "mpl.svg"
    with plt.rc_context({"svg.fonttype": "none"}):
        fig = plt.figure(figsize=(2, 1))
        fig.text(0.1, 0.5, TEXT)
        fig.savefig(path)
        plt.close(fig)
    assert path.read_bytes().startswith(b'<?xml version="1.0" encoding="utf-8"')
    return path


class TestInput:
    @pytest.mark.parametrize("payload", [
        lambda path: path,
        str,
        lambda path: path.read_bytes(),
        lambda path: path.read_text(encoding="utf-8"),
        lambda path: "\n  " + path.read_text(encoding="utf-8"),
    ], ids=["path", "path as text", "bytes", "text", "text after a line break"])
    def test_matplotlib_file(self, mpl_svg, payload):
        """These files start with a line that names their encoding."""
        fig = SvgFigure(payload(mpl_svg))
        assert _texts(fig) == [TEXT]
        assert _texts(SvgFigure(fig.to_string())) == [TEXT]

    @pytest.mark.parametrize("as_bytes", [True, False])
    def test_file_in_another_encoding(self, tmp_path, as_bytes):
        path = tmp_path / "latin.svg"
        path.write_bytes(('<?xml version="1.0" encoding="ISO-8859-1"?>'
                          + SVG.replace(" \u2192", "")).encode("latin-1"))
        assert _texts(SvgFigure(path.read_bytes() if as_bytes else path)) == ["5 \u00b5m"]

    def test_text_wins_over_the_encoding_it_names(self):
        assert _texts(SvgFigure('<?xml version="1.0" encoding="ISO-8859-1"?>' + SVG)) == [TEXT]

    @pytest.mark.parametrize("payload", [
        "\ufeff" + SVG, ("\ufeff" + SVG).encode("utf-8"), "\ufeff<?xml version='1.0' encoding='utf-8'?>" + SVG,
    ])
    def test_byte_order_mark(self, payload):
        assert _texts(SvgFigure(payload)) == [TEXT]

    def test_other_types_are_refused(self):
        with pytest.raises(TypeError, match="str / bytes / Path"):
            SvgFigure(5)


def test_save_and_reload_without_utf8_as_system_encoding(tmp_path):
    """Windows writes text files in its own code page unless told otherwise."""
    code = (  # ASCII only: Python on Linux cannot read other characters from a command line in this locale
        "import locale, sys\n"
        "from ocdkit.io.figure import SvgFigure\n"
        "assert locale.getencoding().lower() not in ('utf-8', 'utf8'), locale.getencoding()\n"
        f"SvgFigure({SVG!a}).savefig(sys.argv[1])\n"
        f"assert SvgFigure(sys.argv[1]).root[0].text == {TEXT!a}\n"
    )
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "en_US.ISO8859-1"}
    path = tmp_path / "a.svg"
    run = subprocess.run([sys.executable, "-c", code, str(path)], env=env, capture_output=True, text=True,
                         errors="replace", timeout=120)
    assert run.returncode == 0, run.stderr
    assert TEXT in path.read_text(encoding="utf-8")
