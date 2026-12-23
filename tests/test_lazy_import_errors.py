"""A lazy attribute whose module cannot be imported reports the real reason."""
import sys

import pytest


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A lazy package whose module ``shape`` needs a package that is missing."""
    name = "lazy_import_error_demo"
    folder = tmp_path / name
    folder.mkdir()
    (folder / "__init__.py").write_text(
        "from ocdkit.load import enable_submodules\nenable_submodules(__name__)\n", encoding="utf-8")
    (folder / "shape.py").write_text(
        "import a_package_that_is_missing\n\ndef area():\n    pass\n", encoding="utf-8")
    (folder / "fine.py").write_text("def length():\n    return 3\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    yield __import__(name)
    for key in [k for k in sys.modules if k.partition(".")[0] == name]:
        del sys.modules[key]


def test_missing_dependency_is_named(package):
    with pytest.raises(ModuleNotFoundError, match="a_package_that_is_missing"):
        from lazy_import_error_demo import area  # noqa: F401
    with pytest.raises(ModuleNotFoundError, match="a_package_that_is_missing"):
        package.area


def test_other_names_are_not_affected(package):
    assert package.length() == 3
    assert not hasattr(package, "volume")
    with pytest.raises(ImportError, match="cannot import name 'volume'"):
        from lazy_import_error_demo import volume  # noqa: F401
