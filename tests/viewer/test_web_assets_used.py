"""Every file under ``viewer/web`` is loaded by a page, so leftovers do not ship."""

import re

from ocdkit.viewer import assets

WEB = assets.WEB_DIR
# spare icons that are kept in the repository and left out of releases
UNUSED_ICONS = WEB / "icons" / "_unused"
# vendored as published, with files that nothing here loads
VENDOR = WEB / "vendor"
TEXT = {".html", ".css", ".js", ".mjs", ".wgsl"}


def test_every_web_file_is_loaded():
    files = {path for path in WEB.rglob("*") if path.is_file() and not path.name.startswith(".")
             and not path.is_relative_to(UNUSED_ICONS) and not path.is_relative_to(VENDOR)}
    # The viewer page is put together from these lists. volume.html is a page of its own,
    # opened as /static/volume.html. The last two are for static_page().
    used = {assets.INDEX_HTML, WEB / "volume.html", *assets.HTML_FRAGMENTS, *assets.HTML_INCLUDED, *assets.CSS_FILES,
            *assets.JS_FILES, assets.IMAGE_FILE_JS, assets.LOCAL_SERVER_JS} & files
    queue = list(used)
    while queue:
        path = queue.pop()
        if path.suffix not in TEXT:
            continue
        text = re.sub(r"<!--.*?-->|/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
        named = {other for other in files - used if re.search(rf"[/'\"`]{re.escape(other.name)}\b", text)}
        used |= named
        queue += named
    unused = sorted(path.relative_to(WEB).as_posix() for path in files - used)
    assert not unused
