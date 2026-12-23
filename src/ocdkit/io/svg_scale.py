"""Make PowerPoint's "Convert to Shapes" on an embedded SVG match the figure.

PowerPoint mis-handles text and scale there in three ways, so
:func:`apply_convert_to_shapes_fixes` corrects a finished .pptx file: it scales
the numbers in each SVG, locks the aspect of its picture box, and removes the
text insets (all verified in real PowerPoint). Called by
:func:`ocdkit.io.pptx.figs_to_deck` after the SVGs are attached.
"""
from __future__ import annotations

import os
import re
import zipfile

from lxml import etree

__all__ = []  # internal to the PowerPoint exporter


# ─── scaling the numbers of an SVG ────────────────────────────────────

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
# In paths and points a number may follow the last one without a space: "10-5" or ".5.5".
_NUMBER = re.compile(rf"({_NUM})(?=([-+.])?)")
# "em", "%", and other relative units follow a size that is itself scaled.
_LENGTH = re.compile(rf"(?<![\w.-])({_NUM})(px|pt|pc|mm|cm|in|q)?(?![\w.%])", re.I)
_SEP = r"[\s,]*"
_ARC = re.compile(_SEP.join([rf"({_NUM})"] * 3 + ["([01])"] * 2 + [rf"({_NUM})"] * 2))
_DECLARATION = re.compile(r"(?<![\w-])([a-z-]+)(\s*:\s*)([^;{}]+)", re.I)
# CSS pixels in the units that do not depend on a font or a window.
_PIXELS = {"": 1, "px": 1, "pt": 96 / 72, "pc": 16, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96, "q": 96 / 101.6}


def length_in_pixels(text):
    """``"5cm"`` -> 188.98, or ``None`` for a relative length such as ``"100%"``."""
    m = _LENGTH.fullmatch(text.strip())
    return float(m[1]) * _PIXELS[(m[2] or "").lower()] if m else None


def _format(value):
    text = f"{value:.6g}"
    return text if "e" not in text else f"{value:.9f}"


def _scale_numbers(text, k):
    return _NUMBER.sub(lambda m: _format(float(m[1]) * k) + (" " if m[2] else ""), text)


def _scale_lengths(text, k, *, bare=True):
    """Scale lengths. Numbers without a unit count as lengths only if *bare*."""
    return _LENGTH.sub(lambda m: _format(float(m[1]) * k) + (m[2] or "") if m[2] or bare else m[0], text)


def _scale_path(text, k):
    def arc(m):
        rx, ry, x, y = (_format(float(m[i]) * k) for i in (1, 2, 6, 7))
        return f"{rx} {ry} {m[3]} {m[4]} {m[5]} {x} {y} "

    # An arc holds an angle and two flags between its radii and its end point.
    parts = re.split(r"([Aa][^A-DF-Za-df-z]*)", text)
    return "".join(_ARC.sub(arc, part) if i % 2 else _scale_numbers(part, k) for i, part in enumerate(parts))


# The first argument that is a length: rotate has an angle before its center,
# and matrix ends with its offset.
_TRANSFORMS = {"translate": 0, "translatex": 0, "translatey": 0, "rotate": 1, "matrix": 4}


def _scale_transform(text, k):
    def one(m):
        first = _TRANSFORMS.get(m[1].lower())
        if first is None:
            return m[0]
        args = re.findall(_NUM + "[a-z%]*", m[2], re.I)
        return f"{m[1]}({', '.join(a if i < first else _scale_lengths(a, k) for i, a in enumerate(args))})"

    return re.sub(r"(\w+)\s*\(([^()]*)\)", one, text)


def _scale_css(text, k):
    def declaration(m):
        scale = _PROPERTIES.get(m[1].lower())
        return m[1] + m[2] + scale(m[3], k) if scale else m[0]

    return _DECLARATION.sub(declaration, text)


# Where an element sits and how large it is. On the elements in _UNITS these can be fractions.
_GEOMETRY = {"x", "y", "width", "height", "x1", "y1", "x2", "y2", "cx", "cy", "r", "fx", "fy", "fr", "gradientTransform"}
_LENGTHS = (_GEOMETRY - {"gradientTransform"}) | {
    "rx", "ry", "dx", "dy", "font-size", "letter-spacing", "word-spacing", "baseline-shift", "textLength", "startOffset",
    "stroke-width", "stroke-dasharray", "stroke-dashoffset", "pathLength", "transform-origin",
    "markerWidth", "markerHeight", "refX", "refY", "stdDeviation", "radius",
}
_PROPERTIES = {
    **dict.fromkeys(_LENGTHS, _scale_lengths),
    "transform": _scale_transform,
    # "700 10px/1.2 Arial": only the size has a unit
    "font": lambda text, k: _scale_lengths(text, k, bare=False),
}
_ATTRIBUTES = {
    **dict.fromkeys(_LENGTHS, _scale_lengths),
    **dict.fromkeys(("points", "viewBox"), _scale_numbers),
    **dict.fromkeys(("transform", "gradientTransform", "patternTransform"), _scale_transform),
    "d": _scale_path,
    "style": _scale_css,
}
# These can be sized in fractions of the object that they are applied to. The first
# attribute speaks for their own box, which is in fractions unless it says otherwise,
# and the second for what they contain, which is not.
_UNITS = {
    "linearGradient": ("gradientUnits", None),
    "radialGradient": ("gradientUnits", None),
    "clipPath": (None, "clipPathUnits"),
    "mask": ("maskUnits", "maskContentUnits"),
    "pattern": ("patternUnits", "patternContentUnits"),
    "filter": ("filterUnits", "primitiveUnits"),
}


def _bake_svg_96dpi(svg_bytes):
    """Scale every length in an SVG so that 1 viewBox unit = 1/96 inch.

    Convert-to-shapes sizes fonts from the raw font-size at viewBox@96dpi and
    IGNORES inch width/height AND ancestor transforms, so the scale must be in the
    numbers. All of them change together, those of a nested viewBox included,
    so the picture stays the same. Returns ``(new_bytes, aspect)`` (aspect =
    viewBox w/h, bake-invariant)."""
    # huge_tree: one embedded image can exceed libxml2's limit of 10 MB
    root = etree.fromstring(svg_bytes, etree.XMLParser(huge_tree=True))
    box = [float(v) for v in re.findall(_NUM, root.get("viewBox") or "")]
    width = re.match(r"([\d.]+)in", root.get("width") or "")
    if len(box) != 4 or not width or box[2] <= 0 or box[3] <= 0:
        return svg_bytes, None
    k = float(width[1]) * 96 / box[2]
    # What text and lines without a size of their own get.
    for name, default in (("font-size", "16"), ("stroke-width", "1")):
        if root.get(name) is None:
            root.set(name, default)

    walk = etree.iterwalk(root, events=("start",))
    for _, el in walk:
        tag = el.tag.rpartition("}")[2]
        if tag == "marker" and el.get("markerUnits") != "userSpaceOnUse":
            walk.skip_subtree()  # drawn in multiples of the line width, which is scaled
            continue
        own, contents = _UNITS.get(tag, (None, None))
        keep = _GEOMETRY if own and el.get(own) != "userSpaceOnUse" else set()
        if contents and el.get(contents) == "objectBoundingBox":
            keep = keep | {"viewBox"}
            walk.skip_subtree()
        for name, value in el.items():
            scale = _ATTRIBUTES.get(name)
            if scale and name not in keep:
                el.set(name, scale(value, k))
        if tag == "style" and el.text:
            el.text = _scale_css(el.text, k)
    root.set("width", f"{box[2] * k / 96:.4f}in")
    root.set("height", f"{box[3] * k / 96:.4f}in")
    return etree.tostring(root), box[2] / box[3]


# ─── the other two fixes, and the pass over the file ──────────────────

# bodyPr: zero insets (no down/right shift) + center the glyphs in the converted box
# (anchor=ctr, anchorCtr=1; PowerPoint over-sizes the box and top-left-anchors text)
# + wrap=none + noAutofit (don't autofit-scale).  Lives in the theme objectDefaults
# spDef/txDef, which convert-to-shapes text boxes inherit.  CT_DefaultShapeDefinition
# REQUIRES children spPr, bodyPr, lstStyle in that order or PowerPoint flags corrupt.
_PPTX_BODYPR = ('<a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" '
                'anchor="ctr" anchorCtr="1"><a:noAutofit/></a:bodyPr>')
_PPTX_SPDEF = f'<a:spDef><a:spPr/>{_PPTX_BODYPR}<a:lstStyle/></a:spDef>'
_PPTX_TXDEF = f'<a:txDef><a:spPr/>{_PPTX_BODYPR}<a:lstStyle/></a:txDef>'


def _lock_aspect_in_slide(slide_bytes, svg_aspect, rels_bytes):
    """Pin each SVG figure picture's box to ITS svg's true aspect (cy = cx/aspect) so
    PowerPoint scales it uniformly on convert (no stretch): the SvgFigure→PNG bridge
    distorts the box aspect ~1%.  Resolves each pic's svgBlip embed→media via the slide
    rels so multi-figure decks each use the right aspect.  Returns new slide bytes."""
    NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
          "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
          "asvg": "http://schemas.microsoft.com/office/drawing/2016/SVG/main"}
    R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    rid_to_media = {}
    if rels_bytes:
        for rel in etree.fromstring(rels_bytes):
            rid_to_media[rel.get("Id")] = (rel.get("Target") or "").split("/")[-1]
    root = etree.fromstring(slide_bytes)
    n = 0
    for pic in root.xpath(".//p:pic", namespaces=NS):
        blip = pic.xpath(".//asvg:svgBlip", namespaces=NS)
        if not blip:
            continue
        asp = svg_aspect.get(rid_to_media.get(blip[0].get(R_EMBED)))
        if not asp:
            continue
        ext = pic.xpath(".//a:xfrm/a:ext", namespaces=NS)
        off = pic.xpath(".//a:xfrm/a:off", namespaces=NS)
        if not ext:
            continue
        cx, cy = int(ext[0].get("cx")), int(ext[0].get("cy"))
        ncy = round(cx / asp)
        if abs(ncy - cy) > 1000:
            ext[0].set("cy", str(ncy))
            if off:
                off[0].set("y", str(int(off[0].get("y")) + (cy - ncy) // 2))
            n += 1
    if n:
        return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    return slide_bytes


def _zero_insets_in_theme(theme_str):
    """Inject zero-inset/centered spDef+txDef into a theme's objectDefaults (so convert
    text boxes inherit no margins).  Returns the (possibly unchanged) theme string."""
    s = theme_str
    if "<a:spDef" in s:
        return s
    if "<a:objectDefaults>" in s:
        s = s.replace("<a:objectDefaults>", "<a:objectDefaults>" + _PPTX_SPDEF, 1)
        s = s.replace("</a:objectDefaults>", _PPTX_TXDEF + "</a:objectDefaults>", 1)
    elif "<a:objectDefaults/>" in s:
        s = s.replace("<a:objectDefaults/>",
                      "<a:objectDefaults>" + _PPTX_SPDEF + _PPTX_TXDEF + "</a:objectDefaults>", 1)
    elif "</a:themeElements>" in s:
        s = s.replace("</a:themeElements>",
                      "</a:themeElements><a:objectDefaults>" + _PPTX_SPDEF + _PPTX_TXDEF
                      + "</a:objectDefaults>", 1)
    return s


def apply_convert_to_shapes_fixes(pptx_path):
    """Make PowerPoint 'Convert to Shapes' faithful (correct font size by the 96dpi bake,
    no figure distortion by the aspect lock, no text shift by zero insets) in ONE read/write
    pass (a single os.replace; repeated rewrites of the same file are flaky on network
    volumes).  Never raises: polish must not break the export."""
    pptx_path = str(pptx_path)
    try:
        with zipfile.ZipFile(pptx_path) as z:
            names = z.namelist()
            data = {n: z.read(n) for n in names}
        svg_aspect = {}                                  # media basename -> aspect
        for n in names:
            if n.startswith("ppt/media/image") and n.endswith(".svg"):
                data[n], asp = _bake_svg_96dpi(data[n])
                if asp:
                    svg_aspect[n.split("/")[-1]] = asp
        if svg_aspect:
            for n in names:
                if n.startswith("ppt/slides/slide") and n.endswith(".xml"):
                    rels = data.get(f"ppt/slides/_rels/{n.split('/')[-1]}.rels")
                    data[n] = _lock_aspect_in_slide(data[n], svg_aspect, rels)
        for n in names:
            if n.startswith("ppt/theme/theme") and n.endswith(".xml"):
                data[n] = _zero_insets_in_theme(data[n].decode("utf-8")).encode("utf-8")
        tmp = pptx_path + ".tmp.fixes"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
            for n in names:
                zo.writestr(n, data[n])
        os.replace(tmp, pptx_path)
    except Exception as e:  # noqa: BLE001 - never let polish break the export
        print(f"[pptx] convert-to-shapes fixes skipped: {type(e).__name__}: {e}")
