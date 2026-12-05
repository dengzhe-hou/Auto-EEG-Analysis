"""Check that the PNG, SVG and PDF figure exports contain plotted marks."""
from pathlib import Path
import re
from xml.etree import ElementTree
import zlib

import numpy as np
from PIL import Image


_SVG_DECORATIONS = ("defs", "clipPath", "mask", "metadata", "text", "title", "desc")
_SVG_ARTISTS = {"path", "polyline", "polygon", "line", "circle", "ellipse", "rect", "image", "use"}
_PDF_OBJECT = re.compile(rb"(?ms)^(\d+) \d+ obj\b(.*?)\r?\nendobj\b")
_PDF_DRAW = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*"}
_PDF_CLIP = {b"W", b"W*"}


def _svg_regions(path):
    root = ElementTree.parse(path).getroot()
    if root.tag.rsplit("}", 1)[-1] != "svg":
        return []
    x0, y0, width, height = map(float, root.attrib["viewBox"].split())
    clips = {}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "clipPath":
            continue
        for rect in element:
            if rect.tag.rsplit("}", 1)[-1] != "rect":
                continue
            x, y, w, h = (float(rect.attrib[key]) for key in ("x", "y", "width", "height"))
            clips[f"url(#{element.attrib['id']})"] = (
                (x - x0) / width, (y - y0) / height, (x + w - x0) / width, (y + h - y0) / height)
    selected = set()

    def inspect(element, clip=None):
        tag = element.tag.rsplit("}", 1)[-1]
        identity = element.get("id", "")
        if tag in _SVG_DECORATIONS or identity.startswith(("matplotlib.axis", "legend_", "text_")):
            return
        if element.get("display") == "none" or element.get("visibility") == "hidden":
            return
        clip = element.get("clip-path", clip)
        if tag in _SVG_ARTISTS and clip in clips:
            if tag not in {"path", "polyline", "polygon"} or element.get("d") or element.get("points"):
                selected.add(clip)
        for child in element:
            inspect(child, clip)

    inspect(root)
    return [clips[clip] for clip in sorted(selected)]


def _png_has_plot(path, regions):
    with Image.open(path) as image:
        if image.format != "PNG":
            return False
        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        for left, top, right, bottom in regions:
            # Check inside the plotted area. An empty panel can still contain
            # axis spines, tick labels and horizontal or vertical grid lines.
            pad_x = (right - left) * .08
            pad_y = (bottom - top) * .08
            region = rgb.crop((round((left + pad_x) * rgb.width), round((top + pad_y) * rgb.height),
                               round((right - pad_x) * rgb.width), round((bottom - pad_y) * rgb.height)))
            px = np.asarray(region)
            if px.size == 0:
                continue
            row_step = max(1, px.shape[0] // 128)
            column_step = max(1, px.shape[1] // 128)
            sample = px[::row_step, ::column_step].reshape(-1, 3)
            colors, counts = np.unique(sample, axis=0, return_counts=True)
            background = colors[counts.argmax()]
            foreground = np.any(np.abs(px.astype(np.int16) - background) > 2, axis=2)
            long_rows = foreground.mean(axis=1) > .8
            long_columns = foreground.mean(axis=0) > .8
            if np.any(foreground & ~long_rows[:, None] & ~long_columns[None, :]):
                return True
    return False


def _pdf_page_content(path):
    """Read the page streams used by the figure exporters in this project."""
    data = Path(path).read_bytes()
    if not data.startswith(b"%PDF-"):
        return
    objects = dict(_PDF_OBJECT.findall(data))
    for page in objects.values():
        if re.search(rb"/Type\s*/Page\b", page) is None:
            continue
        refs = re.search(rb"/Contents\s*(\[.*?\]|\d+\s+\d+\s+R)", page, re.DOTALL)
        if refs is None:
            continue
        for key in re.findall(rb"(\d+)\s+\d+\s+R", refs[1]):
            stream = re.search(rb"(?s)\bstream\r?\n(.*?)\r?\nendstream\b", objects[key])
            if stream is not None:
                filters = objects[key][:stream.start()]
                yield zlib.decompress(stream[1]) if b"/FlateDecode" in filters else stream[1]


def _pdf_has_plot(path):
    """Look for drawn series in the clipped plot area, excluding grid lines."""
    for body in _pdf_page_content(path):
        graphic_stack = []
        clipped = False
        segments = 0
        for operator in re.sub(rb"\bBT\b.*?\bET\b", b"", body, flags=re.DOTALL).split():
            if operator == b"q":
                graphic_stack.append(clipped)
            elif operator == b"Q":
                clipped = graphic_stack.pop()
            elif operator in _PDF_CLIP:
                clipped = True
            elif operator in {b"l", b"c", b"re"}:
                segments += 1 if operator == b"l" else 2
            elif operator in _PDF_DRAW or operator == b"n":
                if clipped and operator in _PDF_DRAW and segments >= 2:
                    return True
                segments = 0
            elif operator == b"Do" and clipped:
                return True
    return False


def check_plot_artifacts(path):
    """Return separate presence checks for the actual three rendered exports.

    The SVG supplies the panel bounds for checking PNG content independently of
    its DPI. PDF page streams are checked for visible vector or image content
    within a plot clip. Numerical correspondence remains a separate check.
    """
    path = Path(path)
    try:
        regions = _svg_regions(path.with_suffix(".svg"))
    except (OSError, ValueError, KeyError, ElementTree.ParseError):
        regions = []
    try:
        png = bool(regions) and _png_has_plot(path.with_suffix(".png"), regions)
    except (OSError, ValueError):
        png = False
    try:
        pdf = _pdf_has_plot(path.with_suffix(".pdf"))
    except (OSError, KeyError, IndexError, zlib.error):
        pdf = False
    return {".svg": bool(regions), ".png": png, ".pdf": pdf}


def _png_contents(path):
    with Image.open(path) as image:
        pixels = image.convert("RGBA")
        return pixels.size, pixels.tobytes()


def _svg_contents(path):
    root = ElementTree.parse(path).getroot()
    for parent in root.iter():
        for child in list(parent):
            if child.tag.rsplit("}", 1)[-1] == "metadata":
                parent.remove(child)
    identifiers = {item.attrib["id"]: f"id{i}" for i, item in enumerate(root.iter()) if "id" in item.attrib}
    # The SVG writer chooses internal IDs for clip paths on each save.
    # Retain the association between every artist and its referenced definition.
    reference = re.compile(r"(?<=#)[A-Za-z_][\w.-]*")
    for item in root.iter():
        for key, val in item.attrib.items():
            if key == "id":
                item.set(key, identifiers[val])
            elif key in ("clip-path", "mask", "filter", "fill", "stroke", "style") or key.endswith("href"):
                item.set(key, reference.sub(lambda m: identifiers.get(m[0], m[0]), val))
    return ElementTree.tostring(root, encoding="utf-8")


def _pdf_contents(path):
    objects = _PDF_OBJECT.findall(path.read_bytes())
    if not objects:
        raise ValueError("No PDF objects were found")
    contents = []
    for number, data in objects:
        # PDF metadata dates do not describe figure content. Comparing each
        # object also retains the image payloads used by topographies.
        if b"stream\n" not in data:
            data = re.sub(rb"\s*/(?:CreationDate|ModDate)\s*\(D:[^)]*\)", b"", data)
        contents.append((number, data.strip()))
    return contents


_EXPORT_READERS = {".png": _png_contents, ".svg": _svg_contents, ".pdf": _pdf_contents}


def read_plot_export(path):
    """Read a figure without save-time metadata."""
    path = Path(path)
    return _EXPORT_READERS[path.suffix.lower()](path)


def compare_plot_exports(delivered, expected):
    """Compare standard re-exports from the same renderer, ignoring save metadata."""
    delivered, expected = Path(delivered), Path(expected)
    matches = {}
    for suffix in _EXPORT_READERS:
        try:
            matches[suffix] = read_plot_export(delivered.with_suffix(suffix)) == read_plot_export(expected.with_suffix(suffix))
        except (OSError, ValueError, ElementTree.ParseError):
            matches[suffix] = False
    return matches
