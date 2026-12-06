"""Deterministic rendering from a scene graph.

A scene is first turned into a flat list of drawing primitives (``Prim``). Two backends draw
the *same* list: Pillow (PNG, the image sent to models) and SVG (inspectable, diff-able).
A third pass draws a *segmentation id-map* where every object part has a unique flat colour;
counting those pixels gives pixel-exact visibility, so occlusion is measured, never guessed.

Nothing here draws object ids, coordinates or answers: only the labels a human would see
(W1, P3, A, B).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

import PIL
from PIL import Image, ImageDraw, ImageFont

from .domain import RENDERER_VERSION, SceneObject, SceneSpec, sha256_hex
from . import rules

SS = 2   # supersampling factor for the PNG backend

PALETTE = dict(
    floor="#e7e5df", tile="#dbd8cf", wall="#39424e", wall_edge="#5a6573",
    exit="#1f8a4c", exit_dark="#14683a", corridor="#2fb36a",
    zone_fill="#f5c400", zone_hatch="#d9a400", zone_dark="#1b1b1b", zone_text="#6b4e00",
    pallet="#b98a4b", pallet_dark="#6f4f25", plank="#9c733a", tag="#23272e",
    cart="#9aa3ad", cart_dark="#58616b", spill="#3b8fc4", spill_dark="#23618a", spill_hi="#9bd6f5",
    skin="#e0ac82", skin_dark="#a8744c", hair="#3b2a20", pants="#2c3e66", boots="#16161c",
    mast="#4a4f57", steel="#9aa0a8", cab="#2b3038", cab_glass="#7fa7c9", wheel="#16161c",
    white="#ffffff", black="#111111", sign_red="#c0392b", sign_yellow="#f2c200", sign_green="#1f8a4c",
)
HELMET = {"yellow": "#f5c400", "white": "#f4f4f4", "blue": "#2f6db5"}
VEST = {"orange": "#ff6a13", "lime": "#c6e600"}
SHIRT = {"slate": "#5b6b7b", "maroon": "#8e3b46", "teal": "#2f7f86"}
FORKLIFT = {"yellow": "#f2b705", "blue": "#2f6db5", "red": "#c0392b"}


@dataclass(frozen=True)
class Prim:
    shape: str                       # rect | rrect | ellipse | poly | line | text
    pts: tuple[float, ...]
    fill: str | None = None
    outline: str | None = None
    width: float = 1.0
    alpha: float = 1.0
    radius: float = 0.0
    text: str = ""
    size: int = 11
    owner: str = ""
    part: str = ""                   # non-empty => drawn in the id-map
    hit: tuple[int, int, int, int] | None = None   # id-map footprint for text prims


@dataclass(frozen=True)
class RenderArtifact:
    path: Path
    png_path: Path
    svg_path: Path
    renderer_version: str
    sha256: str
    png_sha256: str


# --------------------------------------------------------------------------- #
# Colour helpers
# --------------------------------------------------------------------------- #
def _shade(hex_color: str, f: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (max(0, min(255, int(c * f))) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgba(hex_color: str | None, alpha: float = 1.0) -> tuple[int, int, int, int] | None:
    if hex_color is None:
        return None
    return (int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16), int(round(alpha * 255)))


# --------------------------------------------------------------------------- #
# Primitive construction
# --------------------------------------------------------------------------- #
def _rect(r: tuple[float, float, float, float], **kw) -> Prim:
    return Prim("rect", tuple(r), **kw)


def _dashed(x0: float, y0: float, x1: float, y1: float, dash: float, gap: float, **kw) -> list[Prim]:
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return []
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    out, t = [], 0.0
    while t < length:
        e = min(t + dash, length)
        out.append(Prim("line", (x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e), **kw))
        t += dash + gap
    return out


def _dashed_rect(r, dash, gap, **kw) -> list[Prim]:
    x0, y0, x1, y1 = r
    return (_dashed(x0, y0, x1, y0, dash, gap, **kw) + _dashed(x1, y0, x1, y1, dash, gap, **kw)
            + _dashed(x1, y1, x0, y1, dash, gap, **kw) + _dashed(x0, y1, x0, y0, dash, gap, **kw))


def _hatch(r, spacing: int, **kw) -> list[Prim]:
    x0, y0, x1, y1 = r
    out = []
    for c in range(int(x0 + y0), int(x1 + y1), spacing):
        xa, xb = max(x0, c - y1), min(x1, c - y0)
        if xa < xb:
            out.append(Prim("line", (xa, c - xa, xb, c - xb), **kw))
    return out


def _label(owner: str, rect, text: str, size: int = 12, bg: str | None = None, fg: str = "#ffffff") -> list[Prim]:
    x0, y0, x1, y1 = rect
    hit = (int(x0), int(y0), int(x1), int(y1))
    prims = []
    if bg:
        prims.append(Prim("rrect", (x0, y0, x1, y1), fill=bg, radius=3, owner=owner))
    prims.append(Prim("text", ((x0 + x1) / 2, (y0 + y1) / 2), fill=fg, text=text, size=size, owner=owner,
                      part="label", hit=hit))
    return prims


def _floor_prims(scene: SceneSpec) -> list[Prim]:
    W, H = scene.width, scene.height
    prims = [_rect((0, 0, W, H), fill=PALETTE["floor"])]
    for x in range(0, W, 40):
        prims.append(Prim("line", (x, 0, x, H), fill=PALETTE["tile"], width=1))
    for y in range(0, H, 40):
        prims.append(Prim("line", (0, y, W, y), fill=PALETTE["tile"], width=1))
    from .domain import WALL
    for r in ((0, 0, W, WALL), (0, H - WALL, W, H), (0, 0, WALL, H), (W - WALL, 0, W, H)):
        prims.append(_rect(r, fill=PALETTE["wall"]))
    for r in ((WALL - 2, WALL - 2, W - WALL + 2, WALL), (WALL - 2, H - WALL, W - WALL + 2, H - WALL + 2),
              (WALL - 2, WALL - 2, WALL, H - WALL + 2), (W - WALL, WALL - 2, W - WALL + 2, H - WALL + 2)):
        prims.append(_rect(r, fill=PALETTE["wall_edge"]))
    return prims


def _exit_prims(o: SceneObject, scene: SceneSpec) -> list[Prim]:
    door = o.bbox.rect()
    wall = str(o.attributes["wall"])
    cor = rules.corridor_rect(door, wall, scene.width, scene.height)
    prims = [_rect(cor, fill=PALETTE["corridor"], alpha=0.16)]
    prims += _dashed_rect(cor, 12, 8, fill=PALETTE["exit"], width=3)
    prims.append(Prim("rect", tuple(door), fill=PALETTE["exit"], outline=PALETTE["exit_dark"], width=2,
                      owner=o.object_id, part="body"))
    x0, y0, x1, y1 = door
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    prims += _label(o.object_id, (cx - 14, cy - 11, cx + 14, cy + 11), o.label, size=17, bg=PALETTE["exit_dark"])
    return prims


def _zone_prims(o: SceneObject) -> list[Prim]:
    r = o.bbox.rect()
    x0, y0, x1, y1 = r
    prims = [Prim("rect", tuple(r), fill=PALETTE["zone_fill"], alpha=0.16, owner=o.object_id, part="body")]
    prims += _hatch(r, 22, fill=PALETTE["zone_hatch"], alpha=0.35, width=2)
    border = (x0 + 2, y0 + 2, x1 - 2, y1 - 2)
    prims += _dashed_rect(border, 1000, 0, fill=PALETTE["zone_dark"], width=6)
    prims += _dashed_rect(border, 16, 16, fill=PALETTE["zone_fill"], width=6)
    prims.append(Prim("text", (x0 + 74, y0 + 18), fill=PALETTE["zone_text"], text="FORKLIFT ZONE", size=13))
    return prims


def _fk_map(heading: str, x: int, y: int, length: int):
    def pt(u: float, v: float) -> tuple[float, float]:
        if heading == "E":
            return x + u, y + v
        if heading == "W":
            return x + (length - u), y + v
        if heading == "S":
            return x + v, y + u
        return x + v, y + (length - u)        # N

    def rect(u0: float, v0: float, u1: float, v1: float) -> tuple[float, float, float, float]:
        a, b = pt(u0, v0), pt(u1, v1)
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
    return rect


def _forklift_prims(o: SceneObject) -> list[Prim]:
    b = o.bbox
    heading = str(o.attributes.get("heading", "E"))
    main = FORKLIFT[str(o.attributes.get("color", "yellow"))]
    rc = _fk_map(heading, b.x, b.y, 92)
    own = o.object_id
    prims = [Prim("rrect", (b.x + 6, b.y + 8, b.x2 - 2, b.y2 + 3), fill="#000000", alpha=0.12, radius=8)]
    for (u0, v0, u1, v1) in ((14, 2, 26, 9), (14, 47, 26, 54), (56, 2, 68, 9), (56, 47, 68, 54)):
        prims.append(Prim("rect", rc(u0, v0, u1, v1), fill=PALETTE["wheel"], owner=own, part="body"))
    prims.append(Prim("rrect", rc(0, 8, 14, 48), fill=_shade(main, 0.72), outline="#222222", width=1, radius=4, owner=own, part="body"))
    prims.append(Prim("rrect", rc(10, 5, 72, 51), fill=main, outline=_shade(main, 0.55), width=2, radius=7, owner=own, part="body"))
    prims.append(Prim("rrect", rc(20, 13, 48, 43), fill=PALETTE["cab"], radius=4, owner=own, part="body"))
    prims.append(Prim("rect", rc(24, 17, 44, 39), fill=PALETTE["cab_glass"], alpha=0.85))
    prims.append(Prim("rect", rc(72, 8, 78, 48), fill=PALETTE["mast"], owner=own, part="body"))
    prims.append(Prim("rect", rc(78, 13, 92, 20), fill=PALETTE["steel"], outline="#555a60", width=1, owner=own, part="body"))
    prims.append(Prim("rect", rc(78, 36, 92, 43), fill=PALETTE["steel"], outline="#555a60", width=1, owner=own, part="body"))
    return prims


def _pallet_prims(o: SceneObject) -> list[Prim]:
    b = o.bbox
    r = b.rect()
    own = o.object_id
    prims = [Prim("rect", (b.x + 3, b.y + 4, b.x2 + 3, b.y2 + 4), fill="#000000", alpha=0.13)]
    prims.append(Prim("rect", tuple(r), fill=PALETTE["pallet"], outline=PALETTE["pallet_dark"], width=2, owner=own, part="body"))
    if b.width >= b.height:
        for k in range(1, 4):
            y = b.y + k * b.height / 4
            prims.append(Prim("line", (b.x + 2, y, b.x2 - 2, y), fill=PALETTE["plank"], width=2))
    else:
        for k in range(1, 4):
            x = b.x + k * b.width / 4
            prims.append(Prim("line", (x, b.y + 2, x, b.y2 - 2), fill=PALETTE["plank"], width=2))
    prims += _label(own, (b.x + 4, b.y + 4, b.x + 32, b.y + 21), o.label, size=13, bg=PALETTE["tag"])
    return prims


def _cart_prims(o: SceneObject) -> list[Prim]:
    b = o.bbox
    color = PALETTE["cart"] if o.attributes.get("color") == "gray" else _shade(PALETTE["cart"], 0.85)
    own = o.object_id
    prims = [Prim("rect", (b.x + 3, b.y + 4, b.x2 + 3, b.y2 + 4), fill="#000000", alpha=0.13)]
    prims.append(Prim("rrect", (b.x, b.y + 2, b.x2, b.y2 - 4), fill=color, outline=PALETTE["cart_dark"], width=2, radius=4, owner=own, part="body"))
    prims.append(Prim("line", (b.x + 4, b.y + 6, b.x2 - 4, b.y + 6), fill=PALETTE["cart_dark"], width=2))
    prims.append(Prim("line", (b.x + 4, b.y + 2, b.x + 4, b.y - 0), fill=PALETTE["cart_dark"], width=2))
    for wx in (b.x + 6, b.x2 - 6):
        prims.append(Prim("ellipse", (wx - 4, b.y2 - 8, wx + 4, b.y2), fill=PALETTE["wheel"], owner=own, part="body"))
    return prims


def _spill_prims(o: SceneObject) -> list[Prim]:
    b = o.bbox
    own = o.object_id
    prims = [Prim("ellipse", (b.x, b.y, b.x2, b.y2), fill=PALETTE["spill"], outline=PALETTE["spill_dark"], width=2, owner=own, part="body")]
    prims.append(Prim("ellipse", (b.x + 10, b.y + 7, b.x + 34, b.y + 19), fill=PALETTE["spill_hi"], alpha=0.65))
    prims.append(Prim("ellipse", (b.x + 40, b.y + 22, b.x + 52, b.y + 30), fill=PALETTE["spill_hi"], alpha=0.5))
    return prims


def _sign_prims(o: SceneObject) -> list[Prim]:
    b = o.bbox
    text = str(o.attributes.get("text", "!"))
    bg, fg = {"STOP": (PALETTE["sign_red"], "#ffffff"), "EXIT": (PALETTE["sign_green"], "#ffffff")}.get(
        text, (PALETTE["sign_yellow"], "#111111"))
    prims = [Prim("rrect", tuple(b.rect()), fill=bg, outline="#222222", width=2, radius=4, owner=o.object_id, part="body")]
    size = 8 if len(text) > 2 else 15
    prims.append(Prim("text", ((b.x + b.x2) / 2, (b.y + b.y2) / 2), fill=fg, text=text, size=size))
    return prims


def _worker_prims(o: SceneObject) -> list[Prim]:
    b = o.bbox
    x, y = b.x, b.y
    a = o.attributes
    own = o.object_id
    shirt = SHIRT[str(a.get("shirt_color", "slate"))]
    prims = [Prim("ellipse", (x - 2, y + 50, x + 34, y + 60), fill="#000000", alpha=0.15)]
    # legs
    for lx in (x + 7, x + 17):
        prims.append(Prim("rect", (lx, y + 42, lx + 8, y + 56), fill=PALETTE["pants"], owner=own, part="legs"))
        prims.append(Prim("rect", (lx - 1, y + 52, lx + 9, y + 56), fill=PALETTE["boots"], owner=own, part="legs"))
    # torso (+ arms) and optional vest
    prims.append(Prim("rrect", (x + 4, y + 19, x + 28, y + 43), fill=shirt, radius=4, owner=own, part="torso"))
    prims.append(Prim("rect", (x, y + 21, x + 5, y + 38), fill=shirt, owner=own, part="torso"))
    prims.append(Prim("rect", (x + 27, y + 21, x + 32, y + 38), fill=shirt, owner=own, part="torso"))
    if a.get("vest"):
        vc = VEST[str(a.get("vest_color", "orange"))]
        prims.append(Prim("rect", (x + 7, y + 19, x + 25, y + 43), fill=vc, outline=_shade(vc, 0.7), width=1, owner=own, part="torso"))
        prims.append(Prim("line", (x + 7, y + 27, x + 25, y + 27), fill="#f2f2f2", width=2))
        prims.append(Prim("line", (x + 7, y + 35, x + 25, y + 35), fill="#f2f2f2", width=2))
    # head: skin + hair, or a hard hat
    cx, cy = x + 16, y + 10
    prims.append(Prim("ellipse", (x + 7, y + 1, x + 25, y + 19), fill=PALETTE["skin"], outline=PALETTE["skin_dark"], width=1, owner=own, part="head"))
    if a.get("helmet"):
        hc = HELMET[str(a.get("helmet_color", "yellow"))]
        dome = [(cx + 10 * math.cos(math.radians(t)), cy - 10 * math.sin(math.radians(t))) for t in range(0, 181, 15)]
        prims.append(Prim("poly", tuple(v for p in dome for v in p), fill=hc, outline=_shade(hc, 0.6), width=1, owner=own, part="head"))
        prims.append(Prim("rect", (cx - 12, cy - 1, cx + 12, cy + 2), fill=_shade(hc, 0.82), owner=own, part="head"))
    else:
        hair = [(cx + 9 * math.cos(math.radians(t)), cy - 9 * math.sin(math.radians(t))) for t in range(10, 171, 20)]
        prims.append(Prim("poly", tuple(v for p in hair for v in p), fill=PALETTE["hair"], owner=own, part="head"))
    prims += _label(own, (x + 3, y - 16, x + 29, y - 3), o.label, size=12, bg=PALETTE["tag"])
    return prims


_BUILDERS = {"exit": _exit_prims, "zone": lambda o, s: _zone_prims(o), "forklift": lambda o, s: _forklift_prims(o),
             "pallet": lambda o, s: _pallet_prims(o), "cart": lambda o, s: _cart_prims(o),
             "spill": lambda o, s: _spill_prims(o), "sign": lambda o, s: _sign_prims(o),
             "worker": lambda o, s: _worker_prims(o)}


def build_prims(scene: SceneSpec) -> list[Prim]:
    prims = _floor_prims(scene)
    for o in sorted(scene.objects, key=lambda o: (o.z_index, o.object_id)):
        prims += _BUILDERS[o.kind](o, scene)
    return prims


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
_FONTS: dict[int, ImageFont.ImageFont] = {}


def _font(size: int) -> ImageFont.ImageFont:
    if size not in _FONTS:
        try:
            _FONTS[size] = ImageFont.load_default(size=size)
        except TypeError:       # very old Pillow: fixed-size bitmap font
            _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def _draw_pil(prims: Iterable[Prim], width: int, height: int) -> Image.Image:
    img = Image.new("RGB", (width * SS, height * SS), PALETTE["floor"])
    d = ImageDraw.Draw(img, "RGBA")
    for p in prims:
        fill, out = _rgba(p.fill, p.alpha), _rgba(p.outline, 1.0)
        lw = max(1, int(round(p.width * SS)))
        if p.shape in ("rect", "rrect"):
            box = [p.pts[0] * SS, p.pts[1] * SS, p.pts[2] * SS - 1, p.pts[3] * SS - 1]
            if p.shape == "rrect":
                d.rounded_rectangle(box, radius=p.radius * SS, fill=fill, outline=out, width=lw)
            else:
                d.rectangle(box, fill=fill, outline=out, width=lw)
        elif p.shape == "ellipse":
            d.ellipse([p.pts[0] * SS, p.pts[1] * SS, p.pts[2] * SS - 1, p.pts[3] * SS - 1], fill=fill, outline=out, width=lw)
        elif p.shape == "poly":
            pts = [(p.pts[i] * SS, p.pts[i + 1] * SS) for i in range(0, len(p.pts), 2)]
            d.polygon(pts, fill=fill)
            if out:
                d.line(pts + [pts[0]], fill=out, width=lw)
        elif p.shape == "line":
            d.line([p.pts[0] * SS, p.pts[1] * SS, p.pts[2] * SS, p.pts[3] * SS], fill=fill, width=lw)
        elif p.shape == "text":
            font = _font(p.size * SS)
            bb = d.textbbox((0, 0), p.text, font=font)
            tx = p.pts[0] * SS - (bb[2] - bb[0]) / 2 - bb[0]
            ty = p.pts[1] * SS - (bb[3] - bb[1]) / 2 - bb[1]
            d.text((tx, ty), p.text, font=font, fill=fill)
    return img.resize((width, height), Image.LANCZOS)


def _f(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _draw_svg(prims: Iterable[Prim], width: int, height: int) -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    for p in prims:
        fill = f'fill="{p.fill}"' if p.fill and p.shape != "line" else 'fill="none"'
        op = f' fill-opacity="{_f(p.alpha)}"' if p.alpha < 1 and p.shape != "line" else ""
        stroke = f' stroke="{p.outline}" stroke-width="{_f(p.width)}"' if p.outline else ""
        if p.shape in ("rect", "rrect"):
            rx = f' rx="{_f(p.radius)}"' if p.shape == "rrect" else ""
            out.append(f'<rect x="{_f(p.pts[0])}" y="{_f(p.pts[1])}" width="{_f(p.pts[2] - p.pts[0])}" '
                       f'height="{_f(p.pts[3] - p.pts[1])}"{rx} {fill}{op}{stroke}/>')
        elif p.shape == "ellipse":
            out.append(f'<ellipse cx="{_f((p.pts[0] + p.pts[2]) / 2)}" cy="{_f((p.pts[1] + p.pts[3]) / 2)}" '
                       f'rx="{_f((p.pts[2] - p.pts[0]) / 2)}" ry="{_f((p.pts[3] - p.pts[1]) / 2)}" {fill}{op}{stroke}/>')
        elif p.shape == "poly":
            pts = " ".join(f"{_f(p.pts[i])},{_f(p.pts[i + 1])}" for i in range(0, len(p.pts), 2))
            out.append(f'<polygon points="{pts}" {fill}{op}{stroke}/>')
        elif p.shape == "line":
            alpha = f' stroke-opacity="{_f(p.alpha)}"' if p.alpha < 1 else ""
            out.append(f'<line x1="{_f(p.pts[0])}" y1="{_f(p.pts[1])}" x2="{_f(p.pts[2])}" y2="{_f(p.pts[3])}" '
                       f'stroke="{p.fill}" stroke-width="{_f(p.width)}"{alpha}/>')
        elif p.shape == "text":
            out.append(f'<text x="{_f(p.pts[0])}" y="{_f(p.pts[1])}" text-anchor="middle" dominant-baseline="central" '
                       f'font-family="DejaVu Sans, Arial, Helvetica, sans-serif" font-weight="700" '
                       f'font-size="{p.size}" fill="{p.fill}">{escape(p.text)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def render_image(scene: SceneSpec) -> Image.Image:
    return _draw_pil(build_prims(scene), scene.width, scene.height)


def render_png_bytes(scene: SceneSpec) -> bytes:
    buf = io.BytesIO()
    render_image(scene).save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def render_svg(scene: SceneSpec) -> str:
    return _draw_svg(build_prims(scene), scene.width, scene.height)


def png_sha256(scene: SceneSpec) -> str:
    return sha256_hex(render_png_bytes(scene))


def renderer_signature() -> str:
    return f"{RENDERER_VERSION}+pillow{PIL.__version__}"


def render_scene(scene: SceneSpec, output_path: Path) -> RenderArtifact:
    """Write PNG and SVG siblings. ``output_path`` (.svg or .png) selects the canonical file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_path.with_suffix(".png")
    svg_path = output_path.with_suffix(".svg")
    png = render_png_bytes(scene)
    svg = render_svg(scene)
    png_path.write_bytes(png)
    svg_path.write_text(svg, encoding="utf-8")
    canonical = svg_path if output_path.suffix.lower() == ".svg" else png_path
    sha = sha256_hex(svg) if canonical == svg_path else sha256_hex(png)
    return RenderArtifact(canonical, png_path, svg_path, renderer_signature(), sha, sha256_hex(png))


def overlay_evidence(img: Image.Image, scene: SceneSpec, object_ids: Iterable[str],
                     color: str = "#e11d48") -> Image.Image:
    """Dashboard-only: outline evidence objects. Never used for images sent to models."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    for oid in object_ids:
        try:
            r = scene.get(oid).bbox.rect()
        except KeyError:
            continue
        d.rectangle([r[0] - 3, r[1] - 3, r[2] + 2, r[3] + 2], outline=color, width=3)
    return out


# --------------------------------------------------------------------------- #
# Pixel-exact visibility from a segmentation id-map
# --------------------------------------------------------------------------- #
Visibility = dict[str, dict[str, float]]
_VIS_CACHE: dict[str, Visibility] = {}


def _draw_solid(d: ImageDraw.ImageDraw, p: Prim, fill) -> None:
    if p.shape in ("rect", "rrect"):
        box = [p.pts[0], p.pts[1], p.pts[2] - 1, p.pts[3] - 1]
        if p.shape == "rrect":
            d.rounded_rectangle(box, radius=p.radius, fill=fill)
        else:
            d.rectangle(box, fill=fill)
    elif p.shape == "ellipse":
        d.ellipse([p.pts[0], p.pts[1], p.pts[2] - 1, p.pts[3] - 1], fill=fill)
    elif p.shape == "poly":
        d.polygon([(p.pts[i], p.pts[i + 1]) for i in range(0, len(p.pts), 2)], fill=fill)
    elif p.shape == "text" and p.hit:
        d.rectangle([p.hit[0], p.hit[1], p.hit[2] - 1, p.hit[3] - 1], fill=fill)


def visibility(scene: SceneSpec) -> Visibility:
    """``{object_id: {part: visible_fraction, "__all__": fraction_of_body_parts}}``."""
    key = scene.content_hash()
    if key in _VIS_CACHE:
        return _VIS_CACHE[key]
    prims = [p for p in build_prims(scene) if p.part]
    keys: list[tuple[str, str]] = []
    for p in prims:
        k = (p.owner, p.part)
        if k not in keys:
            keys.append(k)
    color_of = {k: (i % 256, i // 256, 7) for i, k in enumerate(keys, start=1)}
    idmap = Image.new("RGB", (scene.width, scene.height), (0, 0, 0))
    d = ImageDraw.Draw(idmap)
    for p in prims:
        _draw_solid(d, p, color_of[(p.owner, p.part)])
    seen = {c: n for n, c in (idmap.getcolors(maxcolors=1_000_000) or [])}

    labels = {}
    for p in prims:
        if p.part == "label":
            labels.setdefault(p.owner, []).append(p)
    # Solo areas: draw each owner's parts alone, in order, so a part's own later siblings (a label tag
    # on its body, a torso over the top of the legs) never count as occlusion by *other* objects.
    by_owner: dict[str, list[Prim]] = {}
    for p in prims:
        by_owner.setdefault(p.owner, []).append(p)
    result: Visibility = {}
    sums: dict[str, list[float]] = {}
    for owner, plist in by_owner.items():
        parts = list(dict.fromkeys(p.part for p in plist))
        solo = Image.new("L", (scene.width, scene.height), 0)
        sd = ImageDraw.Draw(solo)
        for p in plist:
            _draw_solid(sd, p, parts.index(p.part) + 1)
        hist = solo.histogram()
        for idx, part in enumerate(parts, start=1):
            total = hist[idx]
            vis = seen.get(color_of[(owner, part)], 0)
            frac = min(1.0, vis / total) if total else 0.0
            result.setdefault(owner, {})[part] = round(frac, 4)
            if part != "label":
                acc = sums.setdefault(owner, [0.0, 0.0])
                acc[0] += min(vis, total)
                acc[1] += total
    for owner, (v, t) in sums.items():
        result[owner]["__all__"] = round(v / t, 4) if t else 0.0
    _VIS_CACHE[key] = result
    return result
