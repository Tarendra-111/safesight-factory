"""Pure rectangle helpers. A rect is ``(x0, y0, x1, y1)`` with x1/y1 exclusive.

Negative inflation can collapse a rect; collapsed rects are *empty* (they intersect
nothing and contain no point), never an error. This keeps tolerance sweeps total.
"""
from __future__ import annotations

Rect = tuple[int, int, int, int]


def is_empty(r: Rect) -> bool:
    return r[2] <= r[0] or r[3] <= r[1]


def inflate(r: Rect, d: int) -> Rect:
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)


def intersects(a: Rect, b: Rect) -> bool:
    """True when the rects share positive area (touching edges do not count)."""
    if is_empty(a) or is_empty(b):
        return False
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def overlap_area(a: Rect, b: Rect) -> int:
    if not intersects(a, b):
        return 0
    return (min(a[2], b[2]) - max(a[0], b[0])) * (min(a[3], b[3]) - max(a[1], b[1]))


def contains_point(r: Rect, px: float, py: float) -> bool:
    if is_empty(r):
        return False
    return r[0] <= px <= r[2] and r[1] <= py <= r[3]


def contains_rect(outer: Rect, inner: Rect) -> bool:
    if is_empty(outer) or is_empty(inner):
        return False
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def gap(a: Rect, b: Rect) -> int:
    """Chebyshev gap between two rects; 0 when they touch or overlap."""
    dx = max(0, a[0] - b[2], b[0] - a[2])
    dy = max(0, a[1] - b[3], b[1] - a[3])
    return max(dx, dy)


def center(r: Rect) -> tuple[float, float]:
    return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
