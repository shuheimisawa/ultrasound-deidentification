"""Moves the upper border of a proposed region outward, as long as tissue can be seen right behind it.

The shape comes from a map of 256 pixels, so its border can lie a few pixels inside the scan. At the lower end this
costs next to nothing. At the upper one it cuts off what lies directly below the probe: the tip of a sector, or the
pleura in a scan of the lung. A curved border also cuts into a scan that begins with a straight line.

A region that is slightly too large there is the smaller mistake: text is searched for in the whole picture, and a
person reviews the region.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ultrasound_deidentification._slicer.image_area import (
    CORNERS,
    SECOND,
    STRETCH,
    WINDOW,
    Corners,
    as_scanned,
    as_stretched,
    corners_to_fan,
    fan_corners,
    is_pointed,
    is_upright,
    is_upside_down,
    rectangle_corners,
    turned_over,
    with_tip,
)
from ultrasound_deidentification.geometry import Fan

VISIBLE = 12  # gray levels by which tissue is brighter than the screen beside it
SCREEN = 30  # gray level: the screen is at most so bright
GAP = 2  # so many steps in a row without tissue, and the scan has ended
IN_FILE = 0.2  # share of a border that has to lie in the file
# Share of the border behind which there has to be tissue, and how far it can move: a share of the picture's width for
# the sides, of the scan's depth for the others. A scale or a line beside the scan covers less, or ends the search
SIDE, SIDE_MOST = 0.25, 0.012
TOP, TOP_MOST = 0.04, 0.05
FLAT = 0.1  # the same as TOP for a rectangle: its upper border is as straight as the lines that a screen draws
TIP, TIP_MOST = 0.3, 0.02
UPPER = 0.03, 0.6  # the part of the sides that is looked at, from the upper to the lower end
PLACES = 300  # that are looked at along a border
NARROW, WIDE = 0.05, 1.4  # half the opening in radians. Of other fans, only the arc is moved: their sides are one line
FARTHEST = 0.1  # share of the lower radius: a tip that would move farther stays, as its sides are nearly parallel


def with_whole_top(corners: Corners | None, picture: np.ndarray) -> Corners | None:
    """The same region with an upper border behind which no tissue can be seen. `picture`: uint8 (H, W), of a video the
    brightest value of every pixel."""
    if corners is None:
        return None
    middle = (len(picture) - 1) / 2
    if is_upside_down(corners):
        return turned_over(with_whole_top(turned_over(corners, middle), picture[::-1].copy()), middle)
    unit = max(1.0, picture.shape[1] / 1000)
    if is_upright(corners):
        return _rectangle(corners, picture, unit)
    fan = corners_to_fan(as_scanned(corners))
    return corners if fan is None else _fan(corners, fan, picture, unit)


def _rectangle(corners: Corners, picture: np.ndarray, unit: float) -> Corners:
    xs, ys = zip(*(corners[name] for name in CORNERS))
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    if top <= 0:
        return corners
    x = np.linspace(left, right, PLACES)[None]
    up = _tissue(lambda away: (x, round(top) - away), corners, picture, FLAT, TOP_MOST * (bottom - top) / unit, unit)
    if not up:
        return corners
    return {**corners, **rectangle_corners(left, max(0.0, top - up), right, bottom)}


def _fan(corners: Corners, fan: Fan, picture: np.ndarray, unit: float) -> Corners:
    left, right, far = fan.angle_min, fan.angle_max, fan.r_max
    near = 0.0 if (pointed := is_pointed(corners, picture.shape)) else fan.r_min
    tip = np.array([fan.apex_x, fan.apex_y])
    if NARROW < (half := (right - left) / 2) < WIDE:
        r = np.linspace(*(near + share * (far - near) for share in UPPER), PLACES)[None]
        moved = []
        for angle, way in ((left, -1), (right, 1)):
            sin, cos = math.sin(angle), math.cos(angle)

            def beside(away: np.ndarray, sin: float = sin, cos: float = cos, way: int = way) -> tuple:
                return tip[0] + r * sin + way * away * cos, tip[1] + r * cos - way * away * sin

            moved.append(_tissue(beside, corners, picture, SIDE, SIDE_MOST * picture.shape[1] / unit, unit))
        if pointed:
            sin, cos = math.sin((left + right) / 2), math.cos((left + right) / 2)
            across = np.arange(-2, 3)[None] * unit

            def above(away: np.ndarray) -> tuple:
                return tip[0] - away * sin + across * cos, tip[1] - away * cos - across * sin

            up = _tissue(above, corners, picture, TIP, TIP_MOST * far / unit, unit)
            moved = [max(each, up * math.sin(half)) for each in moved]
        # The place where the two moved sides meet
        outward = np.array([[-math.cos(left), math.sin(left)], [math.cos(right), -math.sin(right)]])
        way = np.linalg.solve(outward, np.array(moved))
        if (up := float(np.linalg.norm(way))) <= FARTHEST * far:
            tip, near, far = tip + way, near + up if near else 0.0, far + up
    if near:
        angles = np.linspace(left, right, PLACES + 2)[None, 1:-1]

        def behind(away: np.ndarray) -> tuple:
            r = np.maximum(0, near - away)
            return tip[0] + r * np.sin(angles), tip[1] + r * np.cos(angles)

        near = max(0.0, near - _tissue(behind, corners, picture, TOP, TOP_MOST * (far - near) / unit, unit))
    found = fan_corners(Fan(float(tip[0]), float(tip[1]), left, right, near, far))
    found = as_stretched(with_tip(found) if pointed else found, corners.get(STRETCH))
    return found | {name: corners[name] for name in (*WINDOW, SECOND) if name in corners}


def _tissue(places, corners: Corners, picture: np.ndarray, share: float, most: float, unit: float) -> float:
    """How far, in pixels, there is tissue behind a border. 0 if it has no end within `most` steps.

    `places`: from distances (n, 1) to the places x, y (n, m) that lie so far behind it, in the picture as scanned.
    """
    steps = max(4, int(most))
    x, y = np.broadcast_arrays(*places(np.arange(1, 2 * steps + 1)[:, None] * unit))
    x = x * (corners[STRETCH][0] if STRETCH in corners else 1.0)
    # Of two pictures, the one that shows more counts. The other one is often dark
    ways = [(0.0, 0.0), corners[SECOND]] if SECOND in corners else [(0.0, 0.0)]
    return unit * max(_steps(_levels(picture, x + across, y + down), share) for across, down in ways)


def _steps(levels: np.ndarray, share: float) -> int:
    """`levels`: gray levels (2 * steps, m), farther behind the border from row to row, NaN outside the file."""
    steps = len(levels) // 2
    near, beyond = levels[:steps], levels[steps:]
    screen = min(SCREEN, float(np.nanmedian(beyond))) if np.isfinite(beyond).any() else 0.0
    in_file, last = np.isfinite(near).sum(1), 0
    seen = (np.nan_to_num(near) > screen + VISIBLE).sum(1) >= share * np.maximum(1, in_file)
    for step, is_tissue in enumerate(seen & (in_file >= IN_FILE * near.shape[1]), 1):
        if is_tissue:
            last = step
        elif step - last > GAP:
            return last
    return 0 if last > steps - GAP else last


def _levels(picture: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    height, width = picture.shape
    level = cv2.remap(picture, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
    level[(x < 0) | (y < 0) | (x > width - 1) | (y > height - 1)] = np.nan
    return level
