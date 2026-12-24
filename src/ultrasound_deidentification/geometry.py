"""Geometry of the ultrasound image: detects the sector, resamples it to beam space, and maps results back.

A curvilinear or phased-array probe produces a sector. In beam space, each column is one beam and each row one depth,
with the probe at the top. A linear probe produces a rectangle, which is used without resampling. Pixel x points right
and y points down; angles are in radians, measured from straight down, positive to the right. A sector that is upside
down, with the probe at the lower end, has angles around half a circle.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from ultrasound_deidentification.config import Fan
from ultrasound_deidentification.tables import read_rows, write_table

FIT_SIZE = 400  # px, longest image side during fitting: enough for a stable fit and keeps it to a few milliseconds
TIP = (
    10  # px at FIT_SIZE; a narrower top is a point. It was 3 to 6 in 1,000 heart videos, 68 or more with curved probes
)
MIN_OPENING, MAX_OPENING = math.radians(15), math.radians(150)
WIDEST = 1.5 * math.pi  # no probe sees more than this; those for the inside of the body see more than half a circle
MAX_TILT = math.radians(3)  # real fans are symmetric about the vertical to well under a degree
MIN_INSIDE = 0.97  # share of the visible picture that must lie inside the fitted fan
MIN_OVERLAP = 0.75  # IoU of the outlines; lower than MIN_INSIDE because shadow can hide a good part of a true fan
HALF_HIDDEN = 0.6, 0.99  # also enough: less overlap, if next to nothing of the picture lies outside

DARK_SCREEN = 40  # 0..255; brighter corners belong to the empty screen only if they are even, which tissue never is
EVEN = 8  # grey levels between the darkest and the brightest tenth of a corner

# The fans of a folder of pictures. Single frames of a video can be too dark at the sides to find the fan in them, and a
# fan that jumps from frame to frame would move the tissue on the beam grid.
FANS_FILE = "fans.csv"
FAN_COLUMNS = ("file", "apex_x", "apex_y", "left_angle_degrees", "right_angle_degrees", "top_radius", "bottom_radius")


def write_fans(path: Path, fans: dict[str, Fan]) -> None:
    """Write fans.csv: one line for each file, in pixels and degrees."""
    write_table(
        path,
        FAN_COLUMNS,
        [
            dict(
                zip(
                    FAN_COLUMNS,
                    (
                        file,
                        *(
                            f"{value:.3f}"
                            for value in (
                                fan.apex_x,
                                fan.apex_y,
                                math.degrees(fan.angle_min),
                                math.degrees(fan.angle_max),
                                fan.r_min,
                                fan.r_max,
                            )
                        ),
                    ),
                )
            )
            for file, fan in sorted(fans.items())
        ],
    )


def read_fans(path: Path) -> dict[str, Fan]:
    """The fans of a folder: file as the table names it -> fan. Lines that hold no usable fan are passed over."""
    header, rows = read_rows(path) if path.exists() else ([], [])
    fans = {}
    for row in rows if set(FAN_COLUMNS) <= set(header) else ():
        try:
            x, y, left, right, top, bottom = (float(row[name]) for name in FAN_COLUMNS[1:])
        except ValueError:
            continue
        fan = Fan(x, y, math.radians(left), math.radians(right), top, bottom)
        if 0 < fan.opening < WIDEST and 0 <= top < bottom < math.inf and math.isfinite(x + y):
            fans[row["file"]] = fan
    return fans


def narrowest_top(shape: tuple[int, int]) -> float:
    """Width in pixels below which the top of a fan counts as a point: there, all beams of a phased array start."""
    return TIP * max(1.0, max(shape) / FIT_SIZE)


def render_fan(fan: Fan, shape: tuple[int, int], stretch: float = 1.0) -> np.ndarray:
    """Pixels covered by the fan, as a bool array of the given (H, W). `stretch`: the width of the image, as a share of
    the width in which the arcs of the fan are circles."""
    angle, radius = polar(fan, shape, stretch)
    return (angle >= fan.angle_min) & (angle <= fan.angle_max) & (radius >= fan.r_min) & (radius <= fan.r_max)


def fit_fan(image: np.ndarray) -> Fan | None:
    """Find the fan in an image (H, W, 0..255). None means there is no convincing fan, e.g. a linear probe."""
    scale = min(1.0, FIT_SIZE / max(image.shape))
    if round(min(image.shape) * scale) < 1:
        return None  # a long line of pixels, of which nothing is left at the size of the search
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    visible = _visible_picture(small)
    if visible is None:
        return None
    sides = _side_lines(visible)
    if sides is None:
        return None
    (slope_l, x_l), (slope_r, x_r) = sides  # x = slope * y + x0
    angle_min, angle_max = math.atan(slope_l), math.atan(slope_r)
    if not MIN_OPENING <= angle_max - angle_min <= MAX_OPENING:
        return None
    apex_y = (x_r - x_l) / (slope_l - slope_r)
    apex_x = slope_l * apex_y + x_l

    ys, xs = np.nonzero(visible)
    radius, angle = np.hypot(xs - apex_x, ys - apex_y), np.arctan2(xs - apex_x, ys - apex_y)
    r_max = float(np.percentile(radius, 99.8))
    # The probe surface is taken from the middle beams: the outer ones often have poor skin contact and start dark.
    position = (angle - angle_min) / (angle_max - angle_min)
    starts = [radius[(position >= a) & (position < a + 0.05)] for a in np.arange(0.25, 0.75, 0.05)]
    starts = [s.min() for s in starts if s.size]
    if not starts:
        return None
    r_min = max(0.0, float(np.median(starts)) - 1)
    if 2 * r_min * math.sin((angle_max - angle_min) / 2) < narrowest_top(small.shape):
        r_min = 0.0  # `_visible_picture` loses what is as thin as the end of a pointed fan
    if r_max - r_min < 0.2 * min(small.shape):
        return None

    fan = Fan(apex_x, apex_y, angle_min, angle_max, r_min, r_max)
    if not _matches(render_fan(fan, small.shape), visible):
        return None
    # +0.5 / -0.5: pixel centres, so that shrinking and enlarging do not shift the fan
    return Fan(
        (apex_x + 0.5) / scale - 0.5, (apex_y + 0.5) / scale - 0.5, angle_min, angle_max, r_min / scale, r_max / scale
    )


def as_shape(size: int | tuple[int, int]) -> tuple[int, int]:
    """Rows and columns of a grid. One number means a square."""
    return (size, size) if isinstance(size, int) else size


def to_beams(image: np.ndarray, fan: Fan, size: int | tuple[int, int], nearest: bool = False) -> np.ndarray:
    """Fan image (H, W) -> beam grid of this size: rows = depth, columns = beam angle, left stays left."""
    rows, columns = as_shape(size)
    # An image is sampled finer than the grid and then averaged; picking single pixels would alias the speckle.
    fine = [n if nearest else n * max(1, math.ceil((fan.r_max - fan.r_min) / n)) for n in (rows, columns)]
    down, across = ((np.arange(n, dtype=np.float32) + 0.5) / n for n in fine)
    radius = (fan.r_min + down * (fan.r_max - fan.r_min))[:, None]
    angle = (fan.angle_min + across * fan.opening)[None, :]
    map_x = (fan.apex_x + radius * np.sin(angle)).astype(np.float32)
    map_y = (fan.apex_y + radius * np.cos(angle)).astype(np.float32)
    beams = cv2.remap(image, map_x, map_y, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    return beams if beams.shape == (rows, columns) else cv2.resize(beams, (columns, rows), interpolation=cv2.INTER_AREA)


def polar(fan: Fan, shape: tuple[int, int], stretch: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Angle in radians and distance from the tip of the fan for every pixel of an image (H, W)."""
    ys, xs = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    dx, dy = xs / stretch - fan.apex_x, ys - fan.apex_y
    angle, middle = np.arctan2(dx, dy), (fan.angle_min + fan.angle_max) / 2
    # The angles start anew opposite the fan, and not straight above its tip: there lies a fan that is upside down
    angle += 2 * math.pi * ((angle < middle - math.pi).astype(np.float32) - (angle > middle + math.pi))
    return angle, np.hypot(dx, dy)


def _visible_picture(image: np.ndarray) -> np.ndarray | None:
    level = cv2.medianBlur(np.clip(image, 0, 255).astype(np.uint8), 3).astype(np.float32)
    # Many scanners export a dark grey screen, not a black one. A fan never reaches both top corners of the image.
    size = max(3, min(level.shape) // 40)
    corners = level[:size, :size], level[:size, -size:]
    screen = min(np.median(corner) for corner in corners)
    if screen > DARK_SCREEN and any(np.ptp(np.percentile(corner, (10, 90))) > EVEN for corner in corners):
        return None  # the picture fills the whole image
    # abs: fluid inside the fan can be darker than the screen around it
    bright = (np.abs(level - screen) > 4).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, regions, stats, _ = cv2.connectedComponentsWithStats(bright)
    # Every sizeable piece, not only the largest: a deep shadow can cut the fan in two. Text and markers are smaller.
    keep = stats[:, cv2.CC_STAT_AREA] > 0.02 * bright.size
    keep[0] = False  # region 0 is the screen
    picture = keep[regions].astype(np.uint8)
    return picture if picture.mean() > 0.05 else None


def _side_lines(visible: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]] | None:
    # Each side is (slope, x0) of x = slope * y + x0
    rows = np.flatnonzero(visible.any(1))
    # The lowest rows belong to the far arc, not to the sides
    rows = rows[rows < rows[0] + 0.7 * (rows[-1] - rows[0])]
    width = visible.shape[1]
    margin = max(3, width // 50)  # a side cut off by the image border says nothing about the fan
    edges, lines = [], []
    for edge, outward in ((visible[rows].argmax(1), -1), (width - 1 - visible[rows][:, ::-1].argmax(1), 1)):
        free = (edge >= margin) & (edge < width - margin)
        y, x = rows[free].astype(float), edge[free].astype(float)
        if len(y) < max(10, 0.15 * len(rows)):
            return None
        edges.append((y, x))
        lines.append(_robust_line(y, x, outward))
    (slope_l, x_l, support_l), (slope_r, x_r, support_r) = lines
    if abs(math.atan(slope_l) + math.atan(slope_r)) / 2 > MAX_TILT:
        # Shadow hid one side. Mirror the better one and push it out to where the picture ends.
        if support_l >= support_r:
            slope_r = -slope_l
            x_r = float(np.percentile(edges[1][1] - slope_r * edges[1][0], 95))
        else:
            slope_l = -slope_r
            x_l = float(np.percentile(edges[0][1] - slope_l * edges[0][0], 5))
    return (slope_l, x_l), (slope_r, x_r)


def _robust_line(y: np.ndarray, x: np.ndarray, outward: int) -> tuple[float, float, int]:
    # Returns slope, x0 and the number of points on the line; `outward` is -1 or 1, the direction away from the fan
    rng = np.random.default_rng(0)  # fixed: the same image must always give the same fan
    first, second = rng.integers(0, len(y), (2, 400))
    keep = y[first] != y[second]
    first, second = first[keep], second[keep]
    slope = (x[first] - x[second]) / (y[first] - y[second])
    offset = x[first] - slope * y[first]
    error = outward * (x - (slope[:, None] * y + offset[:, None]))  # > 0: picture found outside the line
    # Dark tissue makes the visible edge fall short of the true side, but nothing should lie beyond it
    score = (np.abs(error) < 1.5).sum(1) - (error > 3).sum(1)
    near = np.abs(error[np.argmax(score)]) < 1.5
    slope, offset = np.polyfit(y[near], x[near], 1)
    return float(slope), float(offset), int(near.sum())


def _matches(fan_mask: np.ndarray, visible: np.ndarray) -> bool:
    if not fan_mask.any():
        return False
    # Outlines are compared, because dark tissue leaves holes in the visible picture
    fan_outline, outline = _filled_hull(fan_mask), _filled_hull(visible)
    overlap = (fan_outline & outline).sum() / (fan_outline | outline).sum()
    tolerant = cv2.dilate(fan_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inside = tolerant[visible > 0].mean()
    return bool(any(overlap >= least and inside >= share for least, share in ((MIN_OVERLAP, MIN_INSIDE), HALF_HIDDEN)))


def _filled_hull(mask: np.ndarray) -> np.ndarray:
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8))), 1)
    return hull > 0
