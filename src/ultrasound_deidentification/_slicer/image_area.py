"""The part of the picture to keep: propose it, and turn its corners into pixels."""

from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np

from ultrasound_deidentification.geometry import Fan, fit_fan, narrowest_top, render_fan

CORNERS = ("upper_left", "upper_right", "lower_left", "lower_right")
# Some scanners show a fan in a window that is narrower, and cut it off straight. Then the corners of that window are
# there as well: its first and its last pixel. They are no ends of the fan, and they cannot be moved.
WINDOW = ("window_upper_left", "window_lower_right")
# Some screens show two pictures of the same size beside each other. Then the corners are those of the first one, and
# this is the way from there to the second one.
SECOND = "second_image"
# Some files were made narrower or wider than the picture was, for example a wide screen that was saved as 4:3. The arcs
# of a fan are then parts of ellipses. This is (width that is left of 1, 1), and without it the arcs are circles.
STRETCH = "stretch"
Corners = dict[str, tuple[float, float]]  # name -> (x, y) in pixels; a pointed fan has both upper corners at one place

BRIGHT = 8  # grey level above which a pixel counts as picture
MOVING = 2.0  # standard deviation over time, grey levels
FILLS_FRAME = 0.9  # share of width and height: the file is already cropped to the picture
SMALLEST = 0.03  # share of the image; smaller parts are no ultrasound picture
TEXT_SHARE = 0.12  # text boxes cover more than this of a title bar or menu, and next to nothing of tissue
BAR_SHAPE = 5  # a bar is at least this much longer than high ...
PLAIN_SHARE = 0.7  # ... and in this share of its pixels no different from the pixel to the left
SMALLEST_REST = 0.004  # share of the image; smaller pieces above or below the picture are left alone
INWARD, OUTWARD = 0.03, 0.3  # share of the picture's width by which a piece may stop short of its sides or reach beyond
OPPOSITE = math.cos(math.radians(20))  # sides within 20 degrees of one straight line
WIDE_TOP = 0.25  # of the way from the tip to the far arc: about where the picture of a curved probe begins


def find_picture(
    brightest: np.ndarray, variation: np.ndarray | None, text: Iterable[tuple[int, int, int, int]] = ()
) -> np.ndarray:
    """Rough outline (H, W) bool of the ultrasound picture, from the brightest value and the variation over time.

    `text`: boxes with text. Title bars and menus are passed over; if nothing else is there, the outline is empty.
    """
    size = max(3, round(min(brightest.shape) / 100)) | 1
    if variation is not None and (moving := variation > MOVING).mean() > 0.01:
        # Text, logos and scale bars stand still and drop out
        found = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3 * size, 3 * size), np.uint8))
    else:
        found = (brightest > BRIGHT).astype(np.uint8)
    found = cv2.morphologyEx(found, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(found, connectivity=8)
    written = np.zeros(brightest.shape, bool)
    for x0, y0, x1, y1 in text:
        written[y0:y1, x0:x1] = True
    for k in 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA]):
        if stats[k, cv2.CC_STAT_AREA] < SMALLEST * brightest.size:
            break
        part, outline = labels == k, np.zeros(brightest.shape, np.uint8)
        cv2.fillConvexPoly(outline, cv2.convexHull(cv2.findNonZero(part.astype(np.uint8))), 1)
        if written[outline > 0].mean() <= TEXT_SHARE and not _is_bar(brightest, part, stats[k]):
            return _with_rest(brightest, labels, stats, k, outline > 0, written)
    return np.zeros(brightest.shape, bool)


def _with_rest(
    brightest: np.ndarray, labels: np.ndarray, stats: np.ndarray, main: int, outline: np.ndarray, written: np.ndarray
) -> np.ndarray:
    # Fluid is black: an eye, a bladder or a cyst can cut one picture into pieces that lie above each other. The tissue
    # in front of an eye is wider than the picture behind it, so a piece may reach beyond the sides of the main picture.
    # One that stops short of them is more likely a header.
    columns = np.flatnonzero(outline.any(0))
    left, right = columns[0], columns[-1]
    width = right - left + 1
    for k in 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA]):
        if k == main or stats[k, cv2.CC_STAT_AREA] < SMALLEST_REST * brightest.size:
            continue
        start = stats[k, cv2.CC_STAT_LEFT]
        end = start + stats[k, cv2.CC_STAT_WIDTH] - 1
        if not (
            -OUTWARD * width <= start - left <= INWARD * width and -INWARD * width <= end - right <= OUTWARD * width
        ):
            continue
        part = labels == k
        if _is_bar(brightest, part, stats[k]):
            continue
        # The proposal becomes a rectangle, so its whole box counts. A missing piece is easier to notice than a name.
        if not (written & _upright_box(outline | part) & ~_upright_box(outline)).any():
            outline = outline | part
    return outline


def _upright_box(area: np.ndarray) -> np.ndarray:
    rows, columns = np.flatnonzero(area.any(1)), np.flatnonzero(area.any(0))
    box = np.zeros(area.shape, bool)
    box[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1] = True
    return box


def _is_bar(level: np.ndarray, part: np.ndarray, stats: np.ndarray) -> bool:
    width, height = stats[cv2.CC_STAT_WIDTH], stats[cv2.CC_STAT_HEIGHT]
    plain = np.abs(np.diff(level.astype(np.int16), axis=1, prepend=-99)) <= 1
    return max(width, height) > BAR_SHAPE * min(width, height) and plain[part].mean() > PLAIN_SHARE


def propose_corners(
    brightest: np.ndarray, region: np.ndarray, text: Iterable[tuple[int, int, int, int]] = ()
) -> Corners | None:
    """Corners of the area to keep. None for the whole image, or if nothing was recognised: then `region` is empty.

    `text`: boxes (x0, y0, x1, y1) with text.
    """

    def alone() -> Fan | None:  # without everything beside the picture, such as a light title bar
        return fit_fan(np.where(region, brightest, 0).astype(np.uint8))

    def boxes_in(fan: Fan) -> int:
        inside = area_pixels(fan_corners(fan), region.shape)
        return sum(inside[y0:y1, x0:x1].mean() > 0.3 for x0, y0, x1, y1 in text)

    fan = fit_fan(brightest)
    if fan and (n := boxes_in(fan)) and (smaller := alone()) and boxes_in(smaller) < n:
        fan = smaller  # a menu below the picture was taken for its lower end
    if fan := fan or alone():
        return fan_corners(fan)
    if not region.any():
        return None
    h, w = region.shape
    rows, columns = np.flatnonzero(region.any(1)), np.flatnonzero(region.any(0))
    top, bottom, left, right = rows[0], rows[-1], columns[0], columns[-1]
    if right - left >= FILLS_FRAME * w and bottom - top >= FILLS_FRAME * h:
        return None
    return rectangle_corners(left, top, right, bottom)


def rectangle_corners(left: float, top: float, right: float, bottom: float) -> Corners:
    """Corners of an upright rectangle. All four sides belong to it."""
    points = ((left, top), (right, top), (left, bottom), (right, bottom))
    return {name: (float(x), float(y)) for name, (x, y) in zip(CORNERS, points)}


def fan_corners(fan: Fan) -> Corners:
    """The four ends of the two straight sides of a fan."""
    ends = (
        (fan.angle_min, fan.r_min),
        (fan.angle_max, fan.r_min),
        (fan.angle_min, fan.r_max),
        (fan.angle_max, fan.r_max),
    )
    return {
        name: (fan.apex_x + r * math.sin(angle), fan.apex_y + r * math.cos(angle))
        for name, (angle, r) in zip(CORNERS, ends)
    }


def corners_to_fan(corners: Corners) -> Fan | None:
    """The fan whose sides end at the corners. None if they do not lead away from one tip, as for a linear probe.

    Probes for the inside of the body see more than half a circle. Their sides then point upwards. A fan that is upside
    down is something else: its left side is on the right.
    """
    if is_upside_down(corners):
        fan = corners_to_fan({name: (-corners[name][0], -corners[name][1]) for name in CORNERS})
        return fan and Fan(
            -fan.apex_x, -fan.apex_y, fan.angle_min + math.pi, fan.angle_max + math.pi, fan.r_min, fan.r_max
        )
    upper_left, upper_right, lower_left, lower_right = (np.array(corners[name], float) for name in CORNERS)
    left, right = lower_left - upper_left, lower_right - upper_right
    lengths = np.linalg.norm(left) * np.linalg.norm(right)
    if lower_left[0] >= lower_right[0] or not lengths:
        return None
    if left @ right < -OPPOSITE * lengths:
        apex = _tip_between(upper_left, upper_right, lower_left, lower_right)
    else:
        cross = left[0] * right[1] - left[1] * right[0]
        if abs(cross) < 1e-6 * lengths:
            return None
        gap = upper_right - upper_left
        apex = upper_left + left * (gap[0] * right[1] - gap[1] * right[0]) / cross
    if any((end - apex) @ side <= 0 for end, side in ((lower_left, left), (lower_right, right))):
        return None  # the sides meet below: the area becomes narrower on its way down

    def radius(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - apex) + np.linalg.norm(b - apex)) / 2

    angles = [math.atan2(*(point - apex)) for point in (lower_left, lower_right)]
    return Fan(
        float(apex[0]), float(apex[1]), *angles, radius(upper_left, upper_right), radius(lower_left, lower_right)
    )


def _tip_between(
    upper_left: np.ndarray, upper_right: np.ndarray, lower_left: np.ndarray, lower_right: np.ndarray
) -> np.ndarray:
    """The tip of a fan whose sides point in opposite directions. They are nearly one line, so the place where they
    cross says little. But the tip is also as far from the left corners as from the right ones."""
    lines = []  # each as a direction at a right angle to it, and a point on it
    for start, end in ((upper_left, lower_left), (upper_right, lower_right)):
        along = (end - start) / np.linalg.norm(end - start)
        lines.append((np.array([-along[1], along[0]]), end))
    for one, other in ((lower_left, lower_right), (upper_left, upper_right)):
        if (apart := np.linalg.norm(other - one)) > 1:  # not in a pointed fan
            lines.append(((other - one) / apart, (one + other) / 2))
    across = np.array([direction for direction, _ in lines])
    return np.linalg.lstsq(across, np.array([direction @ point for direction, point in lines]), rcond=None)[0]


def names_in(corners: Corners) -> list[str]:
    """What there is to know about this area: its corners, and WINDOW, SECOND and STRETCH if it has them."""
    return [
        *CORNERS,
        *(WINDOW if is_cut_off(corners) else ()),
        *(name for name in (SECOND, STRETCH) if name in corners),
    ]


def is_cut_off(corners: Corners) -> bool:
    """Whether the scanner has cut off this fan straight."""
    return all(name in corners for name in WINDOW)


def without_window(corners: Corners) -> Corners:
    """The whole fan, also where the scanner has cut it off."""
    return {name: point for name, point in corners.items() if name not in WINDOW}


def as_scanned(corners: Corners) -> Corners:
    """The corners of a stretched fan as they were before: there, its arcs are circles."""
    narrower = corners[STRETCH][0] if STRETCH in corners else 1.0
    return {name: (x / narrower, y) for name, (x, y) in corners.items() if name != STRETCH}


def as_stretched(corners: Corners, stretch: tuple[float, float] | None) -> Corners:
    """The way back from `as_scanned`."""
    if stretch is None:
        return corners
    return {name: (x * stretch[0], y) for name, (x, y) in corners.items()} | {STRETCH: stretch}


def is_upside_down(corners: Corners) -> bool:
    """Whether the probe is at the lower end. All names are as if the picture was turned by half a circle: the upper
    corners are those at the probe, and the left side is on the right."""
    return corners["lower_left"][0] > corners["lower_right"][0]


def turned_over(corners: Corners, middle: float) -> Corners:
    """The same area upside down, mirrored at the row `middle`."""
    other = dict(zip(CORNERS, (CORNERS[1], CORNERS[0], CORNERS[3], CORNERS[2])))
    turned = {name: (corners[other[name]][0], 2 * middle - corners[other[name]][1]) for name in CORNERS}
    if is_cut_off(corners):
        (left, top), (right, bottom) = (corners[name] for name in WINDOW)
        turned |= dict(zip(WINDOW, ((left, 2 * middle - bottom), (right, 2 * middle - top))))
    if SECOND in corners:
        turned[SECOND] = corners[SECOND][0], -corners[SECOND][1]
    if STRETCH in corners:
        turned[STRETCH] = corners[STRETCH]
    return turned


def resized(corners: Corners, shape: tuple[int, int], other: tuple[int, int]) -> Corners:
    """The same area in the same picture at another size. Both sizes are (H, W)."""
    down, across = other[0] / shape[0], other[1] / shape[1]
    moved = {}
    for name, (x, y) in corners.items():
        if name == STRETCH:
            moved[name] = (x * across / down, 1.0)
            continue
        half = 0 if name == SECOND else 0.5  # a place is counted from the middle of the first pixel, but not a way
        moved[name] = (x + half) * across - half, (y + half) * down - half
    return moved


def on_one_fan(corners: Corners, side: str = "") -> Corners:
    """The corners moved along the two sides until both arcs run through them.

    `side`: left or right, whose corners stay where they are. Without it, those of both sides meet halfway.
    """
    if STRETCH in corners:
        return as_stretched(on_one_fan(as_scanned(corners), side), corners[STRETCH])
    fan = corners_to_fan(corners)
    if fan is None:
        return corners
    apex, moved = np.array([fan.apex_x, fan.apex_y]), dict(corners)
    for level, halfway in (("upper", fan.r_min), ("lower", fan.r_max)):
        ways = {name: np.array(corners[f"{level}_{name}"], float) - apex for name in ("left", "right")}
        radius = np.linalg.norm(ways[side]) if side else halfway
        for name, way in ways.items():
            if name != side and (length := np.linalg.norm(way)) > 1e-6:
                moved[f"{level}_{name}"] = tuple(map(float, apex + way * radius / length))
    return moved


def is_pointed(corners: Corners, shape: tuple[int, int]) -> bool:
    """Whether the upper corners of a fan are so close together, or even crossed, that they are meant as one point."""
    width = corners["upper_right"][0] - corners["upper_left"][0]
    return (-width if is_upside_down(corners) else width) < narrowest_top(shape)


def with_tip(corners: Corners) -> Corners:
    """A fan with three corners: both upper ones are at the place where its sides meet."""
    (x0, y0), (x1, y1), fan = corners["upper_left"], corners["upper_right"], corners_to_fan(corners)
    tip = (fan.apex_x, fan.apex_y) if fan else ((x0 + x1) / 2, (y0 + y1) / 2)
    return {**corners, "upper_left": tip, "upper_right": tip}


def with_wide_top(corners: Corners) -> Corners:
    """A pointed fan without its upper end, so that it has four corners."""
    moved = dict(corners)
    for upper, lower in (CORNERS[::2], CORNERS[1::2]):
        moved[upper] = tuple(a + WIDE_TOP * (b - a) for a, b in zip(corners[upper], corners[lower]))
    return moved


def is_upright(corners: Corners) -> bool:
    """Whether both sides lean by less than a tenth of their height. The area is then the upright rectangle around the
    corners: that is the picture of a linear probe, whose corners are not exactly above each other."""
    xs, ys = zip(*(corners[name] for name in CORNERS))
    return max(abs(xs[0] - xs[2]), abs(xs[1] - xs[3])) < 0.1 * abs(ys[0] - ys[2])


def area_pixels(corners: Corners | None, shape: tuple[int, int]) -> np.ndarray:
    """Pixels to keep, bool (H, W): a rectangle, a fan, or the straight-sided shape through the corners. Of a fan that
    the scanner has cut off, what lies in its WINDOW. With a SECOND picture, those of both."""
    if corners is None:
        return np.ones(shape, bool)
    if SECOND in corners:
        return _both_pictures(corners, shape)
    if is_cut_off(corners):
        (left, top), (right, bottom) = (corners[name] for name in WINDOW)
        window = area_pixels(rectangle_corners(left, top, right, bottom), shape)
        return window & area_pixels(without_window(corners), shape)
    if is_upright(corners):
        xs, ys = zip(*(corners[name] for name in CORNERS))
        left, right, top, bottom = (round(v) for v in (min(xs), max(xs), min(ys), max(ys)))
        keep = np.zeros(shape, bool)
        # max: a negative end would count from the other side of the array
        keep[max(0, top) : max(0, bottom + 1), max(0, left) : max(0, right + 1)] = True
        return keep
    if fan := corners_to_fan(as_scanned(corners)):
        return render_fan(fan, shape, *corners.get(STRETCH, ())[:1])
    keep = np.zeros(shape, np.uint8)
    points = np.round([corners[name] for name in CORNERS]).astype(np.int32)
    cv2.fillConvexPoly(keep, cv2.convexHull(points), 1)
    return keep > 0


def _both_pictures(corners: Corners, shape: tuple[int, int]) -> np.ndarray:
    first, (across, down) = {name: point for name, point in corners.items() if name != SECOND}, corners[SECOND]
    both, fan = np.zeros(shape, bool), corners_to_fan(first)
    for way in ((0, 0), (across, down)):
        moved = {name: (x + way[0], y + way[1]) for name, (x, y) in first.items() if name != STRETCH}
        one = area_pixels(moved | {name: first[name] for name in first if name == STRETCH}, shape)
        if fan and abs(across) > abs(down):
            # Each of them has the same room on the screen, with its probe in the middle. There, wide fans are cut off
            one &= np.abs(np.arange(shape[1]) - fan.apex_x - way[0]) <= abs(across) / 2
        both |= one
    return both
