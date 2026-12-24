"""From the map of the network to a shape: the fan or the rectangle that suits it best, or two of the same beside each
other. `find_area` decides between them."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator

import cv2
import numpy as np

from ultrasound_deidentification._slicer.image_area import (
    SECOND,
    STRETCH,
    WINDOW,
    Corners,
    area_pixels,
    fan_corners,
    is_pointed,
    rectangle_corners,
    with_tip,
)
from ultrasound_deidentification.geometry import WIDEST, Fan

COARSE = 128  # pixels: the longer side of the map while all openings are tried
HALF_OPENINGS = np.radians(np.r_[np.arange(2, 60, 2.0), np.arange(60, 90, 1.5)])
UPRIGHT = math.radians(12)  # of 800 fans none leaned by more than 10 degrees, but one drawn around two pictures did
STEERED = math.radians(30)  # a sector that begins in a point can lean more: a phased array steers its beams
POINTED = 0.05  # share of the lower radius: with an upper one below that, a fan begins in a point
SOFT = 0.7  # pixels over which the drawn border falls from 1 to 0 while it is fitted
# A probe looks equally far to both sides. If a fan is less even than this, one of its sides was probably dark
UNEVEN = math.radians(0.7)
EDGE = 0.05  # brightness, 0 to 1: so much brighter is tissue than the screen beside it, where a side can be seen
BESIDE = 4  # pixels of the map to both sides of a side in which this is measured
JUDGED = 0.2  # share of a side that has to lie in the file, or it says nothing
SURER = 0.2  # share of a side: so much more of the one side has to be seen before the other one follows it
MOST_LOST = 0.04  # share of the area: a fan that suits the map this much worse once it is even was really uneven
# If a fan suits the map worse than this, the file may have been made narrower or wider. The arcs are then no circles
ROUND = 0.99
STRETCHED = 0.03  # share of the width: a smaller change cannot be told from the inexactness of the map
FAR_TOO = 0.5, 1.6  # no screen is stretched more: a wide one that was saved as a square keeps 0.56 of its width
# Where the search starts: as it is, 16:9 saved as 4:3, 16:9 saved as a square, and 4:3 saved as 16:9
STARTS = 1.0, 0.75, 0.56, 1.33
ROUNDER, SURELY = 0.006, 0.97  # so much better it has to suit the map then, and at least so well
CLEARLY = 0.004  # a rectangle is also a fan with a very distant tip, so it wins if both suit about as well
# Weight of pixels beyond the ends of the map. Scanners cut some fans off flat. The fan that goes on behind the cut is
# the right answer, but it should not go on farther than it has to
BEYOND = 0.15
STRAIGHT = 0.6  # share of the rows, or columns, in which a fan ends at the same place if it was cut off there
FARTHER = 0.1  # share of them in which it may go on: a scale touches the picture, or the map is not quite right
LONG = 0.15  # share of the picture's height, or width, over which it was cut off. Shorter ones are dents
# Share of a fan that is cut off by a window. If it is less, the map is not that exact. If it is more, the picture is a
# rectangle with dark corners, and no fan
CUT_OFF = 0.02, 0.2
SMALLEST = 0.005  # share of the map; anything smaller is no ultrasound picture
PIECE = 0.15  # pieces with less than this share of the largest one do not count
WHOLE = 0.01  # share of the picture's size: a rectangle that ends this close to all four borders is all of the picture
# Two pictures beside each other, as shares of the width that both take up together
SPLIT = 0.25, 0.75  # where one ends and the other one begins
NARROWEST = 0.3  # the room of one of them
CUT = 0.03  # by which the map may end before the room of a picture does, or go on behind it
LIKELY = 3  # so many places for the split are tried
ROUGHLY, NEARLY = 0.17, 0.02  # by which the fit of a pair can still grow: before the small map, and on the large one

Wedge = tuple[float, float, float, float]  # a fan without its ends: tip x and y, and the angles of the two sides
# A fan is an array of six numbers here: the tip (x, y), the angles of its two sides, the radii of its two ends. If the
# file was stretched, there is a seventh one: these places and radii are then those before, and this is how much of the
# width was left. A box has four: left, top, right, bottom. Pixel 0 goes from -0.5 to 0.5


def fit_area(
    level: np.ndarray, shape: tuple[int, int], picture: np.ndarray | None = None
) -> tuple[Corners | None, float]:
    """The fan or rectangle that suits a map (h, w) best, in the pixels of the picture (H, W), and how well, 0 to 1.

    None and 0 if there is nothing in the map. `picture`: shows where the sides of a fan can be seen.
    """
    mask, factor = _main_pieces(level > 0.5), max(1.0, max(level.shape) / COARSE)
    size = [max(1, round(side / factor)) for side in level.shape[::-1]]
    small = _main_pieces(cv2.resize(level, size, interpolation=cv2.INTER_AREA) > 0.5)
    if mask.mean() < SMALLEST or not small.any():
        return None, 0.0
    # Specks far from the picture would pull at its borders
    level = np.where(cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, level, 0)
    weight, grid = _weights(mask), _grid(mask.shape)
    # As the network sees it: the root brings out dark tissue
    grey = None if picture is None else cv2.resize(picture, level.shape[::-1], interpolation=cv2.INTER_AREA)
    grey = None if grey is None else np.sqrt(grey.astype(np.float32) / 255)
    box = _refined(_in_box, (_box_around(small) + 0.5) * factor - 0.5, np.full(4, 0.5), level, weight)
    corners, fit = _corners_of_box(box, mask.shape, shape), overlap(_in_box(box, *grid) > 0, mask, weight)
    # The usual shape first: the other one has to be better. It does not rely on the sides, so it must stand upright,
    # unless it is a sector.
    for candidates, leaning in ((_between_sides, math.pi), (_around_arc, UPRIGHT)):
        if (fan := _best_fan(small, candidates(small))) is None:
            continue
        fan[:2] = (fan[:2] + 0.5) * factor - 0.5
        fan[4:] *= factor
        turn = 0.5 / max(1.0, fan[5])  # moves the lower end of a side by half a pixel
        steps = np.array([0.5, 0.5, turn, turn, 0.5, 0.5])
        fan = _refined(_in_fan, fan, steps, level, weight)
        if grey is not None:
            fan = _even(fan, steps, level, weight, grey)
        window, seen = _seen_part(_in_fan(fan, *grid) > 0, level, fan[0], grey)
        fit_fan = overlap(seen, mask, weight)
        if fit_fan < ROUND and (wider := _stretched(fan, steps, level, weight)) is not None:
            window_now, seen = _seen_part(_in_fan(wider, *grid) > 0, level, wider[0] * wider[6], grey)
            if (fit_now := overlap(seen, mask, weight)) > max(fit_fan + ROUNDER, SURELY):
                fan, window, fit_fan = wider, window_now, fit_now
        leaning = max(leaning, STEERED) if fan[4] < POINTED * fan[5] else leaning
        if fit_fan > fit + CLEARLY and fan[2] < fan[3] < fan[2] + WIDEST and abs(fan[2] + fan[3]) / 2 < leaning:
            corners, fit = _corners_of_fan(fan, mask.shape, shape), fit_fan
            if window is not None:
                corners |= _corners_of_window(window, mask.shape, shape)
    return corners, fit


def suits(corners: Corners, level: np.ndarray, shape: tuple[int, int]) -> float:
    """How well an area in a picture (H, W) suits a map (h, w), 0 to 1. It does not have to come from this map."""
    mask = _main_pieces(level > 0.5)
    kept = cv2.resize(area_pixels(corners, shape).astype(np.float32), level.shape[::-1], interpolation=cv2.INTER_AREA)
    return overlap(kept > 0.5, mask, _weights(mask)) if mask.any() else 0.0


def _seen_part(
    drawn: np.ndarray, level: np.ndarray, middle: float, grey: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray]:
    """The window of `_window`, if there is one and it cuts off a likely share, and what of the fan lies in it."""
    window = _window(drawn, level, middle, grey)
    seen = drawn if window is None else drawn & (_in_box(window, *_grid(drawn.shape)) > 0)
    if CUT_OFF[0] <= 1 - seen.sum() / max(1, drawn.sum()) <= CUT_OFF[1]:
        return window, seen
    return None, drawn


def _window(drawn: np.ndarray, level: np.ndarray, middle: float, grey: np.ndarray | None) -> np.ndarray | None:
    """The box in which a scanner shows a fan, if the fan is wider or longer and was cut off straight at its border.

    `drawn`: the pixels of the fan, `middle`: x of its tip, `grey`: the picture, as large as the map. A side of the box
    at which nothing was cut off is the border of the map.
    """
    ends = []
    for turned, fan in ((level, drawn), (level.T, drawn.T)):
        across, mirrored = turned.shape[1], (turned[:, ::-1], fan[:, ::-1])
        first, last = _cut(turned, fan), _cut(*mirrored)
        # The probe is in the middle of the window. So one cut tells where the other one is, if that side is dark, or if
        # the map goes on because a scale stands beside the picture
        if turned is level and (first is None) != (last is None):
            if first is None:
                first = _expected(2 * middle - (across - 1 - last), turned, fan, grey)
            else:
                last = across - 1 - (2 * middle - first)
                last = _expected(last, *mirrored, None if grey is None else grey[:, ::-1])
        ends.append((-0.5 if first is None else first, across - (0.5 if last is None else 1 + last)))
    window = np.array(ends).T.ravel()
    return None if np.array_equal(window, [-0.5, -0.5, *np.array(level.shape[::-1]) - 0.5]) else window


def _expected(at: float, level: np.ndarray, drawn: np.ndarray, grey: np.ndarray | None) -> float | None:
    """`at`, if a fan may be cut off there: the map does not begin farther left, or the picture shows a border."""
    mask = level > 0.5
    rows = np.flatnonzero(drawn[:, : max(0, round(at) - 1)].any(1) & mask.any(1))
    if at <= 0 or not len(rows):
        return None
    if (mask[rows].argmax(1) < at - 1).mean() <= FARTHER:
        return at
    first = math.ceil(at)
    if grey is None or first <= BESIDE:
        return None
    differs = grey[rows, first + 1 : first + BESIDE].mean(1) - grey[rows, first - BESIDE : first - 1].mean(1)
    return at if (differs > EDGE).mean() >= STRAIGHT else None


def _cut(level: np.ndarray, drawn: np.ndarray) -> float | None:
    """Where the map begins on its left, if that is one straight line and the fan would begin farther left."""
    mask = level > 0.5
    rows = np.flatnonzero(mask.any(1) & drawn.any(1))
    first, fan = mask[rows].argmax(1), drawn[rows].argmax(1)
    beyond = first - fan >= 2
    if beyond.sum() < LONG * mask.any(1).sum():
        return None
    at = np.median(first[beyond])
    if at < 1 or (np.abs(first[beyond] - at) <= 1).mean() < STRAIGHT or (first < at - 1).mean() > FARTHER:
        return None
    # Between the last pixel outside and the first one inside, the map rises through one half
    straight = rows[beyond & (np.abs(first - at) <= 1)]
    start = mask[straight].argmax(1)
    outside, inside = level[straight, np.maximum(0, start - 1)], level[straight, start]
    return float(np.median(start - 1 + (0.5 - outside) / np.maximum(1e-6, inside - outside)))


def _stretched(fan: np.ndarray, steps: np.ndarray, level: np.ndarray, weight: np.ndarray) -> np.ndarray | None:
    """The fan with a seventh number, as if the file had been made narrower or wider. None if it was not.

    A search only finds what is near its start, and a fan with too flat arcs is a good place to stay. So there are some.
    """
    x, y, left, right, near, far = fan
    best, steps = None, np.append(steps, 1 / level.shape[1])
    for start in STARTS:
        sides = [math.atan2(math.sin(side) / start, math.cos(side)) for side in (left, right)]
        found = _refined(_in_fan, np.array([x / start, y, *sides, near, far, start]), steps, level, weight)
        if FAR_TOO[0] < found[6] < FAR_TOO[1] and found[5] > 1:
            error = _error(found, level, weight)
            best = (error, found) if best is None or error < best[0] else best
    return best[1] if best and abs(best[1][6] - 1) > STRETCHED else None


def _corners_of_fan(fan: np.ndarray, small: tuple[int, int], shape: tuple[int, int]) -> Corners:
    x, y, left, right, near, far = map(float, fan[:6])
    stretch = float(fan[6]) if len(fan) > 6 else 1.0
    across, down = shape[1] / small[1], shape[0] / small[0]
    corners = fan_corners(Fan(x, y, left, right, max(0.0, near), far))
    corners = {name: ((x * stretch + 0.5) * across - 0.5, (y + 0.5) * down - 0.5) for name, (x, y) in corners.items()}
    corners = with_tip(corners) if is_pointed(corners, shape) else corners
    return corners | {STRETCH: (stretch * across / down, 1.0)} if len(fan) > 6 else corners


def _corners_of_window(box: np.ndarray, small: tuple[int, int], shape: tuple[int, int]) -> Corners:
    left, top, right, bottom = ((box + 0.5) / [*small[::-1], *small[::-1]] * [*shape[::-1], *shape[::-1]]).tolist()
    return dict(zip(WINDOW, ((left, top), (right - 1, bottom - 1))))


def _corners_of_box(box: np.ndarray, small: tuple[int, int], shape: tuple[int, int]) -> Corners:
    (h, w), (left, top, right, bottom) = shape, ((box + 0.5) / [*small[::-1], *small[::-1]]).tolist()  # as shares
    if max(left, top, 1 - right, 1 - bottom) < WHOLE:
        left, top, right, bottom = 0, 0, 1, 1
    return rectangle_corners(left * w, top * h, right * w - 1, bottom * h - 1)  # its outermost pixels


def _main_pieces(mask: np.ndarray) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    areas[0] = 0  # everything around the pieces
    return (areas >= max(1, PIECE * areas.max()))[labels]


def _grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    return x, y


def _in_fan(fan: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How many pixels each place lies inside the border, below 0 if outside."""
    # NumPy's own numbers would make the grid twice as large
    tip_x, tip_y, left, right, near, far, *stretch = fan.tolist()
    dx, dy = x / stretch[0] - tip_x if stretch else x - tip_x, y - tip_y
    r = np.sqrt(dx * dx + dy * dy)
    # Within half a circle, a place has to be on the inner side of both lines. Beyond that, of one of them
    both = np.minimum if right - left <= math.pi else np.maximum
    inside = both(dx * math.cos(left) - dy * math.sin(left), dy * math.sin(right) - dx * math.cos(right))
    inside = np.minimum(inside, far - r)
    return np.minimum(inside, r - near) if near > 0 else inside


def _in_box(box: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    left, top, right, bottom = box.tolist()
    return np.minimum(np.minimum(x - left, right - x), np.minimum(y - top, bottom - y))


def overlap(a: np.ndarray, b: np.ndarray, weight: np.ndarray | None = None) -> float:
    count = np.sum if weight is None else lambda area: weight[area].sum()
    return float(count(a & b) / max(1, count(a | b)))


def _weights(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    weight = np.full(mask.shape, BEYOND, np.float32)
    weight[max(0, rows[0] - 1) : rows[-1] + 2, max(0, columns[0] - 1) : columns[-1] + 2] = 1
    return weight


def _box_around(mask: np.ndarray) -> np.ndarray:
    """The box around the rows and columns that are at least half as full as most."""
    ends = []
    for filled in (mask.sum(0), mask.sum(1)):
        full = np.flatnonzero(filled > 0.5 * np.median(filled[filled > 0]))
        ends.append((full[0] - 0.5, full[-1] + 0.5))
    return np.array(ends).T.ravel()


def _best_fan(mask: np.ndarray, candidates: Iterable[Wedge]) -> np.ndarray | None:
    """The fan that suits best, with its two ends, among `candidates`."""
    ys, xs = np.nonzero(mask)
    grid, weight, best, best_fit = _grid(mask.shape), _weights(mask), None, 0.0
    for tip_x, tip_y, left, right in candidates:
        r, beam = np.hypot(xs - tip_x, ys - tip_y), np.arctan2(xs - tip_x, ys - tip_y)
        beam = 2 * (beam - left) / (right - left) - 1  # from -1 at the left side to 1 at the right one
        # The upper end is taken from the middle beams: the outer ones often have poor skin contact and start dark
        beams = [r[(beam >= at) & (beam < at + 0.15)] for at in np.arange(-0.6, 0.6, 0.15)]
        if not (starts := [each.min() for each in beams if each.size]):
            continue
        near, far = max(0.0, np.median(starts) - 0.5), np.percentile(r, 99.9) + 0.5
        fan = np.array([tip_x, tip_y, left, right, near, far])
        if (fit := overlap(_in_fan(fan, *grid) > 0, mask, weight)) > best_fit:
            best, best_fit = fan, fit
    return best


def _between_sides(mask: np.ndarray) -> Iterator[Wedge]:
    """Upright fans as tip and angles. For a given opening, the sides touch the mask from outside."""
    hull = cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8)))[:, 0].astype(float)
    for half in HALF_OPENINGS:
        sin, cos = math.sin(half), math.cos(half)
        from_left = (-hull[:, 0] * cos - hull[:, 1] * sin).max() + 0.5  # +0.5: pixels have a size
        from_right = (hull[:, 0] * cos - hull[:, 1] * sin).max() + 0.5
        yield (from_right - from_left) / (2 * cos), -(from_left + from_right) / (2 * sin), -half, half


def _around_arc(mask: np.ndarray) -> Iterator[Wedge]:
    """The fan whose lower arc runs through the lowest pixel of every column. Of a picture that is wider than half a
    circle, or cut off at its sides, this arc says more than the sides."""
    columns = np.flatnonzero(mask.any(0))
    lowest = mask.shape[0] - 1 - mask[::-1, columns].argmax(0)
    points = np.column_stack([columns, lowest]).astype(float)
    for _ in range(3):  # each time without the columns that lie farthest from the circle, such as those of a dent
        if len(points) < 8:
            return
        system = np.column_stack([points, np.ones(len(points))])
        half_x, half_y, rest = np.linalg.lstsq(system, np.square(points).sum(1), rcond=None)[0]
        x, y, radius = half_x / 2, half_y / 2, math.sqrt(max(0.0, rest + (half_x**2 + half_y**2) / 4))
        away = np.abs(np.hypot(*(points - (x, y)).T) - radius)
        points = points[away <= max(1.0, np.percentile(away, 80))]
    ys, xs = np.nonzero(mask)
    left, right = np.percentile(np.arctan2(xs - x, ys - y), (0.3, 99.7)).tolist()
    if 0 < right - left < WIDEST:
        yield x, y, left, right


def _even(fan: np.ndarray, steps: np.ndarray, level: np.ndarray, weight: np.ndarray, grey: np.ndarray) -> np.ndarray:
    """The fan with two equal sides, if one of them was dark or covered: it becomes the mirror image of the other one.

    A fan that leans, or was cut out of a turned picture, shows both of its sides. It stays as it is.
    """
    if not fan[2] < 0 < fan[3] or abs(fan[2] + fan[3]) < UNEVEN:
        return fan
    left, right = _seen_sides(fan, grey)
    if abs(left - right) < SURER:
        return fan
    half = -fan[2] if left > right else fan[3]
    free = [0, 1, 4, 5]  # the tip and the ends still move

    def inside(rest: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _in_fan(np.array([rest[0], rest[1], -half, half, rest[2], rest[3]]), x, y)

    rest, mask = _refined(inside, fan[free], steps[free], level, weight), level > 0.5
    even = np.array([rest[0], rest[1], -half, half, rest[2], rest[3]])
    before, after = (overlap(_in_fan(each, *_grid(level.shape)) > 0, mask, weight) for each in (fan, even))
    return even if after > before - MOST_LOST else fan


def _seen_sides(fan: np.ndarray, grey: np.ndarray) -> tuple[float, float]:
    """How much of the left and of the right side of a fan can be seen, 0 to 1: there, tissue ends and the screen
    begins, or the file. What lies farther outside the file does not count."""
    # A side that runs along the border of the file, or just outside: there, the tissue reaches the border
    inside = cv2.copyMakeBorder(grey, BESIDE, BESIDE, BESIDE, BESIDE, cv2.BORDER_REPLICATE)
    outside = cv2.copyMakeBorder(grey, BESIDE, BESIDE, BESIDE, BESIDE, cv2.BORDER_CONSTANT)
    tip_x, tip_y, left, right, near, far = fan
    along, across = np.meshgrid(np.arange(near + 2, far - 2), np.arange(1.5, 1 + BESIDE), indexing="ij")
    if not along.size:  # no more than the bright line of the skin, in a scan that is black below it: it has no sides
        return 0.0, 0.0
    seen = []
    for angle, outward in ((left, -1), (right, 1)):
        strips = []
        for way, there, beyond in ((-outward, inside, float("nan")), (outward, outside, 0.0)):
            x = BESIDE + tip_x + along * math.sin(angle) + way * across * math.cos(angle)
            y = BESIDE + tip_y + along * math.cos(angle) - way * across * math.sin(angle)
            strip = cv2.remap(there, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderValue=beyond)
            strips.append(strip.mean(1))
        differs = strips[0] - strips[1]
        counts = np.isfinite(differs)
        seen.append(float((differs[counts] > EDGE).mean()) if counts.sum() > JUDGED * len(counts) else 0.0)
    return seen[0], seen[1]


def _refined(
    inside: Callable[..., np.ndarray], area: np.ndarray, steps: np.ndarray, level: np.ndarray, weight: np.ndarray
) -> np.ndarray:
    """Move the borders of a fan or a box until its picture is as close to the map as possible.

    This is the method of Levenberg and Marquardt. `steps`: for each number of the area, a change of about half a pixel.

    The sums are not written with `@`. For that, NumPy wakes one thread for each core of the computer. When several
    files are searched at the same time, these threads mostly wait for each other, and it took 20 times as long.
    """
    grid, weight = _grid(level.shape), np.sqrt(weight)

    def difference(area: np.ndarray) -> np.ndarray:
        drawn = 1 / (1 + np.exp(-np.clip(inside(area, *grid) / SOFT, -30, 30)))
        return ((drawn - level) * weight).ravel()

    now, damping = difference(area), 1e-2
    for _ in range(12):
        slopes = [difference(area + step) - now for step in np.diag(steps)]
        products = cv2.mulTransposed(np.stack([*slopes, now]), False, dtype=cv2.CV_64F)  # of each with each
        curve, push, error = products[:-1, :-1], products[:-1, -1], products[-1, -1]
        for _ in range(5):
            damped = curve + damping * np.diag(np.diag(curve) + 1e-6)
            trial = area - np.clip(np.linalg.solve(damped, push), -20, 20) * steps
            then = difference(trial)
            new_error = np.square(then).sum(dtype=float)
            if (gain := error - new_error) > 0:
                break
            damping *= 5  # too far: go a shorter way
        else:
            return area
        area, now, damping = trial, then, max(damping / 5, 1e-6)
        if gain < 1e-4 * new_error:
            break
    return area


# ------------------------------------------------------------------------------------ two pictures beside each other
# A pair is an array of six numbers here: tip x and y of the left fan, half of its opening, the radii of its two ends,
# and how far the right fan is from it. Scanners show both at the same size, and give each of them as much room as they
# are apart, with its probe in the middle. There, a fan stands upright


def fit_pair(level: np.ndarray, shape: tuple[int, int], worth: float = 0.0) -> tuple[Corners | None, float]:
    """The same for a fan that is on the screen twice. To save time, it gives up if it cannot reach the fit `worth`."""
    mask, factor = _main_pieces(level > 0.5), max(1.0, max(level.shape) / COARSE)
    size = [max(1, round(side / factor)) for side in level.shape[::-1]]
    small = cv2.resize(level, size, interpolation=cv2.INTER_AREA)
    coarse = _main_pieces(small > 0.5)
    if mask.mean() < SMALLEST or not coarse.any() or (pair := _best_pair(small, coarse, worth)) is None:
        return None, 0.0
    level = np.where(cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, level, 0)
    weight = _weights(mask)
    pair[:2] = (pair[:2] + 0.5) * factor - 0.5
    pair[3:] *= factor
    if (pair := _refined_pair(pair, level, weight)) is None:
        return None, 0.0
    window, seen = _seen_part(_in_pair(pair, *_grid(mask.shape)) > 0, level, pair[0] + pair[5] / 2, None)
    corners = _corners_of_fan(_left_of(pair), mask.shape, shape)
    apart = float(pair[5]) * shape[1] / mask.shape[1]
    if window is not None:  # the upper or the lower end of both. Between them they end anyway
        (_, top), (_, bottom) = _corners_of_window(window, mask.shape, shape).values()
        tip = (corners["lower_left"][0] + corners["lower_right"][0]) / 2
        corners |= dict(zip(WINDOW, ((tip - apart, top), (tip + apart, bottom))))
    return corners | {SECOND: (apart, 0.0)}, overlap(seen, mask, weight)


def _best_pair(level: np.ndarray, mask: np.ndarray, worth: float) -> np.ndarray | None:
    """The pair that suits a small map best."""
    grid, weight, best, best_fit = _grid(mask.shape), _weights(mask), None, 0.0
    for split, apart in _splits(mask):
        one = _main_pieces(_laid_over(level, split, apart) > 0.5)
        for candidates in (_between_sides, _around_arc) if one.any() else ():
            if (fan := _best_fan(one, candidates(one))) is None:
                continue
            pair = np.array([split - apart / 2, fan[1], (fan[3] - fan[2]) / 2, *fan[4:], apart])
            if overlap(_in_pair(pair, *grid) > 0, mask, weight) < worth - ROUGHLY:
                continue
            if (pair := _refined_pair(pair, level, weight)) is None:
                continue
            if (fit := overlap(_in_pair(pair, *grid) > 0, mask, weight)) > best_fit:
                best, best_fit = pair, fit
    return best if best_fit >= worth - NEARLY else None


def _error(fan: np.ndarray, level: np.ndarray, weight: np.ndarray) -> float:
    """What `_refined` makes as small as possible."""
    drawn = 1 / (1 + np.exp(-np.clip(_in_fan(fan, *_grid(level.shape)) / SOFT, -30, 30)))
    return float((np.square(drawn - level) * weight).sum())


def _refined_pair(pair: np.ndarray, level: np.ndarray, weight: np.ndarray) -> np.ndarray | None:
    turn = 0.5 / max(1.0, pair[4])  # moves the lower end of a side by half a pixel
    pair = _refined(_in_pair, pair, np.array([0.5, 0.5, turn, 0.5, 0.5, 0.5]), level, weight)
    return pair if 0 < pair[2] < WIDEST / 2 and pair[5] > 1 else None


def _left_of(pair: np.ndarray) -> np.ndarray:
    tip_x, tip_y, half, near, far, _ = pair
    return np.array([tip_x, tip_y, -half, half, near, far])


def _in_pair(pair: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Like `_in_fan`. Between the two, a place counts for the nearer one only."""
    tip, apart = pair[0], pair[5]
    inside = _in_fan(_left_of(pair), np.where(x < tip + apart / 2, x, x - np.float32(apart)), y)
    return np.minimum(inside, np.minimum(x - (tip - apart / 2), tip + 1.5 * apart - x))


def _splits(mask: np.ndarray) -> list[tuple[float, float]]:
    """Where two pictures could meet in a map, and how far they are apart. The likeliest first.

    There, the upper and the lower border of the map are the same to both sides, and moved by that distance they are the
    same again.
    """
    columns = np.flatnonzero(mask.any(0))
    first, last = int(columns[0]), int(columns[-1])
    width, most = last - first + 1, 0.2 * len(mask)  # one bad column must not decide
    part = mask[:, first : last + 1]
    ends = np.array([np.where(part.any(0), part.argmax(0), len(mask)), len(mask) - part[::-1].argmax(0)], float)

    def apart_by(one: np.ndarray, other: np.ndarray) -> float:
        return float(np.minimum(np.abs(ends[:, one] - ends[:, other]).sum(0), most).mean())

    found = []
    for split in range(math.ceil(SPLIT[0] * width), math.floor(SPLIT[1] * width) + 1):
        # The room of each picture reaches as far as the map, unless the file has cut the outer one off
        shortest = max(NARROWEST * width, split - CUT * width, width - split - CUT * width)
        near = np.arange(min(split, width - split, round(shortest * 2 / 3)))
        even = apart_by(split - 1 - near, split + near)
        for apart in range(math.ceil(shortest), math.floor(SPLIT[1] * width) + 1):
            left = np.arange(max(0, split - apart), min(split, width - apart))
            if len(left) >= apart / 2:
                found.append((even + apart_by(left, left + apart), first + split - 0.5, float(apart)))
    likely: list[tuple[float, float]] = []
    for _, split, apart in sorted(found):
        if all(abs(split - a) + abs(apart - b) > 0.06 * mask.shape[1] for a, b in likely):
            likely.append((split, apart))
        if len(likely) == LIKELY:
            break
    return likely


def _laid_over(level: np.ndarray, split: float, apart: float) -> np.ndarray:
    """The two pictures of a map on top of each other: their mean, where both are on the screen."""
    room = max(8, round(apart))
    x = (np.arange(room) + split - room + 0.5).astype(np.float32)
    total, count = np.zeros((len(level), room), np.float32), np.zeros(room, np.float32)
    for way in (0.0, apart):
        there = (x + way >= -0.5) & (x + way <= level.shape[1] - 0.5)
        places = np.meshgrid(x + np.float32(way), np.arange(len(level), dtype=np.float32))
        total += cv2.remap(level, *places, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * there
        count += there
    return total / np.maximum(count, 1)
