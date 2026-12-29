"""Finds the ultrasound image on a screen: with a small network (see `_models/README.md`), or by rules where it fails.

The network marks the pixels of the ultrasound image, and this module fits a sector or a rectangle to them. It was
trained on screens on which the rules in `_slicer/image_area.py` fail: the sides of the image are dark, a menu touches
it, or the border of the file truncates it. The rules are used where the network is not sure or its file is missing.

The network was trained on single images with the probe at the upper end. It also marks most of two images side by side,
and an inverted image only has to be turned. Where one upright image does not fit the marked pixels, these layouts are
therefore tried as well, without another network.

Both methods only propose. A person reviews every region, and `docs/measurements.md` states how often it was correct.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ultrasound_deidentification import graphics
from ultrasound_deidentification._slicer.image_area import (
    SECOND,
    Corners,
    area_pixels,
    corners_to_fan,
    find_picture,
    propose_corners,
    rectangle_corners,
    turned_over,
)
from ultrasound_deidentification.fit_area import fit_area, fit_pair, overlap, suits
from ultrasound_deidentification.text_search import Box
from ultrasound_deidentification.whole_top import with_whole_top

MODEL = Path(__file__).parent / "_models" / "ultrasound_area.onnx"
SIDE = 256  # pixels: the square that the network sees
FOUND = 0.8  # below this, there is nothing: an empty screen, or a page of text
# A file that is nothing but the picture has at most so many texts, a whole screen has more (50 files 0 to 2, 3 screens
# 6 to 11)
FEW_TEXTS = 3
AS_SEEN = 0.75  # overlap of the area with what the network has coloured. Below this, the rules get their turn
HINT = 0.5  # at least so sure, the network has a say in what the rules propose ...
KEPT = 0.85  # ... which has to keep this share of what the network has coloured
BLACK = 8  # gray level: a strip below a linear probe's picture that is darker than this everywhere is its dark end
ENDS = 0.01  # share of the picture's size: a rectangle that ends this close to a border of the file reaches it
APART = 0.02  # share of the width: areas count as the same if their borders are nowhere farther apart

# How well a layout suits its map, 0 to 1. The limits were set on 3569 screens, 162 of them with other layouts, and
# checked on 1397 more. Anything but one upright picture is proposed only if two maps together speak for it, because a
# single one can be wrong
UPRIGHT = 0.965  # from here on, it is not tried upside down
ALONE = 0.985  # from here on, it is not tried as two pictures. A rectangle around two suits them quite well, too
NEARLY = 0.03  # two pictures are looked at once more if they suit the map at most so much worse than one ...
TWO = 0.01  # ... and are two if they suit both maps together so much better, and the second one half as much
SURE = 0.88  # a fan that is upside down has to suit so well ...
TURNED = 0.04  # ... and so much better than what is upright ...
CLEARLY = 0.15  # ... or so much if the first map is against it, or shows a rectangle
FULL = 0.86  # share of the box around it: a fan that fills more cannot be told from the rectangle of a linear probe
# The left one of two pictures, by its shape alone: the border of the file cuts off so much of its left side (share of
# the width), and its probe is in the middle of a room that is at most so wide. No single picture was ever like this
CUT, HALF = 0.05, 0.52
DOUBTFUL, GUESS = 0.93, 0.45  # below this score, it is looked for with this share of the width as a first guess
LEFT = 0.93  # and so well it suits its map if the network sees nothing else
BEHIND = 0.05  # share of the map that may lie behind the split
STEP, STANDS_OUT = 15, 1.5  # gray levels between both sides of a visible split, and how much more than anywhere near it

_own = threading.local()  # one network for each thread, because a network looks at one picture at a time
_damaged: set[Path] = set()  # files that OpenCV could not load as a network


@dataclass
class Proposal:
    """An area, if there is one, the map that it was fitted to, and how well it suits this map."""

    corners: Corners | None
    fit: float
    level: np.ndarray
    same: float  # see `area_map`
    is_split_seen: bool = False  # of two pictures: the line between them is in the picture

    @property
    def score(self) -> float:
        """How sure it is, 0 to 1."""
        return self.fit * self.same


def by_network(picture: np.ndarray) -> Corners | None:
    """The area to keep in a picture, uint8 (H, W). Of a video, give the brightest value of every pixel.

    None if the network sees no ultrasound picture, or if its file is missing or damaged.
    """
    if _network() is None:
        return None
    best, is_over = _upright(picture), False
    if best.score < UPRIGHT:
        over = _upright(picture[::-1], two=None if SECOND in (best.corners or {}) else False)
        if _is_upside_down(best, over, picture.shape):
            best, is_over = over, True
    # What counts is the area that its corners give, and not what was fitted: some shapes cannot be told by four corners
    if best.score < FOUND or suits(best.corners, best.level, picture.shape) < AS_SEEN:
        return None
    corners = turned_over(best.corners, (len(picture) - 1) / 2) if is_over else _to_the_end(best.corners, picture)
    return with_whole_top(corners, picture)


def _to_the_end(corners: Corners, picture: np.ndarray) -> Corners:
    """A rectangle that reaches three borders of the file, down to the fourth one if everything below it is black.

    In a file that is nothing but the picture of a linear probe, deep tissue is often black. A menu has text that is
    brighter. Of a video, `picture` is the brightest value of every pixel, so the strip is black in all of its images.
    """
    (left, top), (right, bottom), (height, width) = corners["upper_left"], corners["lower_right"], picture.shape
    if (
        corners == rectangle_corners(left, top, right, bottom)
        and max(left / width, top / height, 1 - (right + 1) / width) < ENDS
        and picture[max(0, round(bottom) + 2) :].max(initial=0) < BLACK
    ):
        return rectangle_corners(0, 0, width - 1, height - 1)
    return corners


def in_layout(picture: np.ndarray, upside_down: bool, two: bool) -> Corners | None:
    """The best area in a picture, uint8 (H, W), if a person says how it lies on the screen. None if there is none."""
    if _network() is None:
        return None
    best = _upright(picture[::-1] if upside_down else picture, two)
    corners, fan = best.corners, best.corners and corners_to_fan(best.corners)
    if best.score < FOUND or not fan and (upside_down or two and SECOND not in corners):
        return None
    if two and SECOND not in corners:  # the other one is dark. Each probe is in the middle of its room
        corners |= {SECOND: (2 * (fan.apex_x - max(0.0, corners["lower_left"][0])), 0.0)}
    return with_whole_top(turned_over(corners, (len(picture) - 1) / 2) if upside_down else corners, picture)


def _upright(picture: np.ndarray, two: bool | None = None) -> Proposal:
    """The best area in a picture that is not upside down: one, or `two` beside each other. None: whatever suits better.

    Two pictures are looked at once more, each of them alone. What is dark in one is often seen in the other one.
    """
    shape, (level, same) = picture.shape, area_map(picture)
    one = Proposal(*fit_area(level, shape, picture), level, same)
    if two is False:
        return one
    left, fan = None, one.corners and corners_to_fan(one.corners)
    if fan and one.corners["lower_left"][0] < 0:
        left = _left_of_two(picture, 2 * fan.apex_x)
    if not left and (two or one.score < DOUBTFUL):
        left = _left_of_two(picture, GUESS * shape[1])
    if left and left.is_split_seen:
        return left
    if left and _goes_on(level, left.corners, shape[1]):
        left = None
    if two is None and one.score >= ALONE:
        return left or one
    worth = one.fit - NEARLY
    pair = Proposal(*fit_pair(level, shape, worth), level, same)
    if pair.fit < worth or pair.corners is None or corners_to_fan(pair.corners) is None:
        return left or one
    level, same = _each_alone(picture, pair.corners, level.shape)
    again = Proposal(*fit_pair(level, shape), level, same)
    gain = again.fit - fit_area(level, shape)[1]
    if not two and (gain < TWO / 2 or pair.fit - one.fit + gain < TWO):
        return left or one
    crossed = suits(again.corners, pair.level, shape) if again.corners else -1.0
    best = again if again.fit + crossed >= pair.fit + suits(pair.corners, level, shape) else pair
    return left if left and best.score < FOUND else best


def _left_of_two(picture: np.ndarray, room: float) -> Proposal | None:
    """Two pictures, if the left one is cut off by the border of the file and the network does not see the right one.

    This is common with contrast agent: until it arrives, the right one is black. `room`: roughly the width of the left
    one. Its probe is in the middle of it, so what is found there corrects the width.
    """
    (height, width), before = picture.shape, 0.0
    for _ in range(4):
        if not max(8, width / 8) < room <= HALF * width:
            return None
        if abs(room - before) < width / 200:
            break
        before, alone = room, picture[:, : round(room)]
        level, same = area_map(alone)
        corners, fit = fit_area(level, alone.shape, alone)
        if not corners or not (fan := corners_to_fan(corners)):
            return None
        split = _visible_split(picture, corners)
        room = split or 2 * fan.apex_x
    if corners["lower_left"][0] > -CUT * width or fit * same < LEFT:
        return None
    apart = 2 * (room - fan.apex_x)  # more than `room` if the file begins inside of the left one
    # The same map at both places, in the size of `area_map`
    scale = SIDE / max(height, width)
    both = np.zeros((height, width), np.float32)
    seen = cv2.resize(level, alone.shape[::-1], interpolation=cv2.INTER_LINEAR)
    for start in (0, round(apart)):
        both[:, start : start + seen.shape[1]] = seen[:, : width - start]
    both = cv2.resize(both, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Proposal(corners | {SECOND: (apart, 0.0)}, fit, both, same, is_split_seen=split is not None)


def _goes_on(level: np.ndarray, pair: Corners, width: int) -> bool:
    """Whether the network sees more of the left picture where the right one would begin. Then it is only one."""
    split = (corners_to_fan(pair).apex_x + pair[SECOND][0] / 2 + CUT * width) * level.shape[1] / width
    return bool((level[:, round(split) :] > 0.5).sum() > BEHIND * (level > 0.5).sum())


def _visible_split(picture: np.ndarray, left: Corners) -> int | None:
    """The column where the picture right of the `left` one begins: there, most rows of the fan change at once."""
    middle, near, side = corners_to_fan(left).apex_x, 4, picture.shape[1]
    fan = area_pixels(left, picture.shape)
    total = np.cumsum(np.pad(picture.astype(np.float32), ((0, 0), (1, 0))), axis=1)
    columns = range(max(near, int(1.94 * middle)), min(side - near, int(2.35 * middle)))
    steps = np.zeros(len(columns))
    for i, x in enumerate(columns):
        rows = fan[:, x - near] & fan[:, x + near - 1]
        if rows.mean() > 0.05:
            before, after = total[rows, x] - total[rows, x - near], total[rows, x + near] - total[rows, x]
            steps[i] = np.median(np.abs(before - after)) / near
    best = int(steps.argmax()) if len(steps) else 0
    elsewhere = np.delete(steps, slice(max(0, best - 2 * near), best + 2 * near + 1))
    if not len(elsewhere) or steps[best] < max(STEP, STANDS_OUT * elsewhere.max()):
        return None
    return columns[best]


def _is_upside_down(best: Proposal, over: Proposal, shape: tuple[int, int]) -> bool:
    """Whether the picture is upside down: `over` was found in the turned one, and `best` in the picture as it is.

    Each of the two is judged with its own map and with that of the other one.
    """
    if over.score < SURE or not corners_to_fan(over.corners):
        return False
    area = area_pixels(over.corners, shape)
    if area.sum() > FULL * np.count_nonzero(area.any(axis=0)) * np.count_nonzero(area.any(axis=1)):
        return False
    middle = (shape[0] - 1) / 2
    first = suits(turned_over(over.corners, middle), best.level, shape) - best.fit
    second = over.fit - (suits(turned_over(best.corners, middle), over.level, shape) if best.corners else 0.0)
    unopposed = first >= -NEARLY and best.corners and corners_to_fan(best.corners)
    return over.score - best.score + first + second >= (TURNED if unopposed else CLEARLY)


def _each_alone(picture: np.ndarray, pair: Corners, small: tuple[int, int]) -> tuple[np.ndarray, float]:
    """What the network sees in each of two pictures without the other one: the mean of both, at both places of a map
    with the size `small`."""
    fan, apart, across = corners_to_fan(pair), pair[SECOND][0], small[1] / picture.shape[1]
    room = max(8, round(apart * across))
    maps, sames = [], []
    for start in (fan.apex_x - apart / 2, fan.apex_x + apart / 2):
        left, right = max(0, round(start)), min(picture.shape[1], round(start + apart))
        if right - left < apart / 3:
            continue  # nearly all of it lies outside the file
        level, same = area_map(picture[:, left:right])
        ends = [round((end - start) * across) for end in (left, right)]
        ends = max(0, ends[0]), min(room, ends[1])
        full = np.full((small[0], room), np.nan, np.float32)
        full[:, ends[0] : ends[1]] = cv2.resize(level, (ends[1] - ends[0], small[0]), interpolation=cv2.INTER_LINEAR)
        maps.append(full)
        sames.append(same)
    if not maps:
        return np.zeros(small, np.float32), 0.0
    known = [np.isfinite(each) for each in maps]
    mean = sum(np.nan_to_num(each) for each in maps) / np.maximum(1, sum(each.astype(np.float32) for each in known))
    both = np.zeros(small, np.float32)
    for start in (fan.apex_x - apart / 2, fan.apex_x + apart / 2):
        first = round(start * across)
        left, right = max(0, first), min(small[1], first + room)
        if left < right:
            both[:, left:right] = mean[:, left - first : right - first]
    return both, float(np.mean(sames))


def by_rules(frames: np.ndarray, brightest: np.ndarray, text: dict[Box, list[int]]) -> tuple[Corners | None, bool]:
    """The same without the network, from all frames, uint8 (T, H, W) or (T, H, W, 3), and the places with text.

    Here, None means the whole picture. The second value is False if nothing was recognised, so that there is no
    proposal at all.
    """
    variation = None
    if len(frames) > 1:
        sample = frames[np.unique(np.linspace(0, len(frames) - 1, 30).astype(int))]
        variation = (sample.mean(axis=3, dtype=np.float32) if sample.ndim == 4 else sample.astype(np.float32)).std(0)
    edge = max(3, min(brightest.shape) // 40)
    screen = min(np.median(brightest[:edge, :edge]), np.median(brightest[:edge, -edge:]))
    without_text = brightest.copy()
    for x0, y0, x1, y1 in text:
        box = without_text[y0:y1, x0:x1]
        if np.percentile(box, 25) <= screen + 8:  # text beside the picture must not count as part of it
            box[:] = screen
    # Title bars stand still. Boxes that come and go are more often speckle that looked like text.
    lasting = [box for box, shown_in in text.items() if 2 * len(shown_in) >= len(frames)]
    region = find_picture(without_text, variation, lasting)
    corners = propose_corners(brightest, region, text)
    if corners is None and len(lasting) > FEW_TEXTS:
        return None, False  # a screen with menus: proposing all of it would keep everything that is not text
    return corners, corners is not None or bool(region.any())


def by_both(frames: np.ndarray, brightest: np.ndarray, text: dict[Box, list[int]]) -> tuple[Corners | None, bool]:
    """Where `by_network` is not sure enough: `by_rules`, unless that leaves out what the network has colored. Then it
    is the shape that suits the map of the network best.

    The rules look for what is bright and moves. A Doppler curve is brighter than the small scan above it.
    """
    corners, is_proposed = by_rules(frames, brightest, text)
    if corners is None or _network() is None:
        return corners, is_proposed
    best = _upright(brightest)
    if best.corners is None or best.score < HINT:
        return corners, is_proposed
    area = cv2.resize(area_pixels(corners, brightest.shape).astype(np.float32), best.level.shape[::-1])
    return (corners if area[best.level > 0.5].mean() >= KEPT else best.corners), True


def are_apart(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two areas, bool (H, W), are different: one of them reaches beyond the other by more than APART. With
    this, `scripts/measure_area.py` tells how often a proposal is right."""
    farthest = 0.0
    for a, b in ((one, other), (other, one)):
        if (beyond := a & ~b).any():
            farthest = max(farthest, cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)[beyond].max())
    return bool(farthest > APART * one.shape[1])


def area_map(picture: np.ndarray) -> tuple[np.ndarray, float]:
    """For each pixel of the shrunk picture, how likely it belongs to the area, 0 to 1.

    The second value is the overlap with the map of the mirrored picture. It is 1 if they are the same, and low if the
    network is guessing.
    """
    square, (x, y, w, h) = _in_square(picture)
    maps = [_seen_by_network(np.ascontiguousarray(seen)) for seen in (square, square[..., ::-1])]
    level, mirrored = maps[0][y : y + h, x : x + w], maps[1][:, ::-1][y : y + h, x : x + w]
    return (level + mirrored) / 2, overlap(level > 0.5, mirrored > 0.5)


def _seen_by_network(square: np.ndarray) -> np.ndarray:
    if (level := graphics.run(MODEL, square, _example)) is None:
        network = _network()
        network.setInput(square)
        level = network.forward()
    return level.reshape(SIDE, SIDE)


def warm_up() -> None:
    """Begin to use the graphics card before the first file is there, because loading its libraries takes a second. The
    network for text follows with the first picture that is searched, if one is."""
    if graphics.may_be_used() and is_usable():
        graphics.prepare(MODEL, _example)


def _example() -> np.ndarray:
    """What the network sees of a drawn fan, for `graphics.prepare`."""
    rows, columns = np.mgrid[:SIDE, :SIDE]
    picture = np.where(np.hypot(rows, columns - SIDE / 2) < 0.8 * SIDE, 40 + (rows * columns) % 120, 0)
    return _in_square(picture.astype(np.uint8))[0]


def is_usable() -> bool:
    """False if the file of the network is missing or damaged. The rules then propose every area."""
    return MODEL.exists() and MODEL not in _damaged


def _network() -> cv2.dnn.Net | None:
    """The network of this thread, or None if there is none to use."""
    if not is_usable():
        return None
    if not hasattr(_own, "network"):
        try:
            _own.network = graphics.for_processor(MODEL)
        except cv2.error:
            _damaged.add(MODEL)
            return None
    return _own.network


def _in_square(picture: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """The network's input (1, 2, SIDE, SIDE): the picture in the middle of a square, and what of it is picture."""
    scale = SIDE / max(picture.shape)
    w, h = (max(1, round(side * scale)) for side in picture.shape[::-1])
    small = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = (SIDE - w) // 2, (SIDE - h) // 2
    square = np.zeros((1, 2, SIDE, SIDE), np.float32)
    square[0, 0, y : y + h, x : x + w] = small / 255
    square[0, 1, y : y + h, x : x + w] = 1
    # The root brings out dark tissue, which is what is hard to see
    square[0, 0] = np.sqrt(square[0, 0]) - 0.4
    return square, (x, y, w, h)
