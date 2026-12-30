"""Detects burned-in text in the frames of an ultrasound file: names, dates, hospital, scanner settings.

A small network marks the lines of text. It was trained for this program on ultrasound images with synthetic text of
many fonts, scripts, sizes, colors and directions (see `_models/README.md`). Of a video, it receives every fourth frame
and, for every eight frames, the darkest and the brightest value of each pixel. Moving tissue becomes dark in the first,
while a static name remains bright. The second shows what was on the empty part of the screen for a single frame only.
With each picture, it receives how much every pixel changes within the eight frames: a name stands still, while an ECG
is drawn from left to right.

It also detects nearly black text on black, better than a person does: such text becomes legible in a brighter copy.

It does not read, so it cannot distinguish a name from a depth. It misses text that is hardly brighter than the tissue;
`scripts/measure_text_search.py` counts how often. A person therefore reviews every file.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import count
from pathlib import Path

import cv2
import numpy as np

from ultrasound_deidentification import graphics, processor
from ultrasound_deidentification.config import CORES

MODEL = Path(__file__).parent / "_models" / "burned_in_text.onnx"
# Networks at the same time: each needs 150 to 300 MB, and more than three are hardly faster. A computer with few cores
# has little memory, too.
NETWORKS = min(3, max(2, int(CORES) // 2))
WITH_CARD = min(4, max(2, int(CORES) // 2))  # the same if the graphics card runs them, see `graphics`
TOGETHER = 8  # frames of a video whose darkest and brightest values the network sees
EVERY = 4  # and it sees every fourth frame, because moving text is lost in the darkest and brightest values
LONG_SIDE = 1024  # pixels; smaller pictures are enlarged, because small letters get lost
# The network finds letters of up to about 120 pixels. A picture that is enlarged by more than LARGEST can hold larger
# ones, and so can one whose short side has more than HIGHEST pixels: then the network sees half the size as well
LARGEST, HIGHEST = 2.0, 1200
# Pixels of a picture as the network sees it. For each million, a network takes 125 MB and keeps them, so of the
# pictures with more, such as photos of a screen, only one is searched at a time. Full HD is below
LARGE = 2_500_000
# With more than 44 million, as from the camera of a phone, OpenCV crashes, and the app with it. So the network sees a
# picture with more than TILE x TILE in tiles. A score depends on what is up to 385 pixels away: they overlap by more
TILE, REACH = 4096, 416  # multiples of 32
PLANES = 4  # what the network sees: red, green and blue, and how much each pixel changes between the frames
CELL = 4  # the network gives one score for 4 x 4 pixels
LIKELY, SURE = 0.4, 0.6  # its score for text, from 0 to 1: of each cell, and on average in a line
CERTAIN = 0.9  # the score of cells inside a line. Between two lines that touch, it is lower
FAINT = 0.05  # and of each cell that belongs to such a line as well, if it hangs together with it: its faint letters
EDGE = 0.18  # what becomes black is larger than the marked line by this part of its height, and by 2 pixels
# On dark ground, it is at least this many pixels. JPEG spreads faint traces of a letter over its block of 8 x 8 pixels,
# and on black, a comparison with drawn names could tell from them which one it was
BLOCK = 8
GAP = 18  # cells: a shorter gap in a line becomes black, because the network can miss letters in the middle of a name
SAME = 0.5  # boxes that share more than this are one place
INSIDE = 0.8  # so are boxes of which one covers this much of the other. Lines set close together share up to 0.6
# The network misses letters that are only a few gray levels brighter than a black screen. So where nothing in the
# neighborhood is brighter than DIM, all of it is raised to about that level, but by no more than the factor MOST.
DIM, MOST, NEIGHBOURHOOD = 64, 16, 31  # gray levels, factor, pixels
RAISED = np.clip(DIM / np.maximum(np.arange(256), 1), 1, MOST).astype(np.float32)  # brightest value there -> factor
DARK = 32  # gray levels: a screen hardly shows letters below that
LINE = 1.8  # how many times as long as high the box around three letters is, at least
SMALLEST = 7  # pixels: the height of a box around the smallest letters that can be read

Box = tuple[int, int, int, int]  # left, top, right, bottom in pixels, right and bottom excluded
Due = Callable[[], tuple]  # how soon a result is needed, as numbers that can be compared

_own = threading.local()  # one network for each thread, because a network looks at one picture at a time
_damaged: set[Path] = set()  # files that OpenCV could not load as a network
_large = threading.Lock()
_marking = threading.Lock()


class Stopped(Exception):
    """The result is no longer needed."""


class _Networks:
    """The threads that search, for `with networks`. Each loads networks of its own.

    All files that are open at the same time share them, so that there are never more networks in memory. Together they
    take what is due first, because a person looks at the files one after the other. For one machine, it is proven that
    no other order makes the longest delay shorter (the rule of the earliest due date).
    """

    def __init__(self):
        # Two locks: whoever closes the threads waits for them, and they need the second one to finish. A new user waits
        # until the old threads are gone, so that their networks are never in memory together
        self._users, self._threads, self._door = 0, None, threading.Lock()
        self._waiting, self._ticket, self._lock = [], count(), threading.Lock()  # pictures, in the order they came

    def __enter__(self) -> None:
        with self._door:
            if not self._users:
                self._threads = ThreadPoolExecutor(WITH_CARD if graphics.may_be_used() else NETWORKS, "text")
            self._users += 1

    def __exit__(self, *_: object) -> None:
        with self._door:
            self._users -= 1
            if not self._users:
                self._threads.shutdown()

    def map(self, due: Due, function: Callable, parts: list) -> list:
        """The results of `function` for all parts. The part with the lowest `due()` goes first.

        If one of them fails, nobody needs the others: those that still wait are dropped.
        """
        results = [Future() for _ in parts]
        with self._lock:
            for part, result in zip(parts, results):
                self._waiting.append((due, next(self._ticket), function, part, result))
        try:
            for _ in parts:
                self._threads.submit(self._do_the_most_urgent)
            return [result.result() for result in results]
        except BaseException:
            with self._lock:
                self._waiting = [each for each in self._waiting if each[-1] not in results]
            raise

    def do(self, due: Due, function: Callable):
        """The result of `function()`, which waits for its turn in the same way."""
        return self.map(due, lambda _: function(), [None])[0]

    def _do_the_most_urgent(self) -> None:
        with self._lock:
            if not self._waiting:  # the part that this turn was for has been dropped
                return
            # Asked anew each time, because the person has gone on
            first = min(self._waiting, key=lambda each: (each[0](), each[1]))
            self._waiting.remove(first)
        *_, function, part, result = first
        try:
            result.set_result(function(part))
        except Exception as error:  # reported by the caller of this part
            result.set_exception(error)


networks = _Networks()


def text_in_frames(
    frames: np.ndarray,
    due: Due = lambda: (),
    stopped: Callable[[], bool] = lambda: False,
    marked: np.ndarray | None = None,
) -> list[list[Box]]:
    """Boxes around the text in every frame, uint8 (T, H, W) or (T, H, W, 3).

    `marked`, bool (H, W), gets the text itself, of all frames together: see `text_boxes`.
    `due`: of files that are searched at the same time, the one with the lowest `due()` goes first. Raises `Stopped` as
    soon as `stopped()` is true.
    """

    def search(part: np.ndarray) -> list[Box]:
        if stopped():
            raise Stopped
        return _in_part(part, marked)

    parts = [frames[start : start + TOGETHER] for start in range(0, len(frames), TOGETHER)]
    with networks:
        found = networks.map(due, search, parts)
    return [boxes for part, boxes in zip(parts, found) for _ in part]


def places(found: list[list[Box]]) -> dict[Box, list[int]]:
    """The places with text in a whole file, each with the frames that show it.

    The box around a name that stands still can differ by a few pixels from frame to frame, and still is one place.
    """
    boxes, shown_in = [], []
    for number, in_frame in enumerate(found):
        for box in in_frame:
            for k, place in enumerate(boxes):
                if _area(_common(box, place)) > SAME * _area(_around(box, place)):
                    boxes[k] = _around(box, place)
                    shown_in[k].append(number)
                    break
            else:
                boxes.append(box)
                shown_in.append([number])
    merged = {}  # because two places can have grown into the same box
    for box, numbers in zip(boxes, shown_in):
        merged[box] = sorted({*merged.get(box, ()), *numbers})
    return merged


def text_boxes(picture: np.ndarray, marked: np.ndarray | None = None, change: np.ndarray | None = None) -> list[Box]:
    """Boxes around the text in one picture, uint8 (H, W) or (H, W, 3).

    What is text inside these boxes becomes True in `marked`, bool (H, W). A slanted line fills only a part of its box,
    and lines that touch can form a frame around the ultrasound image, which must not become black with them.
    `change`, uint8 (H, W): how much each pixel changes between the frames of a video, see `_change`.
    """
    marked = np.zeros(picture.shape[:2], bool) if marked is None else marked
    short_side, long_side = sorted(picture.shape[:2])
    scale = max(1.0, LONG_SIDE / long_side)
    scales = [scale, scale / 2] if scale > LARGEST else [scale]
    while short_side * scales[-1] > HIGHEST:
        scales.append(scales[-1] / 2)
    boxes = [box for scale in scales for box in _enlarged(picture, scale, marked, change)]
    return boxes if len(scales) == 1 else _joined(boxes)


def _enlarged(picture: np.ndarray, scale: float, marked: np.ndarray, change: np.ndarray | None) -> list[Box]:
    h, w = picture.shape[:2]
    width, height = (max(32, 32 * round(side * scale / 32)) for side in (w, h))  # the network needs multiples of 32
    score = _score(picture, width, height, change)
    likely = score > LIKELY
    _, names, lines, _ = cv2.connectedComponentsWithStats(likely.astype(np.uint8))
    total = np.bincount(names.ravel(), score.ravel())
    is_sure = total >= SURE * lines[:, cv2.CC_STAT_AREA]
    # Speckle can resemble faint text, but is not SURE on average. If such an area surrounds a line of which the network
    # is certain, the line counts nevertheless
    likely &= is_sure[names] | (score > CERTAIN)
    _, names, lines, _ = cv2.connectedComponentsWithStats(likely.astype(np.uint8))
    _, faint = cv2.connectedComponents((score > FAINT).astype(np.uint8))
    across, down = CELL * w / width, CELL * h / height
    sure, pieces = np.zeros(score.shape, bool), []
    lying, standing = np.zeros((2, *score.shape), np.uint8)  # those of them that are not slanted, by their direction
    for number, (x, y, line_w, line_h, area) in enumerate(lines[1:].tolist(), 1):
        if area < 3:  # a few pixels are no letter
            continue
        edge = EDGE * min(line_w * across, line_h * down) + 2
        box = (
            max(0, int(x * across - edge)),
            max(0, int(y * down - edge)),
            min(w, int(np.ceil((x + line_w) * across + edge))),
            min(h, int(np.ceil((y + line_h) * down + edge))),
        )
        # Saving as JPEG or video leaves dark spots around the tissue. Only a line of letters counts there
        if _is_line(box) or not is_dark(picture, box):
            line = names[y : y + line_h, x : x + line_w] == number
            sure[y : y + line_h, x : x + line_w] |= line
            if 2 * area > line_w * line_h:
                (lying if line_w > line_h else standing)[y : y + line_h, x : x + line_w] |= line
            pieces.append(faint[y, x + int(line[0].argmax())])
    if not pieces:
        return []
    # One click must keep one line. Letters that reach down connect it with the next one, and faint cells do so as well,
    # but only its inner cells are CERTAIN. Each other cell belongs to the nearest of these
    core = sure & (score > CERTAIN)
    core |= sure & ~np.isin(names, names[core])  # a line without any
    _, nearest = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5)
    nearest[~(np.isin(faint, pieces) | _closed(lying, (GAP + 1, 1)) | _closed(standing, (1, GAP + 1)))] = 0
    dark = _brightest_colour(picture) < DARK
    return [_mark(nearest == line, (across, down), dark, marked) for line in range(1, nearest.max() + 1)]


def _closed(lines: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The cells of lines, uint8, and of the gaps in them that are smaller than `size` (across, down)."""
    # With room around them, or a gap next to the border of the picture would stay
    closed = cv2.morphologyEx(np.pad(lines, GAP), cv2.MORPH_CLOSE, np.ones(size[::-1], np.uint8))
    return closed[GAP:-GAP, GAP:-GAP] > 0


def _mark(cells: np.ndarray, cell: tuple[float, float], dark: np.ndarray, marked: np.ndarray) -> Box:
    """Mark the pixels of a line and an edge around them. `cells`, bool: of the whole score. `dark`, bool (H, W): where
    the edge is wider. Returns their box."""
    x, y, line_w, line_h = cv2.boundingRect(cells.astype(np.uint8))
    across, down = cell
    inside = np.pad(cells[y : y + line_h, x : x + line_w], 1).astype(np.uint8)
    height = (2 * cv2.distanceTransform(inside, cv2.DIST_L2, 5).max() - 1) * min(cell)  # of the line, in pixels
    edge = EDGE * height + 2
    h, w = marked.shape
    wide = max(edge, BLOCK)
    x0, y0 = max(0, int(x * across - wide)), max(0, int(y * down - wide))
    x1, y1 = min(w, int(np.ceil((x + line_w) * across + wide))), min(h, int(np.ceil((y + line_h) * down + wide)))
    columns, rows = (np.arange(x0, x1) + 0.5) / across, (np.arange(y0, y1) + 0.5) / down
    beside = ~cells[np.ix_(rows.astype(int), columns.astype(int))]
    ys, xs = np.nonzero(cells)  # in a tiny picture, a line can lie between the centers of the pixels
    beside[((ys + 0.5) * down).astype(int) - y0, ((xs + 0.5) * across).astype(int) - x0] = False
    distance = cv2.distanceTransform(beside.astype(np.uint8), cv2.DIST_L2, 5)
    near = (distance <= edge) | ((distance <= wide) & dark[y0:y1, x0:x1])
    with _marking:  # several threads search the parts of one video
        marked[y0:y1, x0:x1] |= near
    left, top, wide, high = cv2.boundingRect(near.astype(np.uint8))
    return x0 + left, y0 + top, x0 + left + wide, y0 + top + high


def beside(marked: np.ndarray, area: np.ndarray) -> np.ndarray:
    """What becomes black of one place with text, bool (H, W), if `area`, bool (H, W), is retained.

    Many scanners draw a lone letter next to the tip of the scan, the P of the probe. What is outside the area becomes
    black anyway. If most of the letter is there, only half of the wide edge around it covers the tissue. A line of
    text, which can be a name, keeps all of its edge.
    """
    h, w = marked.shape
    if _is_line((0, 0, w, h)):
        return marked
    half = BLOCK // 2
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1, 2 * half + 1))
    inner = cv2.erode(np.pad(marked, half).astype(np.uint8), disk)[half:-half, half:-half] > 0
    return marked & (~area | inner) if 2 * (inner & area).sum() < inner.sum() else marked


def _score(picture: np.ndarray, width: int, height: int, change: np.ndarray | None = None) -> np.ndarray:
    """How likely each cell of a picture is text, 0 to 1, if the network sees the picture at this size."""
    is_large = width * height > LARGE
    with _large if is_large else contextlib.nullcontext():
        try:
            seen = _as_seen(cv2.resize(picture, (width, height)), change)
            return _in_tiles(seen) if width * height > TILE * TILE else _answer(seen)
        finally:
            if is_large:  # also after a failure, or the thread would keep this memory until the folder is done
                for kept in ("input", "network"):
                    vars(_own).pop(kept, None)


def _answer(seen: np.ndarray) -> np.ndarray:
    """The scores of the network for what `_as_seen` gives."""
    score = None
    if is_usable():
        for engine in (graphics, processor):  # the fastest first
            if (score := engine.run(MODEL, seen, lambda: _with_text(seen))) is not None:
                break
    if score is None:
        network = _network()
        network.setInput(seen)
        score = network.forward()
    return score[0, 0]


def _in_tiles(seen: np.ndarray) -> np.ndarray:
    """The same, but the network gets no more than TILE x TILE pixels at a time."""
    height, width = seen.shape[2:]
    score, step = np.empty((height // CELL, width // CELL), np.float32), TILE - 2 * REACH
    for top in range(0, height, step):
        for left in range(0, width, step):
            y, x = max(0, top - REACH), max(0, left - REACH)
            tile = np.ascontiguousarray(seen[:, :, y : top + step + REACH, x : left + step + REACH])
            part = _answer(tile)[(top - y) // CELL :, (left - x) // CELL :][: step // CELL, : step // CELL]
            score[top // CELL :, left // CELL :][: step // CELL, : step // CELL] = part
    return score


def _as_seen(picture: np.ndarray, change: np.ndarray | None = None) -> np.ndarray:
    """A picture as the network wants it, float32 (1, PLANES, H, W), with its dark parts raised. The last plane is
    `change`, or zero for a single picture. Good until the next call in this thread: with new memory for every picture,
    clearing that took longer than all the rest."""
    planes = cv2.split(picture)
    height, width = picture.shape[:2]
    if getattr(_own, "input", np.empty(0)).shape != (1, PLANES, height, width):
        _own.input = np.empty((1, PLANES, height, width), np.float32)
    brightest = planes[0] if len(planes) == 1 else cv2.max(cv2.max(planes[0], planes[1]), planes[2])
    around = cv2.dilate(brightest, np.ones((NEIGHBOURHOOD, NEIGHBOURHOOD), np.uint8))
    factor = cv2.LUT(around, RAISED)
    factor = cv2.blur(factor, (NEIGHBOURHOOD, NEIGHBOURHOOD))  # a sudden step could look like a letter
    for place, plane in zip(_own.input[0], planes):
        place[:] = cv2.multiply(plane, factor, dtype=cv2.CV_8U)
    if len(planes) == 1:
        _own.input[0, 1:3] = _own.input[0, 0]
    if change is None:
        _own.input[0, 3] = 0
    else:
        how = cv2.INTER_AREA if width < change.shape[1] else cv2.INTER_LINEAR
        _own.input[0, 3] = cv2.resize(change, (width, height), interpolation=how)
    return _own.input


def _with_text(seen: np.ndarray) -> np.ndarray:
    """A copy of what `_as_seen` gives, with text in it: the example for `graphics.prepare`. Of a large picture, only a
    part: the card would keep the memory for all of it, and the processor would need as much again beside the search."""
    seen = seen[:, :, :LONG_SIDE, :LONG_SIDE].copy()
    drawn = np.zeros(seen.shape[2:], np.uint8)
    cv2.putText(drawn, "NAME 01", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    seen[:, :3] = np.maximum(seen[:, :3], drawn)
    return seen


def is_usable() -> bool:
    """False if the file of the network is missing or damaged. No file can be searched then, and none approved."""
    return MODEL.exists() and MODEL not in _damaged


def _network() -> cv2.dnn.Net:
    """The network of this thread. Without one, the search fails: a file must never pass as free of text unsearched."""
    if not hasattr(_own, "network"):
        try:
            _own.network = graphics.for_processor(MODEL)
        except cv2.error:
            _damaged.add(MODEL)
            raise
    return _own.network


def is_dark(picture: np.ndarray, box: Box) -> bool:
    """Whether a person would hardly see on a screen what is in this box."""
    x0, y0, x1, y1 = box
    return bool(np.percentile(picture[y0:y1, x0:x1], 99) < DARK)


def _brightest_colour(picture: np.ndarray) -> np.ndarray:
    return picture if picture.ndim == 2 else cv2.max(cv2.max(picture[..., 0], picture[..., 1]), picture[..., 2])


def _is_line(box: Box) -> bool:
    short, long = sorted((box[2] - box[0], box[3] - box[1]))
    return short >= SMALLEST and long > LINE * short


def _in_part(part: np.ndarray, marked: np.ndarray | None) -> list[Box]:
    if len(part) > 1:
        darkest, brightest = part.min(axis=0), part.max(axis=0)
        change = _change(darkest, brightest)
        # Where the image was frozen, all of these pictures are the same
        pictures = [darkest, brightest, *part[EVERY // 2 :: EVERY]] if change.any() else [part[0]]
    else:
        pictures, change = [part[0]], None
    return _joined([box for picture in pictures for box in text_boxes(picture, marked, change)])


def _change(darkest: np.ndarray, brightest: np.ndarray) -> np.ndarray:
    """How much each pixel changes between some frames, uint8 (H, W): its largest value minus its smallest one, of the
    color in which it changes most."""
    return _brightest_colour(cv2.absdiff(brightest, darkest))


def _joined(boxes: list[Box]) -> list[Box]:
    # Several pictures show the same line of text, or one shows only a part of it
    kept = []
    for box in boxes:
        while twin := next(
            (other for other in kept if _area(_common(box, other)) > INSIDE * min(_area(box), _area(other))), None
        ):
            kept.remove(twin)
            box = _around(box, twin)
        kept.append(box)
    return kept


def _common(a: Box, b: Box) -> Box:
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _around(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])
