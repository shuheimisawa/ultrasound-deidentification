"""Compares text on the picture with the labels that a person listed, such as R1 or Valsalva, to suggest some of them.

The text becomes black, and with it the label that the sonographer typed. This finds it again: a small network reads
each place with text, and every label of the list is scored against what it saw. Only a label of the list can result.
What the network read is never turned into text, so a name on the picture cannot reach the page or a file.

It is a suggestion, and a person decides about every file: a label can be wrong on the picture, or belong to the image
before.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).parent / "_models" / "label_reader.onnx"
HEIGHT = 32  # pixels of a line as the network sees it
NARROWEST = 32  # and its width, which is a multiple of WHOLE
WHOLE = 16
WIDEST = 80  # times as long as high: a longer line is cut off there
SMALLEST = 7  # pixels: no letters are lower
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+"  # what distinguishes labels. Capital and small letters are the same
# The columns of a reading: no letter, a space, a sign such as a hyphen or a point, the LETTERS, any other letter
NOTHING, SPACE, SIGN, FIRST = 0, 1, 2, 3
OTHER = FIRST + len(LETTERS)
LEAST = -7.0  # the logarithm of a lower score counts as this much, or one poor letter would decide alone
CLOSE = 2.0  # a label may be this much less likely than what the network would read without a list (logarithm)
SHORT = 1.0  # the same for a label of one or two letters, which resembles more other text
AHEAD = 1.5  # and it must be more likely than any other label by this much
NARROW = 1.5  # and a gap this much less likely a space than what the network would read ends a word as well

Box = tuple[int, int, int, int]  # left, top, right, bottom in pixels, right and bottom excluded

_own = threading.local()  # one network for each thread
_damaged: set[Path] = set()


def is_usable() -> bool:
    """False if the file of the network is missing or damaged. There are no suggestions then."""
    return MODEL.exists() and MODEL not in _damaged


def crop_of(frame: np.ndarray, box: Box) -> np.ndarray:
    """One place with text, uint8 (h, w), from a frame, uint8 (H, W) or (H, W, 3)."""
    x0, y0, x1, y1 = box
    part = frame[max(0, y0) : y1, max(0, x0) : x1]
    return part.copy() if part.ndim == 2 else part.max(axis=2)


def lines_of(crop: np.ndarray) -> list[np.ndarray]:
    """The lines of text in one place, from top to bottom, without the empty rows around them."""
    height, width = crop.shape
    if height < SMALLEST or width < SMALLEST // 2:
        return []
    # Letters have sharp edges from left to right. Tissue behind or above them is smoother
    steps = np.abs(np.diff(crop.astype(np.int16), axis=1))
    busy = np.sort(steps, axis=1)[:, -max(3, width // 10) :].mean(axis=1)
    is_line = busy > max(6, 0.18 * busy.max())
    edges = np.flatnonzero(np.diff(np.concatenate(([0], is_line.view(np.int8), [0]))))
    bands = [(int(top), int(bottom)) for top, bottom in edges.reshape(-1, 2)]
    joined: list[tuple[int, int]] = []
    for top, bottom in bands:  # the dot of an i is no line
        if joined and top - joined[-1][1] < 2:
            joined[-1] = joined[-1][0], bottom
        else:
            joined.append((top, bottom))
    tallest = max((bottom - top for top, bottom in joined), default=0)
    lines = []
    for top, bottom in joined:
        is_cut = (top == 0 or bottom == height) and len(joined) > 1  # a part of the line above or below
        if bottom - top >= max(SMALLEST - 1, 0.5 * tallest) and not (is_cut and bottom - top < 0.8 * tallest):
            edge = 1 + (bottom - top) // 6
            lines.append(crop[max(0, top - edge) : bottom + edge])
    return lines


def seen(line: np.ndarray) -> np.ndarray:
    """A line as the network wants it, float32 (HEIGHT, a multiple of WHOLE), from 0 to 1."""
    height = len(line)
    line = line[:, : WIDEST * height]
    wide = max(4, round(line.shape[1] * HEIGHT / height))
    line = cv2.resize(line, (wide, HEIGHT), interpolation=cv2.INTER_AREA if height > HEIGHT else cv2.INTER_LINEAR)
    low, high = np.percentile(line, (5, 99.5))
    result = np.zeros((HEIGHT, max(NARROWEST, -(-wide // WHOLE) * WHOLE)), np.float32)
    result[:, :wide] = np.clip((line - low) / max(24, high - low), 0, 1)
    if wide < result.shape[1]:
        result[:, wide:] = np.median(result[:, wide - 1])
    return result


def read(crops: list[np.ndarray]) -> list[np.ndarray]:
    """What the network sees in each place, float32 (steps, 4 + LETTERS): the logarithm of its scores.

    Several lines in one place follow one another, with a sign between them.
    """
    if not hasattr(_own, "network"):
        try:
            _own.network = cv2.dnn.readNetFromONNX(np.fromfile(MODEL, np.uint8))
        except cv2.error:
            _damaged.add(MODEL)
            raise
    return [_read(crop) for crop in crops]


_BREAK = np.full((1, OTHER + 1), LEAST, np.float32)
_BREAK[0, SIGN] = 0


def _read(crop: np.ndarray) -> np.ndarray:
    parts: list[np.ndarray] = []
    for line in lines_of(crop):
        _own.network.setInput(seen(line)[None, None])
        scores = _own.network.forward()[0]
        scores = np.maximum(scores - np.logaddexp.reduce(scores, axis=1, keepdims=True), LEAST).astype(np.float32)
        empty = scores[:, NOTHING] > -0.01  # of steps without a letter, one after the other, one is enough
        parts += [_BREAK, scores[~(empty & np.roll(empty, 1))]]
    return np.concatenate(parts[1:]) if parts else np.zeros((0, OTHER + 1), np.float32)


def tidy(text: str) -> str:
    """The form in which two spellings are the same label: r1, r 1, R-1 and Rt. 1 become R1."""
    words = _words(text)
    if len(words) > 1 and words[0] in _SIDES:
        words[0] = _SIDES[words[0]]
    result = ""
    for word in words:
        word = _FULL.get(word, word)
        result += "." + word if result[-1:].isdigit() and word[0].isdigit() else word  # 10:00 is not 1000
    return result


_SIDES = {"R": "R", "RT": "R", "RIGHT": "R", "L": "L", "LT": "L", "LEFT": "L"}
_FULL = {"RIGHT": "RT", "LEFT": "LT"}
_SAME = [  # words that sonographers type for one another. TX and SUPN are left out: they mean something else as well
    *(("TRANS", "TRV", "TRAN", "TRANSVERSE"), ("SAG", "SAGITTAL"), ("COR", "CORO", "CORONAL"), ("OBL", "OBLIQUE")),
    *(("LONG", "LONGITUDINAL"), ("ANT", "ANTERIOR"), ("POST", "POSTERIOR"), ("MED", "MEDIAL"), ("LAT", "LATERAL")),
    *(("SUP", "SUPR", "SUPERIOR"), ("INF", "INFERIOR"), ("PROX", "PROXIMAL"), ("DIST", "DISTAL")),
    *(("GB", "GALLBLADDER"), ("SUBX", "SUBXIPHOID")),
]
_ALSO = {word: [each for each in words if each != word] for words in _SAME for word in words}


def _words(text: str) -> list[str]:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).upper()
    words = re.findall(r"[^\W_]+|\+", plain)
    if words and (side := re.fullmatch(r"(RT|LT|RIGHT|LEFT)(\d\w*)", words[0])):  # "Rt1" is typed without the space
        words[:1] = side.groups()
    return words


def _spellings(label: str) -> list[list[str]]:
    """How the label can be typed, as words: R1 also as RT 1 and RIGHT 1."""
    words = _words(label)
    if words and (zone := re.fullmatch(r"([RL])(\d\w*)", words[0])):
        words[:1] = zone.groups()
    if len(words) > 1 and words[0] in _SIDES:
        side = _SIDES[words[0]]
        return [[first, *words[1:]] for first in _SIDES if _SIDES[first] == side]
    if len(words) == 1 and words[0] in _SIDES and len(words[0]) > 1:  # Right, but not the R of the probe
        return [[word] for word in _SIDES if _SIDES[word] == _SIDES[words[0]] and len(word) > 1]
    return [words]


def _others(label: str) -> list[list[str]]:
    """The same with one word in another common form, such as TRV for TRANS."""
    return [
        [*words[:i], other, *words[i + 1 :]]
        for words in _spellings(label)
        for i, word in enumerate(words)
        for other in _ALSO.get(word, ())
    ]


def best_match(readings: list[np.ndarray], labels: list[str]) -> list[str | None]:
    """For each place, the label that is all of its text, or None. Of two spellings of one label, the first counts."""
    known = _Known(labels)
    chosen = known.compare([(k, 0, len(reading), 0) for k, reading in enumerate(readings) if len(reading)], readings)
    return [chosen.get((k, 0, len(reading), 0)) for k, reading in enumerate(readings)]


def labels_in(readings: list[np.ndarray], labels: list[str]) -> list[list[str]]:
    """For each place, all labels in its text, from left to right: Right, Long and Liver in "Right Long Liver".

    A label must be one or more whole words. Of labels that share a word, the longest counts. If the list has both
    "Free fluid" and "No free fluid", the short one must not follow a word that was not understood: it could be the No.
    """
    known, ends_another = _Known(labels), _ends_of_others(labels)
    spans = [(k, *span) for k, reading in enumerate(readings) for span in _spans(reading, known.most_words)]
    chosen = known.compare(spans, readings)
    result: list[list[str]] = []
    for k in range(len(readings)):
        taken: list[tuple[int, int, str]] = []
        for (_, start, end, _), label in sorted(
            ((span, label) for span, label in chosen.items() if span[0] == k), key=lambda each: each[0][1] - each[0][2]
        ):
            if all(end <= first or start >= last for first, last, _ in taken):
                taken.append((start, end, label))
        letters = np.flatnonzero(readings[k].argmax(axis=1) >= FIRST) if len(readings[k]) else []
        result.append([])
        for start, _, label in sorted(taken):
            before = max((step for step in letters if step < start), default=None)
            is_clear = before is None or any(first <= before < last for first, last, _ in taken)
            if label not in result[-1] and (is_clear or label not in ends_another):
                result[-1].append(label)
    return result


def _ends_of_others(labels: list[str]) -> set[str]:
    """Labels that are the last words of a longer one."""
    words = {label: _words(label) for label in labels}
    return {
        label
        for label, mine in words.items()
        if mine and any(len(other) > len(mine) and other[-len(mine) :] == mine for other in words.values())
    }


def _spans(reading: np.ndarray, most_words: int) -> list[tuple[int, int, float]]:
    """Where one or more whole words begin and end in a reading, and what it costs to end them there.

    A narrow space is easy to miss. So a gap that is only likely to be one can end a word as well, for the difference
    to what is more likely. A number such as 1.5 is one word.
    """
    if not len(reading):
        return []
    best = reading.argmax(axis=1)
    letters = np.flatnonzero(best >= FIRST).tolist()
    if not letters:
        return []
    apart = np.maximum(reading[:, SPACE], reading[:, SIGN]) - reading.max(axis=1)
    starts, ends = [(letters[0], 0.0)], []
    for one, two in zip(letters, letters[1:]):
        if two == one + 1 or (_is_digit(best[one]) and _is_digit(best[two]) and SPACE not in best[one + 1 : two]):
            continue
        cost = -float(apart[one + 1 : two].max())
        if cost < NARROW:
            ends.append((one + 1, cost))
            starts.append((two, cost))
    ends.append((letters[-1] + 1, 0.0))
    for word, (after, _) in enumerate(starts[1:]):
        if _is_digit(best[ends[word][0] - 1]) and not _is_digit(best[starts[word][0]]) and _has_point(best[after:]):
            ends[word] = ends[word][0], np.inf  # L1 in "L1 2.31 cm" is the name of a measured line, and no zone
    # A step before and after them belongs to them as well: the network can say a letter a little late
    return [
        (max(0, start - 1), min(len(reading), end + 1), before + after)
        for i, (start, before) in enumerate(starts)
        for end, after in ends[i : i + most_words]
    ]


def _is_digit(column: int) -> bool:
    return FIRST + 26 <= column < FIRST + 36


def _has_point(best: np.ndarray) -> bool:
    """Whether a number such as 2.31 begins here."""
    seen_point = False
    for column in best:
        if _is_digit(column) and seen_point:
            return True
        if not _is_digit(column) and column not in (NOTHING, SIGN):
            return False
        seen_point |= column == SIGN
    return False


class _Known:
    """The labels of a list in all their spellings, as columns of a reading."""

    def __init__(self, labels: list[str]):
        self.labels, self.of, rows, seen_before = labels, [], [], set()
        self.are_short = np.array([len(tidy(label)) < 3 for label in labels], bool)
        self.most_words = 1
        # The labels themselves come first: if the list has Trans and Transverse, these are two labels
        for number, forms in [*enumerate(map(_spellings, labels)), *enumerate(map(_others, labels))]:
            for words in forms:
                letters = "".join(words)
                if not letters or letters in seen_before or any(letter not in LETTERS for letter in letters):
                    continue
                seen_before.add(letters)
                self.most_words = max(self.most_words, len(words) + 1)
                rows.append(_row(words))
                self.of.append(number)
        self.sizes = np.array([len(row) // 2 for row in rows], int)
        self.rows = np.full((len(rows), max(map(len, rows), default=1)), NOTHING)
        for row, columns in zip(self.rows, rows):
            row[: len(columns)] = columns
        self.may_skip = np.zeros(self.rows.shape, bool)  # two different letters may follow without a gap between them
        self.may_skip[:, 3::2] = self.rows[:, 3::2] != self.rows[:, 1:-2:2]
        self.of = np.array(self.of, int)

    def compare(self, spans: list[tuple[int, int, int, float]], readings: list[np.ndarray]) -> dict:
        """The label that stands in each span (reading, start, end, cost), without the spans that hold none."""
        if not spans or not len(self.rows):
            return {}
        steps = np.array([end - start for _, start, end, _ in spans])
        padded = np.zeros((len(spans), steps.max(), ANY + 1), np.float32)
        for part, (k, start, end, _) in zip(padded, spans):
            part[: end - start, :GAP] = readings[k][start:end]
        padded[..., GAP] = padded[..., (NOTHING, SPACE)].max(axis=2)
        padded[..., ANY] = padded[..., (GAP, SIGN)].max(axis=2)
        free = padded[..., :GAP].max(axis=2).sum(axis=1) + [cost for *_, cost in spans]
        # Only labels with about as many letters as the network would read
        best = padded[..., :GAP].argmax(axis=2)
        best[np.arange(best.shape[1]) >= steps[:, None]] = NOTHING
        new = np.diff(best, axis=1, prepend=NOTHING) != 0
        letters = (new & (best >= FIRST)).sum(axis=1)
        which, words = np.nonzero(np.abs(letters[:, None] - self.sizes) <= 1 + self.sizes // 5)
        if not len(which):
            return {}
        fit = np.full((len(spans), len(self.labels)), -np.inf, np.float32)
        np.maximum.at(fit, (which, self.of[words]), self._fit(padded, steps, which, words))
        order = np.sort(fit, axis=1)
        second = order[:, -2] if fit.shape[1] > 1 else np.full(len(fit), -np.inf)
        likely = fit.argmax(axis=1)
        close = np.where(self.are_short[likely], SHORT, CLOSE)
        good = (order[:, -1] >= free - close) & (order[:, -1] >= second + AHEAD)
        return {spans[k]: self.labels[likely[k]] for k in np.flatnonzero(good)}

    def _fit(self, padded: np.ndarray, steps: np.ndarray, which: np.ndarray, words: np.ndarray) -> np.ndarray:
        """How likely the word `words[i]` is all that stands in the span `which[i]`, as a logarithm.

        The network says for each step from left to right which letter is there, or nothing. A word fits if its letters
        follow one another, each for one or more steps, with nothing between them or not.
        """
        columns, may_skip, ends = self.rows[words], self.may_skip[words], 2 * self.sizes[words]
        each, steps = np.arange(len(words)), steps[which]
        state = np.full(columns.shape, -1e6, np.float32)
        result = np.empty(len(words), np.float32)
        state[:, :2] = padded[which, 0][each[:, None], columns[:, :2]]
        for step in range(1, steps.max() + 1):
            done = np.flatnonzero(steps == step)
            result[done] = np.maximum(state[done, ends[done]], state[done, ends[done] - 1])
            if step == steps.max():
                break
            before = state
            state = before.copy()
            np.maximum(state[:, 1:], before[:, :-1], out=state[:, 1:])
            np.maximum(state[:, 2:], np.where(may_skip[:, 2:], before[:, :-2], -1e6), out=state[:, 2:])
            state += padded[which[:, None], step, columns]
        return result


GAP, ANY = OTHER + 1, OTHER + 2  # no letter or a space, and these or a sign


def _row(words: list[str]) -> list[int]:
    """The columns of a word: its letters, and what may stand before, between and after them.

    Spaces do not count, and signs do not between words and beside a number: R-1 is R1. But M-L is not ML, 1.2 is not
    12, and -4 or 4- on a scale is not 4.
    """
    letters = "".join(words)
    ends = set(np.cumsum([len(word) for word in words]).tolist())
    result = [NOTHING if letters.isdigit() else ANY]
    for number, letter in enumerate(letters, 1):
        result.append(FIRST + LETTERS.index(letter))
        digits = letter.isdigit() + letters[number : number + 1].isdigit()
        inside = ANY if number in ends else (GAP, ANY, NOTHING)[digits]
        result.append(result[0] if number == len(letters) else inside)
    return result
