"""Overview of all images of a folder, for `gallery.js`. Read-only."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import count, groupby
from pathlib import Path

import cv2
import numpy as np

from ultrasound_deidentification.app.server import File
from ultrasound_deidentification.files import (
    IMAGE_TYPES,
    VIDEO_TYPES,
    DataError,
    as_shown,
    content_type,
    preview,
    read_pixels,
)
from ultrasound_deidentification.names import is_outline, label, shown_name
from ultrasound_deidentification.originals import is_hidden
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

MOST = 5000  # images shown at once
SMALL, LARGE = 420, 1400  # pixels, longest side of an image among the others and alone
SHOWN = 60  # frames of a video, evenly spaced
GROUPS = 30  # with more folders than this, they are patients rather than datasets or classes, and need no headings
_numbers = count(1)


@dataclass(frozen=True)
class Entry:
    """One image or video."""

    path: Path
    group: str


class Gallery:
    """The images in `folder` and in the folders inside it. `hides_names`: the names of files and folders may name
    patients."""

    def __init__(self, folder: Path, hides_names: bool = False):
        self.number = next(_numbers)  # in every address: the browser would show the picture of the last folder again
        self.folder, self.hides_names = folder, hides_names
        self.entries, self.total = _entries(folder)
        self._opening = threading.Lock()
        self._opened = lru_cache(1)(self._read)

    def in_words(self) -> dict:
        """What the page needs to show everything."""
        by_group = groupby(enumerate(self.entries), lambda pair: pair[1].group)
        groups = [
            {"name": self._heading(name, number), "images": [[i, self._name(i)] for i, _ in entries]}
            for number, (name, entries) in enumerate(by_group, 1)
        ]
        folder = shown_name(self.folder) if self.hides_names else self.folder.name
        return {"number": self.number, "folder": folder, "total": self.total, "groups": groups}

    def small(self, i: int) -> File:
        """An image among the others. Of a video, the frame in the middle."""
        entry = self._entry(i)
        with _unnamed():
            picture = preview(entry.path)
        return _jpeg(picture, SMALL, 84)

    def about(self, i: int) -> dict:
        """Of an image that is shown alone: the numbers of the shown frames, and how fast they follow each other."""
        return self._open(i)[1]

    def large(self, i: int, k: int) -> File:
        """One of the shown frames of an image that is shown alone."""
        frames, _ = self._open(i)
        if not 0 <= k < len(frames):
            raise LookupError
        return _jpeg(frames[k], LARGE, 92)

    def _open(self, i: int) -> tuple[list[np.ndarray], dict]:
        self._entry(i)
        with self._opening:  # a long video fills much memory, so only one is open
            return self._opened(i)

    def _read(self, i: int) -> tuple[list[np.ndarray], dict]:
        entry = self.entries[i]
        with _unnamed():
            pixels = read_pixels(entry.path, colour=True)
        frames = as_shown(pixels)
        shown = np.unique(np.linspace(0, len(frames) - 1, min(len(frames), SHOWN)).round().astype(int)).tolist()
        about = {
            "frames": len(frames),
            "numbers": [t + 1 for t in shown],
            "fps": pixels.fps * len(shown) / len(frames),
        }
        return [_fitted(frames[t], LARGE) for t in shown], about

    def _entry(self, i: int) -> Entry:
        if not 0 <= i < len(self.entries):
            raise LookupError
        return self.entries[i]

    def _heading(self, group: str, number: int) -> str:
        """The name of a folder inside. If something in it is hidden, its number tells it from the others."""
        shown = shown_name(Path(group)) if self.hides_names else group
        return group if shown == group else f"folder {number} ({shown})"

    def _name(self, i: int) -> str:
        path = self.entries[i].path
        return label(path, i + 1) if self.hides_names else path.relative_to(self.folder).as_posix()


@contextmanager
def _unnamed() -> Iterator[None]:
    """What goes wrong is told without the name of the file, which can be that of a patient."""
    try:
        yield
    except (DataError, OSError):
        raise DataError("The file cannot be read.") from None


def _entries(folder: Path) -> tuple[list[Entry], int]:
    """The images, folder by folder, and how many there are in all. Mask files are no scans."""
    images = []
    for path in _files(folder):
        inside = path.relative_to(folder)
        if not is_outline(inside):
            images.append((inside.parts[0] if inside.parts[1:] else "", path))
    is_grouped = len({group for group, _ in images}) <= GROUPS
    found = [Entry(path, group if is_grouped else "") for group, path in images]
    return sorted(found, key=lambda entry: (entry.group, entry.path))[:MOST], len(found)


def _files(folder: Path) -> list[Path]:
    found = []
    for place, inside, names in os.walk(folder):
        # Not the files that this program keeps for itself, among them the list of the patients
        inside[:] = [name for name in inside if not name.startswith(PRIVATE_FOLDER)]
        for path in (Path(place, name) for name in names):
            if is_hidden(path.relative_to(folder)):
                continue
            try:
                if content_type(path) in (*IMAGE_TYPES, *VIDEO_TYPES):
                    found.append(path)
            except OSError:  # not allowed to read it
                continue
    return found


def _fitted(picture: np.ndarray, longest: int) -> np.ndarray:
    scale = longest / max(picture.shape[:2])
    return picture if scale >= 1 else cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _jpeg(picture: np.ndarray, longest: int, quality: int) -> File:
    picture = _fitted(picture, longest)
    picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB) if picture.ndim == 2 else picture
    content = cv2.imencode(".jpg", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return File(content.tobytes(), "image/jpeg")
