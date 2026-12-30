"""Opens the original files of a folder, and reports what cannot be opened without revealing a name."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import threading
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from ultrasound_deidentification.config import CORES, MEMORY
from ultrasound_deidentification.files import (
    DEFAULT_FPS,
    DICOM_TYPES,
    IMAGE_TYPES,
    VIDEO_TYPES,
    Came,
    DataError,
    UnreadableDicom,
    as_shown,
    compression_problem,
    file_type,
    open_video,
    read_dicom,
    read_header,
    read_pixels,
)
from ultrasound_deidentification.who_is_who import digest_of

if TYPE_CHECKING:
    from pydicom.dataset import Dataset

# Files that are opened at once. A computer with few cores has little memory, too
WORKERS = min(4, max(2, int(CORES) // 2))
BIG_PICTURE = 100_000_000  # bytes when it is open. Those with more share BIG_ONES, and one of them always has room
BIG_ONES = MEMORY // 8
# Bytes of the longest recording that is opened at all. While it is read, searched and written, it takes twice as much.
# Without this limit, the system would end the program in the middle of the work
LONGEST = MEMORY / 3
LONGEST_ON_WINDOWS = 260  # letters of a path. It opens no longer one as a rule, and says that there is no such file
CHANGED = "it was changed after loading. Load the folder again and review the file"
CHANGING = "it changed while being read. If it is still being copied, wait, and then load the folder again"


class FileProblem(DataError):
    """One file cannot be used. Its message is safe to show, unlike those of other libraries, which quote the file."""


@dataclass(frozen=True)
class Finding:
    """Something about one file. `path` is the real file; it is left out of every printed form."""

    file: str
    what: str
    where: str = ""
    path: Path = field(default=Path(), repr=False)

    def __str__(self) -> str:
        return f"{self.file}: {self.what}" + (f" ({self.where})" if self.where else "")


@dataclass
class Picture:
    """An opened file."""

    frames: np.ndarray  # uint8, (T, H, W) gray or (T, H, W, 3) RGB
    fps: float = DEFAULT_FPS
    fps_known: bool = True
    header: Dataset | None = None  # of a DICOM file, without the pixels
    warning: str = ""  # that these are not all frames


class _Quiet:
    """For `with quiet`: pydicom quotes odd header values in its warnings, and a notebook or a terminal would keep them.

    Python has one setting for all threads. So the first one that needs silence begins it, and the last one ends it.
    """

    def __init__(self):
        self._users, self._lock, self._log = 0, threading.Lock(), logging.getLogger("pydicom")

    def __enter__(self) -> None:
        with self._lock:
            if not self._users:
                self._level, self._warnings = self._log.level, warnings.catch_warnings()
                self._warnings.__enter__()
                warnings.simplefilter("ignore")
                self._log.setLevel(logging.CRITICAL + 1)
            self._users += 1

    def __exit__(self, *_: object) -> None:
        with self._lock:
            self._users -= 1
            if not self._users:
                self._log.setLevel(self._level)
                self._warnings.__exit__(None, None, None)


quiet = _Quiet()


@dataclass(frozen=True)
class Listing:
    """All there is in a folder and in the folders inside it, in a fixed order, hidden ones included."""

    files: list[Path]
    folders: list[Path]
    closed: list[Path]  # folders that this user may not open
    others: list[Path]  # links to a file that is not there, and what is no ordinary file


def no_folder(path: Path) -> DataError:
    """What to say about a typed path that is no folder."""
    try:
        path.stat()
    except PermissionError:  # it is inside a folder that this user may not open
        return DataError("Access to this folder is denied.")
    except (OSError, ValueError):  # ValueError: a character that no path can have
        pass
    return DataError(
        "This is a file. Choose the folder that contains it."
        if os.path.isfile(path)
        else "The folder does not exist. Check the path, and that the drive is connected."
    )


def look_into(folder: Path) -> Listing:
    """List a folder. Linked folders are named, but not opened."""
    if not os.path.isdir(folder):  # `Path.is_dir` raises an error inside a closed folder, before Python 3.14
        raise no_folder(folder)
    files, folders, closed, others = [], [], [], []
    for place, inside, names in os.walk(folder, onerror=lambda error: closed.append(Path(error.filename))):
        if not os.access(place, os.X_OK):  # its list can be read, but nothing that is in it
            closed.append(Path(place))
            inside.clear()
            continue
        folders += [Path(place, name) for name in inside]
        ordinary = ordinary_files(place)
        for name in names:
            (files if name in ordinary else others).append(Path(place, name))
    if folder in closed:
        raise DataError("Access to this folder is denied.")
    return Listing(sorted(files), sorted(folders), sorted(closed), sorted(others))


def ordinary_files(place: str | Path) -> set[str]:
    """The names of the files in one folder, also of links that lead to a file. The list of a folder says what each
    entry is. To ask for every file anew takes long on a network drive, and on Windows."""

    def is_file(entry: os.DirEntry) -> bool:
        try:
            return entry.is_file()
        except OSError:  # a link that leads in a circle, or to a place that this user may not enter
            return False

    try:
        with os.scandir(place) as entries:
            return {entry.name for entry in entries if is_file(entry)}
    except OSError:  # it was taken away meanwhile
        return set()


def list_files(folder: Path) -> list[Path]:
    """All files of a folder in a fixed order, hidden ones included."""
    return look_into(folder).files


def is_hidden(path: Path) -> bool:
    """For a path inside the folder: hidden, or written by macOS into a zip file."""
    return any(part.startswith(".") or part == "__MACOSX" for part in path.parts)


def kind_of(path: Path) -> str:
    """DICOM, photo, video, or "" for anything else."""
    kind = file_type(path)
    if kind in DICOM_TYPES:
        return "DICOM"
    if kind in VIDEO_TYPES:
        return "video"
    if kind in IMAGE_TYPES and not kind.startswith(".nii"):
        return "photo"
    with path.open("rb") as file:  # scanners often write DICOM files without an extension
        return "DICOM" if file.read(132)[128:] == b"DICM" else ""


_open_ones: list[float] = []  # the sizes of the big pictures that are open
_closed_one = threading.Condition()


@contextlib.contextmanager
def room_if_big(size: float) -> Iterator[None]:
    """Of the pictures with more than BIG_PICTURE bytes, only as many are open at a time as fit into BIG_ONES, or a few
    would fill the memory. On a small computer, that is one."""
    if size <= BIG_PICTURE:
        yield
        return
    with _closed_one:
        _closed_one.wait_for(lambda: not _open_ones or sum(_open_ones) + size <= BIG_ONES)
        _open_ones.append(size)
    try:
        yield
    finally:
        with _closed_one:
            _open_ones.remove(size)
            _closed_one.notify_all()


@contextlib.contextmanager
def opened(
    path: Path, kind: str, waits: bool = True, came: Came | None = None, header: Dataset | None = None
) -> Iterator[Picture]:
    """The frames of a file. Only a few of the big ones are open at a time, see `room_if_big`.

    `waits`: False for a file that a person wants to see now. It is opened next to the one that is searched. `came`:
    see `files.read_dicom`. `header`: of a DICOM file, if it was read already.
    """
    if kind == "DICOM" and header is None:
        header = header_of(path)
    if (size := size_when_open(path, kind, header)) > LONGEST:
        raise _too_long(f"{size / 1e9:.1f} GB when open, and the limit here is {LONGEST / 1e9:.1f} GB")

    def still_fits(frames: np.ndarray) -> None:  # not every video says how long it is, and some are longer
        if frames.nbytes > LONGEST:
            raise _too_long(f"more than {LONGEST / 1e9:.1f} GB when open, which is the limit here")
        if came:
            came(frames)

    with room_if_big(size if waits else 0):
        if kind == "DICOM":
            pixels = read_dicom(path, colour=True, came=still_fits, header=header)
        else:
            if kind == "photo" and file_type(path) in (".tif", ".tiff", ".png"):
                with Image.open(path) as file:
                    if getattr(file, "n_frames", 1) > 1:
                        raise FileProblem("it contains several images. Save each image as a separate file")
            pixels = read_pixels(path, colour=True, came=still_fits)
        known = pixels.fps_known or len(pixels.frames) == 1
        picture = Picture(as_shown(pixels), pixels.fps, known, header, pixels.warning)
        del pixels
        try:
            yield picture
        finally:
            picture.frames = None  # frees the memory before the next big one is opened, if the caller keeps no frames


def _too_long(size: str) -> FileProblem:
    return FileProblem(
        f"it is too long for the memory of this computer: its images take {size}. Export it as several shorter "
        "recordings"
    )


@contextlib.contextmanager
def unchanged(path: Path, kind: str, digest: str, waits: bool = True) -> Iterator[Picture]:
    """The same for a file that has to be as it was at the review: `digest` is its SHA-256."""
    before = stamp(path)
    if digest_of(path) != digest:
        raise FileProblem(CHANGED)
    with opened(path, kind, waits) as picture:
        if stamp(path) != before:
            raise FileProblem(CHANGING)
        yield picture


def header_of(path: Path) -> Dataset:
    import pydicom

    try:
        header = read_header(path)
    except pydicom.errors.InvalidDicomError:
        with path.open("rb") as file:
            starts_with_a_field = file.read(4)[:2] in (b"\x02\x00", b"\x08\x00")  # group 0002 or 0008
        raise FileProblem(
            "it is DICOM data without the file header that the standard requires (PS3.10). Export it again as a "
            "DICOM file, or convert it, for example with dcmconv of DCMTK"
            if starts_with_a_field
            else "it has the name of a DICOM file but no DICOM header"
        ) from None
    if "Rows" not in header:
        raise FileProblem("it contains no image (possibly a report or a measurement file)")
    if problem := compression_problem(header.file_meta.TransferSyntaxUID):
        raise FileProblem(problem)
    return header


def size_when_open(path: Path, kind: str, header: Dataset | None = None) -> float:
    """How many bytes the pictures of a DICOM file or a video take, roughly. 0 for anything else, and for a file that
    does not say it. `header`: see `opened`."""
    if kind == "DICOM":
        header = header_of(path) if header is None else header
        depth = 1 if header.BitsAllocated <= 8 else 4
        # Each pixel of a picture with a palette is one number in the file, and gets three when it is opened
        samples = 3 if header.get("PhotometricInterpretation") == "PALETTE COLOR" else header.SamplesPerPixel
        # int: of a damaged file, a field can hold a list, and that times the other numbers would fill the memory
        sizes = (header.Rows, header.Columns, samples, header.get("NumberOfFrames") or 1)
        return math.prod(max(0, int(size)) for size in sizes) * depth
    if kind != "video":
        return 0
    with open_video(path) as video:
        sizes = [
            video.get(prop) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)
        ]
    # OpenCV gives a negative number of frames, or none, for a video that does not say how long it is
    return 3 * math.prod(sizes) if all(math.isfinite(size) and size > 0 for size in sizes) else 0


def reason(error: Exception) -> str:
    """Why a file cannot be used, without anything that could name a patient."""
    if isinstance(error, UnreadableDicom):
        return error.reason
    if isinstance(error, FileProblem):
        return str(error)
    if isinstance(error, PermissionError):
        return "access denied"
    if isinstance(error, FileNotFoundError):
        if sys.platform == "win32" and len(str(error.filename)) >= LONGEST_ON_WINDOWS:
            return "its path is too long for Windows. Move the scans to a folder with a short path, such as C:\\scans"
        return "it no longer exists"
    if isinstance(error, MemoryError):
        return "this computer has too little free memory for it. Close other programs, and load the folder again"
    return "it could not be opened. The file may be damaged"


def stamp(path: Path) -> tuple[int, ...]:
    """Another one if anything was written to the file, or if another file took its place."""
    facts = path.stat()
    return facts.st_ino, facts.st_size, facts.st_mtime_ns, facts.st_ctime_ns
