"""Selection of a folder with the dialog of the system, and a summary of its content."""

from __future__ import annotations

import contextlib
import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path

from ultrasound_deidentification.app import folder_window
from ultrasound_deidentification.app.gallery import Gallery
from ultrasound_deidentification.app.server import File, Page, changes, reads
from ultrasound_deidentification.files import AT_ONCE, DataError
from ultrasound_deidentification.names import is_outline
from ultrasound_deidentification.originals import is_hidden, kind_of, no_folder, ordinary_files
from ultrasound_deidentification.output_folders import folder_of
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, PRIVATE_FOLDER, REPORT_FILE

ENOUGH = 10_000  # files that are counted before the page says "more than"
PART = 20  # files that one thread looks at before it takes the next ones
PATIENCE = 20  # seconds until the page asks again for the answer of a window: browsers give up after some minutes


class FolderPage(Page):
    """A page to choose folders and to see all images in them."""

    _window: folder_window.FolderWindow | None = None
    _gallery: Gallery | None = None

    def begins_in(self) -> Path:
        """The folder in which choosing begins."""
        raise NotImplementedError

    def close(self) -> None:
        """Another page takes over, or the app ends."""
        super().close()
        self.close_window()
        self._gallery = None  # it holds the frames of the last video, and the front page stays while files are reviewed

    @changes
    def open_window(self, title: str, folder: str = "") -> dict:
        """Open the folder window of the system. `opens`: False if it has none, and the path is entered."""
        self.close_window()
        self._window = folder_window.ask(title, _nearest(folder, self.begins_in()))
        return {"opens": self._window is not None}

    @reads
    def window(self) -> dict:
        """What came out of the window. `waits`: it is still open. `opens`: False if it did not open after all.
        `folder`: "" if it was closed. `takes`: whether results can go right into the chosen folder."""
        window = self._window
        if window is None:
            raise LookupError
        try:
            chosen = window.answer(PATIENCE)
        except OSError:
            return {"opens": False}
        if chosen is None:
            return {"waits": True}
        folder = existing_folder(chosen) if chosen else None
        return {"folder": str(folder or ""), "takes": folder is not None and takes_results(folder)}

    @changes
    def close_window(self) -> None:
        """The choice was cancelled, or goes on in another window."""
        window, self._window = self._window, None
        if window:
            window.close()

    @changes
    def gallery(self, folder: str) -> dict:
        """Every image in a folder of original scans, whose names may name patients."""
        self._gallery = Gallery(existing_folder(folder), hides_names=True)
        return self._gallery.in_words()

    @reads
    def small(self, gallery: int, i: int) -> File:
        """One of the images, among the others."""
        return self._images(gallery).small(i)

    @reads
    def about(self, gallery: int, i: int) -> dict:
        """One of the images, before it is shown alone."""
        return self._images(gallery).about(i)

    @reads
    def large(self, gallery: int, i: int, k: int) -> File:
        """One of the images alone, or a frame of a video."""
        return self._images(gallery).large(i, k)

    def _images(self, number: int) -> Gallery:
        """The images on the screen, unless another folder was opened in the meantime."""
        if self._gallery is None or self._gallery.number != number:
            raise LookupError
        return self._gallery


def takes_results(folder: Path) -> bool:
    """Whether a folder is empty, or was made by this program: a folder with any other content was not."""
    try:
        return not any(folder.iterdir()) or any((folder / name).exists() for name in (PATIENTS_FILE, REPORT_FILE))
    except OSError:
        return False


def _nearest(name: str, otherwise: Path) -> Path:
    """The folder that was typed or chosen before, or the first one above it that exists."""
    path = typed(name)
    if not str(name).strip() or not path.is_absolute():
        path = otherwise
    return next((each for each in (path, *path.parents) if os.path.isdir(each)), Path.home())


def typed(name: str | Path) -> Path:
    """The path that was chosen or typed. A copied one can have spaces and quotes around it, but the name of a folder
    can also end with a space: if there is one of exactly this name, it is meant."""
    if os.path.isabs(str(name)) and os.path.isdir(str(name)):
        return Path(str(name))
    path = Path(str(name).strip().strip('"'))
    with contextlib.suppress(RuntimeError):  # ~somebody, who has no home folder here
        path = path.expanduser()
    return path


def existing_folder(name: str | Path) -> Path:
    """The folder that was chosen or typed."""
    path = typed(name)
    try:
        if not str(name).strip() or not path.is_dir():
            raise no_folder(path)
    except OSError:  # inside a folder that this user may not open, or longer than the system allows
        raise DataError("The folder cannot be opened. Check the path and the access permissions.") from None
    return path.resolve()


def scans_in(folder: Path) -> Iterator[Path]:
    """The files that the de-identification would open, one by one, because a folder can hold very many."""
    for place, inside, names in os.walk(folder):
        inside[:] = [name for name in inside if name != PRIVATE_FOLDER and not is_hidden(Path(name))]
        ordinary = ordinary_files(place)
        yield from (Path(place, name) for name in names if name in ordinary and not is_hidden(Path(name)))


def scans_in_words(folder: Path) -> str:
    """12 DICOM files and 3 videos: enough to see that it is the right folder."""
    return look_at(folder).in_words


@dataclass(frozen=True)
class Look:
    """What a folder holds, after one look at it."""

    in_words: str
    folders: set[str]  # those inside it that hold scans, see `output_folders.folder_of`
    names: list[str]  # of the scans, relative to the folder, with /
    files: list[Path] | None  # all that `scans_in` gives. None if there are more than were counted
    kinds: dict[Path, str]  # what `kind_of` says about them, except for masks and what could not be opened


def look_at(folder: Path) -> Look:
    """Look once at every file. One without an ending has to be opened for that, so several are opened at a time: each
    can take some milliseconds on a network drive, or with a virus scanner."""
    files = [*islice(scans_in(folder), ENOUGH)]
    insides = [path.relative_to(folder) for path in files]
    parts = [slice(start, start + PART) for start in range(0, len(files), PART)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = [*chain.from_iterable(pool.map(lambda part: [*map(_kind_inside, files[part], insides[part])], parts))]
    kinds, folders, names_of_scans = Counter(found), set(), []
    for inside, kind in zip(insides, found):
        if kind not in ("mask", "", None):
            folders.add(folder_of(inside))
            names_of_scans.append(inside.as_posix())
    names = {"DICOM": "DICOM file", "photo": "image", "video": "video", "mask": "mask file"}
    words = [f"{kinds[kind]:,} {name}{'s' * (kinds[kind] != 1)}" for kind, name in names.items() if kinds[kind]]
    if not words:
        listed = "No scans found"
    else:
        listed = f"{', '.join(words[:-1])} and {words[-1]}" if words[1:] else words[0]
        listed = "More than " * (len(files) >= ENOUGH) + listed
    known = {path: kind for path, kind in zip(files, found) if kind not in ("mask", None)}
    return Look(listed, folders, names_of_scans, files if len(files) < ENOUGH else None, known)


def _kind_inside(path: Path, inside: Path) -> str | None:
    """The same as `kind_of`, or "mask". None if the file cannot be opened."""
    try:
        return "mask" if is_outline(inside) else kind_of(path)
    except OSError:
        return None
