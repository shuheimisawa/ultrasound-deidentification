"""Selection of a folder with the dialog of the system, and a summary of its content."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from ultrasound_deidentification.app import folder_window
from ultrasound_deidentification.app.gallery import Gallery
from ultrasound_deidentification.app.server import File, Page, changes, reads
from ultrasound_deidentification.names import is_outline
from ultrasound_deidentification.originals import is_hidden, kind_of, no_folder
from ultrasound_deidentification.output_folders import folder_of
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, PRIVATE_FOLDER, REPORT_FILE

ENOUGH = 10_000  # files that are counted before the page says "more than"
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
    path = Path(str(name).strip().strip('"')).expanduser()
    if not str(name).strip() or not path.is_absolute():
        path = otherwise
    return next((each for each in (path, *path.parents) if each.is_dir()), Path.home())


def existing_folder(name: str | Path) -> Path:
    """The folder that was chosen or typed."""
    path = Path(str(name).strip().strip('"')).expanduser()
    if not str(name).strip() or not path.is_dir():
        raise no_folder(path)
    return path.resolve()


def scans_in(folder: Path) -> Iterator[Path]:
    """The files that the de-identification would open, one by one, because a folder can hold very many."""
    for place, inside, names in os.walk(folder):
        inside[:] = [name for name in inside if name != PRIVATE_FOLDER and not is_hidden(Path(name))]
        yield from (path for name in names if not is_hidden(Path(name)) and (path := Path(place, name)).is_file())


def scans_in_words(folder: Path) -> str:
    """12 DICOM files and 3 videos: enough to see that it is the right folder."""
    return look_at(folder)[0]


def look_at(folder: Path) -> tuple[str, set[str], list[str]]:
    """The same, the folders inside it that hold scans, see `output_folders.folder_of`, and the names of the scans."""
    kinds, seen, folders, names_of_scans = Counter(), 0, set(), []
    for path in scans_in(folder):
        if seen >= ENOUGH:
            break
        seen += 1
        try:
            inside = path.relative_to(folder)
            kinds[kind := "mask" if is_outline(inside) else kind_of(path)] += 1
        except OSError:
            continue
        if kind not in ("mask", ""):
            folders.add(folder_of(inside))
            names_of_scans.append(inside.as_posix())
    names = {"DICOM": "DICOM file", "photo": "image", "video": "video", "mask": "mask file"}
    words = [f"{kinds[kind]:,} {name}{'s' * (kinds[kind] != 1)}" for kind, name in names.items() if kinds[kind]]
    if not words:
        return "No scans found", folders, names_of_scans
    listed = f"{', '.join(words[:-1])} and {words[-1]}" if words[1:] else words[0]
    return "More than " * (seen >= ENOUGH) + listed, folders, names_of_scans
