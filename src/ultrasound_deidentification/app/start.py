"""The front page: the folder with the original scans, and the folder for the de-identified copies."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ultrasound_deidentification._slicer.dicom_header import OPTIONS, PRESETS, STANDARD
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.folders import FolderPage, existing_folder, scans_in, scans_in_words
from ultrasound_deidentification.app.header_fields import HeaderFields
from ultrasound_deidentification.app.server import Page, changes, reads
from ultrasound_deidentification.clean_copies import check_new_folder, usual_folder
from ultrasound_deidentification.deidentify import Session, check_folder, load_in_background
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, REPORT_FILE

# What an output folder holds: a folder with any other content was not made by this program
OURS = (PATIENTS_FILE, REPORT_FILE)


class StartPage(FolderPage):
    """Choose the folders for the de-identification. The page that follows leads back here.

    `begin`: True to start at once with `folder`. `classes`: names of class folders to keep, as in `load_files`.
    """

    html = "start.html"

    def __init__(self, folder: str | Path | None = None, begin: bool = False, classes: Iterable[str] = ()):
        super().__init__()
        self.begin, self.front = bool(begin), self
        self.classes = tuple(classes)
        self.folders: tuple[Path, Path] | None = None  # the originals and the copies of the last time
        self.folder = Path(folder or Path.home())  # where choosing begins
        self.keep = STANDARD  # the DICOM fields that stay
        self._fields: HeaderFields | None = None
        if folder and begin:
            self._goes_on(existing_folder(str(folder)), None)
        self._opening: set[Session] = set()  # folders of which no file is there yet

    def close(self) -> None:
        """These folders are no longer needed."""
        super().close()
        if self._fields:
            self._fields.stop()
        for session in tuple(self._opening):  # a copy, because another thread may take one out
            session.stop()

    @reads
    def state(self) -> dict:
        """Where to start."""
        known = self.folders is not None and self.folders[0].is_dir()
        return {
            "folder": str(self.folder),
            "begin": self.begin,
            "folders": [str(each) for each in self.folders] if known else [],
            "options": [{"name": name, "label": each.label, "group": each.group} for name, each in OPTIONS.items()],
            "presets": PRESETS,
            "keep": self.keep,
        }

    def begins_in(self) -> Path:
        """Beside the folder that was open last."""
        return self.folder

    @changes
    def usual(self, folder: str) -> dict:
        """A folder that was chosen: what is in it, and where the copies would go."""
        path = existing_folder(folder)
        return {"from": str(path), "to": str(usual_folder(path)), "scans": scans_in_words(path)}

    @changes
    def read_fields(self, folder: str) -> None:
        """Look in the background for the DICOM fields of all files in a folder, see `fields`."""
        path = existing_folder(folder)
        if self._fields:
            self._fields.stop()
        self._fields = HeaderFields(scans_in(path))

    @reads
    def fields(self) -> dict:
        """How far that is, and at the end the names of the fields. Never what is in them."""
        if self._fields is None:
            raise LookupError
        return self._fields.state()

    @changes
    def clean(self, folder: str, to: str = "", keep: Iterable[str] = STANDARD) -> None:
        """Open the first file, and go on with the others during its review. `keep`: the DICOM fields that stay."""
        if not isinstance(keep, list | tuple) or not {*map(str, keep)} <= OPTIONS.keys():
            raise LookupError
        self.keep = tuple(map(str, keep))
        path = existing_folder(folder)
        out = _output(path, to)
        warning = check_folder(path, out)
        check_new_folder(path, out)
        session = load_in_background(path, self.classes)
        with session.lock:  # it may be complete already, with notes of its own
            session.notes += [warning] if warning else []
        session.remember_decisions()
        self._opening.add(session)
        is_there = session.wait_for_a_file()
        self._opening.remove(session)
        if not is_there:
            problems = "\n".join(map(str, session.problems[:5]))
            raise DataError(
                "This folder contains no image or video file that can be processed." + f"\n{problems}" * bool(problems)
            )
        self._goes_on(path, out)
        self._leave_for(CleanPage(session, out, self.keep))

    def _leave_for(self, page: Page) -> None:
        self.begin = False  # on return, the same folder is not opened again
        self.hand_over(page)

    def _goes_on(self, folder: Path, out: Path | None) -> None:
        self.folder = folder.parent
        self.folders = folder, out or usual_folder(folder)


def _output(folder: Path, name: str) -> Path:
    """The folder for the copies. It need not exist, but the one around it must: otherwise the path is mistyped."""
    name = str(name).strip().strip('"')
    if not name:
        return usual_folder(folder)
    path = Path(name).expanduser()
    if not path.is_absolute() or not path.parent.is_dir() or path.exists() and not path.is_dir():
        raise DataError("The results cannot be saved there. Choose an existing folder, or a new one inside it.")
    if path.is_dir() and any(path.iterdir()) and not any(any(path.glob(name)) for name in OURS):
        raise DataError("The output folder contains unrelated files. Choose an empty or a new folder.")
    return path.resolve()
