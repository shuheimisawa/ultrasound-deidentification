"""The front page: the folder with the original scans, and the folder for the de-identified copies."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path

from ultrasound_deidentification import label_reader
from ultrasound_deidentification._slicer.dicom_header import LOSSLESS, OPTIONS, PRESETS, STANDARD
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.folders import (
    FolderPage,
    Look,
    existing_folder,
    look_at,
    scans_in,
    takes_results,
    typed,
)
from ultrasound_deidentification.app.header_fields import HeaderFields
from ultrasound_deidentification.app.label_lists import LabelLists
from ultrasound_deidentification.app.server import ELSEWHERE, OldPage, Page, changes, reads
from ultrasound_deidentification.clean_copies import check_new_folder, study_in, usual_folder
from ultrasound_deidentification.deidentify import Session, check_folder, load_in_background
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.known_patients import Study
from ultrasound_deidentification.labels import Groups, read_list
from ultrasound_deidentification.names import folded, is_harmless
from ultrasound_deidentification.output_folders import (
    LAYOUTS,
    MARK,
    ORIGINAL,
    RENAMED,
    folders_of,
    number_folders,
    read_numbers,
    rows_to_show,
    with_earlier,
    without_taken,
)
from ultrasound_deidentification.session import reviewed_before
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, PRIVATE_FOLDER, counted

LONGEST_LIST = 100_000  # characters


class StartPage(FolderPage):
    """Choose the folders for the de-identification. The page that follows leads back here, and stays open meanwhile.

    `begin`: True to start at once with `folder`. `classes`: names of class folders to keep, as in `load_files`.
    """

    html = "start.html"

    def __init__(self, folder: str | Path | None = None, begin: bool = False, classes: Iterable[str] = ()):
        super().__init__()
        self.begin, self.front = bool(begin), self
        self.classes = tuple(classes)
        self.kept_folders = self.classes  # names of folders that stay
        self.outside, self.text, self.layout = True, True, RENAMED  # what is removed from the image, and the folders
        self._numbers: tuple[Path | None, dict[str, int]] = None, {}  # of the folders in the input folder
        # The same in an output folder that has some from other input folders, as the page shows them
        self._numbers_there: dict[Path, dict[str, int]] = {}
        self.folders: tuple[Path, Path] | None = None  # the originals and the copies of the last time
        self.folder = Path(folder or Path.home())  # where choosing begins
        self.keep = STANDARD  # the DICOM fields that stay
        self.lossless = False  # whether DICOM files keep their pixels exactly
        self.lists = LabelLists()
        self.labelling, self.suggest = False, False  # whether files get labels, and whether some are suggested
        self._fields: HeaderFields | None = None
        self._looked: tuple[Path, Look] | None = None  # the folder that was chosen last, until `read_fields` uses it
        if folder and begin:
            self._goes_on(existing_folder(str(folder)), None)
        self._opening: set[Session] = set()  # folders of which no file is there yet
        # The last one, while it is open, and what its pictures depend on
        self._review: tuple[CleanPage, tuple] | None = None

    def close(self) -> None:
        """These folders are no longer needed."""
        super().close()
        if self._fields:
            self._fields.stop()
        for session in tuple(self._opening):  # a copy, because another thread may take one out
            session.stop()
        if self._review and self._review[0] is not self.server.page:
            self._close_review()

    def keeps_open(self, page: Page) -> bool:
        """The review stays open, so that the way back to it is short. Its search for text goes on."""
        return self._review is not None and self._review[0] is page

    def _close_review(self) -> None:
        if self._review:
            self._review[0].close()
        self._review = None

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
            "lossless": self.lossless,
            "outside": self.outside,
            "text": self.text,
            "layout": self.layout,
            "mark": MARK,
            "classes": self.classes,
            "kept_folders": self.kept_folders,
            "review": self._review is not None,
            "lists": self.lists.as_shown(),
            "list": self.lists.last,
            "labelling": self.labelling,
            "suggest": self.suggest,
            "can_suggest": label_reader.is_usable(),
        }

    @changes
    def change_list(self, name: str, groups: list | None) -> dict:
        """Save a list of labels that a person has changed. None: as it came with the program."""
        self.lists.change(str(name), _groups(groups))
        return self._lists()

    @changes
    def import_list(self, name: str, text: str) -> dict:
        """A list of labels from a file that the browser has opened."""
        if not isinstance(text, str) or len(text) > LONGEST_LIST:
            raise DataError("This file is too large for a list of labels.")
        self.lists.change(str(name), read_list(text))
        return self._lists()

    def _lists(self) -> dict:
        return {"lists": self.lists.as_shown(), "list": self.lists.last}

    def learned(self, group: str, label: str) -> None:
        """A label was added during the review."""
        self.lists.learn(self.lists.last, group, label)

    def begins_in(self) -> Path:
        """Beside the folder that was open last."""
        return self.folder

    @changes
    def usual(self, folder: str) -> dict:
        """A folder that was chosen: what is in it, and where the copies would go. `marked`: the same for copies with
        original names. `tree`: the folders inside it, see `output_folders.rows_to_show`. `before`: see
        `session.reviewed_before`, by the names of what is removed."""
        path = existing_folder(folder)
        look = look_at(path)
        self._looked = path, look
        shown = self._numbers[1] if self._numbers[0] == path else {}
        self._numbers_there = self._numbers_there if shown else {}
        numbers = number_folders(look.folders, with_earlier(shown, read_numbers(path / PRIVATE_FOLDER)))
        self._numbers = path, numbers
        return {
            "from": str(path),
            "to": str(usual_folder(path)),
            "marked": str(usual_folder(path, folders=ORIGINAL)),
            "scans": look.in_words,
            "tree": rows_to_show(numbers, {*map(folded, self.classes)}),
            "before": {
                " ".join(["outside"] * (not around) + ["text"] * (not text)): counts
                for (around, text), counts in reviewed_before(path, look.names).items()
            },
        }

    @changes
    def study(self, folder: str, to: str) -> dict:
        """The output folder was chosen. `says`: what follows from the patients that it has from other input folders, or
        "". `tree`: as in `usual`, with the numbers that the folders get there."""
        path, out = existing_folder(folder), typed(to)
        study, numbers = self._numbers_in(path, out.resolve()) if out.is_absolute() else (Study({}), self._numbers[1])
        has_table = any(each.name.lower() == PATIENTS_FILE for each in path.iterdir())
        return {"says": _about(study, has_table), "tree": rows_to_show(numbers, {*map(folded, self.classes)})}

    def _numbers_in(self, folder: Path, out: Path) -> tuple[Study, dict[str, int]]:
        study, mine = study_in(folder, out)
        if self._numbers[0] != folder or not study.others:
            return study, self._numbers[1]
        there, drawn = folders_of(study.others), self._numbers_there.get(out, self._numbers[1])
        before = without_taken(with_earlier(drawn, read_numbers(folder / PRIVATE_FOLDER)), there, mine)
        self._numbers_there[out] = before | number_folders(drawn, before, there)
        return study, self._numbers_there[out]

    @changes
    def read_fields(self, folder: str) -> None:
        """Look in the background for the DICOM fields of all files in a folder, see `fields`."""
        path = existing_folder(folder)
        if self._fields:
            self._fields.stop()
        looked, self._looked = self._looked, None
        if looked and looked[0] == path and looked[1].files is not None:  # the page asks right after `usual`
            self._fields = HeaderFields(looked[1].files, looked[1].kinds)
        else:
            self._fields = HeaderFields(scans_in(path))

    @reads
    def fields(self) -> dict:
        """How far that is, and at the end the names of the fields. Never what is in them."""
        if self._fields is None:
            raise LookupError
        return self._fields.state()

    @changes
    def resume(self) -> None:
        """Back to the review that is still open."""
        if self._review is None:
            raise LookupError
        self.hand_over(self._review[0])

    @changes
    def clean(
        self,
        folder: str,
        to: str = "",
        keep: Iterable[str] = STANDARD,
        outside: bool = True,
        text: bool = True,
        layout: str = RENAMED,
        kept_folders: Iterable[str] | None = None,
        anew: bool = False,
        may_resume: bool = False,
        labels: str | None = None,
        suggest: bool = False,
        lossless: bool = False,
    ) -> None:
        """Open the first file, and go on with the others during its review. `keep`: the DICOM fields that stay.
        `lossless`: whether those files keep their pixels exactly.
        `outside`, `text`: what is removed from the image. `layout`, `kept_folders`: see `Session.export`.
        `labels`: the name of the list to choose from, or None. `suggest`: see `load_files`. `anew`: see
        `Session.remember_decisions`. `may_resume`: go on with the review that is still open if its
        pictures would be the same."""
        names, classes = self.kept_folders if kept_folders is None else kept_folders, {*map(folded, self.classes)}
        if (
            not isinstance(keep, list | tuple)
            or not {*map(str, keep)} <= OPTIONS.keys()
            or layout not in LAYOUTS
            or not isinstance(names, list | tuple)
            or not all(isinstance(name, str) and (folded(name) in classes or is_harmless(name)) for name in names)
        ):
            raise LookupError
        self.keep, self.layout, self.kept_folders = tuple(map(str, keep)), layout, tuple(names)
        self.outside, self.text, self.lossless = outside is True, text is True, lossless is True
        options = self.keep + (LOSSLESS,) * self.lossless
        self.labelling, self.suggest = labels is not None, suggest is True
        if self.labelling:
            self.lists.choose(str(labels))
        groups, suggest = self.lists.get(self.lists.last) if self.labelling else None, self.labelling and self.suggest
        path = existing_folder(folder)
        out = _output(path, to, layout)
        warning = check_folder(path, out)
        check_new_folder(path, out, layout)
        # Before the files are opened: beside them, it takes three times as long
        shown = self._numbers_there.get(out) or self._numbers_in(path, out)[1] if self._numbers[0] == path else {}
        asked = path, self.outside, self.text, suggest
        is_open = may_resume is True and anew is not True and self._review is not None and self._review[1] == asked
        if is_open and self.server.page is not self:  # a second tab went back to it meanwhile, and goes on there
            raise OldPage(ELSEWHERE)
        if is_open:  # with 20,000 files, opening all of them again takes most of a minute
            self._review[0].save_in(out, options, layout, self.kept_folders)
            session = self._review[0].session
        else:
            self._close_review()
            session = load_in_background(path, self.kept_folders, self.outside, self.text, suggest)
        session.use_labels(groups)
        with session.lock:  # it may be complete already, with notes of its own
            session.folder_numbers = shown or session.folder_numbers
            session.notes += [warning] if warning and warning not in session.notes else []
        if is_open:
            self._goes_on(path, out)
            return self.resume()
        self._opening.add(session)
        try:
            is_there = session.wait_for_a_file()
            if is_there:  # only then: a folder without scans is the wrong one, and gets no private folder
                session.remember_decisions(anew is True)
        except DataError:
            session.stop()
            raise
        finally:
            self._opening.remove(session)
        if not is_there:
            problems = "\n".join(map(str, session.problems[:5]))
            raise DataError(
                "This folder contains no image or video file that can be processed." + f"\n{problems}" * bool(problems)
            )
        self._goes_on(path, out)
        page = CleanPage(session, out, options, layout)
        before, self._review = self._review, (page, asked)
        try:
            self._leave_for(page)
        except OldPage:  # a second tab has opened a review in the meantime, and that one stays
            self._review = before
            raise

    def _leave_for(self, page: Page) -> None:
        self.begin = False  # on return, the same folder is not opened again
        self.hand_over(page)

    def _goes_on(self, folder: Path, out: Path | None) -> None:
        self.folder = folder.parent
        self.folders = folder, out or usual_folder(folder)


def _about(study: Study, has_table: bool) -> str:
    if not study.others:
        return ""
    says = f"Holds {counted(len(study.names), 'patient')} from other input folders."
    if study.recorded:
        says += f" The same patient ID{' or name in patients.csv' * has_table} keeps the same new name."
    if n := len(study.unrecorded):
        says += (
            f" This computer does not know {n} of them: whoever comes again gets a second new name. To avoid that, "
            "first open the earlier input folder here, until all its files are loaded."
        )
    return says


def _groups(sent: object) -> Groups | None:
    if sent is None:
        return None
    try:
        return {str(each["name"]): [str(label) for label in each["labels"]] for each in sent}
    except (TypeError, KeyError):
        raise LookupError from None


def _output(folder: Path, name: str, layout: str) -> Path:
    """The folder for the copies. It need not exist, but the one around it must: otherwise the path is mistyped."""
    if not str(name).strip():
        return usual_folder(folder, folders=layout)
    path = typed(name)
    try:
        fits = path.is_absolute() and os.path.isdir(path.parent) and stat.S_ISDIR(path.stat().st_mode)
    except FileNotFoundError:
        fits = True  # a new folder
    except OSError:  # inside a folder that this user may not open, or longer than the system allows
        fits = False
    if not fits:
        raise DataError("The results cannot be saved there. Choose an existing folder, or a new one inside it.")
    if path.is_dir() and not takes_results(path):
        raise DataError("The output folder contains unrelated files. Choose an empty or a new folder.")
    return path.resolve()
