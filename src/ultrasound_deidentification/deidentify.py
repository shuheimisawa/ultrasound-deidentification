"""De-identification of ultrasound files: proposes what to retain, a person approves it, and copies are written.

    session = load_files("my_scans")
    session.approve(0)               # after a person has seen file 0 with its retained region; `skip` leaves it out
    summary = session.export()       # the approved files are written to clean_files, next to my_scans
    print(summary, summary.fields)   # what was done, and what the new files contain

The app (`ultrasound-deidentification clean my_scans`) shows every file for this decision.

Automatic detection misses identifiers. The safety of the result depends on the person who reviews each file, and no
result of this module guarantees that a file cannot be traced to a patient.

Messages never contain identifiers. File names are masked, and folders are described instead of named, because
notebooks save their output.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ultrasound_deidentification import find_area, label_reader, search, text_search
from ultrasound_deidentification._slicer.annotation_file import read_area
from ultrasound_deidentification._slicer.dicom_header import is_rendered, people, place_of, scanner_names
from ultrasound_deidentification._slicer.image_area import CORNERS, Corners, area_pixels
from ultrasound_deidentification.clean_copies import NO_RATE, Summary
from ultrasound_deidentification.config import MEMORY
from ultrasound_deidentification.files import DataError, give_back_memory, header_words, runs_unevenly
from ultrasound_deidentification.item import (
    APPROVED,
    BRIGHTEST,
    FAN,
    FANS,
    OFF,
    POINTED,
    RECTANGLE,
    SEARCHING,
    SKIPPED,
    TO_REVIEW,
    WHOLE,
    Item,
    at_a_glance,
    overview,
)
from ultrasound_deidentification.names import (
    STRUCTURES_FILE,
    counts_patients,
    folded,
    is_outline,
    label,
    new_ending,
    shown_name,
)
from ultrasound_deidentification.originals import (
    BIG_PICTURE,
    CHANGING,
    WORKERS,
    FileProblem,
    Finding,
    Listing,
    Picture,
    header_of,
    is_hidden,
    kind_of,
    look_into,
    opened,
    quiet,
    reason,
    size_when_open,
    stamp,
)
from ultrasound_deidentification.search import Found, packed
from ultrasound_deidentification.session import Session
from ultrasound_deidentification.tables import listed_as
from ultrasound_deidentification.text_search import (
    DARK,
    TOGETHER,
    Box,
    Due,
    Stopped,
    is_dark,
    networks,
    places,
    text_in_frames,
)
from ultrasound_deidentification.who_is_who import (
    PATIENTS_FILE,
    PRIVATE_FOLDER,
    counted,
    digest_of,
    is_known,
    named_patient,
    new_patient,
    patient_notes,
    patient_table,
    table_notes,
)

# Scripts and notebooks find here all they need for the de-identification
__all__ = [
    "APPROVED",
    "FAN",
    "POINTED",
    "RECTANGLE",
    "SKIPPED",
    "TO_REVIEW",
    "WHOLE",
    "Session",
    "Summary",
    "check_folder",
    "load_files",
    "load_in_background",
]

AHEAD = 11  # files that are open before they are needed: with six on the screen, also the next six
# Files that are open at the same time, and the bytes for their pictures, not counting the largest file. Half of them
# can wait for the search for text with their pictures in memory. The others are opened for it once more, so that nobody
# waits for the search of one file to see the next: with videos of 500 MB, that took 15 s for the first six
FILES = 32
ROOM = min(3 * WORKERS * BIG_PICTURE, MEMORY // 4)
# The same for files that are opened to be looked at, beside those that are searched. A file that takes a larger part of
# the memory than TOO_BIG waits for its place among those
LOOKS, TOO_BIG = min(ROOM, MEMORY // 14), MEMORY // 12
SEARCHES = 3  # files that are opened once more at the same time
A_PHOTO = 30_000_000  # bytes: a picture of 10 million pixels in color, for files that do not say their size

# DICOM kinds of pictures that can be ultrasound: also from inside vessels or the eye, old names, and photos of a screen
ULTRASOUND = {"US", "IVUS", "BMUS", "BDUS", "EC", "CD", "DD", "OT", "SC", ""}

# Folders that a cloud copies
SYNCHRONISED = re.compile(
    r"onedrive|dropbox|google ?drive|my drive|icloud|mobile documents|nextcloud|owncloud", re.IGNORECASE
)

UNEVEN_RATE = (
    "The frame interval of this cine loop varies. The new file has a constant frame rate: do not measure times in it."
)
SCREENSHOT = (
    "The header describes a photograph or screenshot, not a scan. Such images often show names in unusual positions."
)
RENDERED = "The header describes a 3D rendering. Skip the file if a face is visible: a face can identify the patient."
ALMOST_BLACK = (
    "This image is almost black, so burned-in identifiers cannot be ruled out visually. Skip it, or export it from the "
    "scanner with higher brightness."
)
DARK_TEXT = "Text with almost no contrast to its background was detected. It is redacted in the new file."
NOTHING_REMOVED = "Select at least one thing to remove. Otherwise nothing is removed from the image."
CLOSED = "access denied, so its contents are missing here"
NO_TEXT_NETWORK = (
    "The network for text detection is missing or damaged, so no file can be approved. Install the program again."
)
NO_REGION_NETWORK = (
    "The network for region detection is missing or damaged. The regions were proposed by simpler rules, which are "
    "incorrect more often. Install the program again."
)


def load_files(
    folder: str | Path,
    keep_folders: Iterable[str] = (),
    progress: Callable[[int, int], None] | None = None,
    remove_outside: bool = True,
    remove_text: bool = True,
    suggest_labels: bool = False,
) -> Session:
    """Open every DICOM file, photo and video in a folder and propose what to keep of each.

    Files that cannot be used are in `session.problems`, and so are folders that cannot be opened. The private table
    is passed over, and so are hidden files: a note says how many of them are scans.
    `keep_folders`: names of class folders, such as healthy and disease, that stay in the export. Other folders get new
    names, because they are often called after patients, see `Session.export`. `remove_outside` and `remove_text`:
    whether the proposal removes everything around the scan, and text; one of them has to. Without `remove_text`, nobody
    searches for text, and all of it stays inside the region. A `patients.csv` (columns file and patient) in the folder
    says who is who where the files do not. `progress(done, total)` is called after each file. `suggest_labels`: look
    which of the labels in `Session.labels` are typed on the images, for `Session.suggested`; not without `remove_text`.
    """
    opening = _Opening(folder, keep_folders, remove_outside, remove_text, suggest_labels)
    opening.run(progress or (lambda done, total: None))
    return opening.session


def load_in_background(
    folder: str | Path,
    keep_folders: Iterable[str] = (),
    remove_outside: bool = True,
    remove_text: bool = True,
    suggest_labels: bool = False,
) -> Session:
    """The same, but the session is there at once, and its first files can be reviewed while the others arrive.

    A file arrives as soon as the area of its scan is known. The search for text takes much longer and goes on while the
    person looks at the files, and `Item.search` says whether it is over. Files can already be approved: what is found
    later becomes black. `Session.stop` ends it early.

    The next AHEAD files are opened first, so that the next pictures are there without a wait. Then the files on the
    screen are searched and those that follow, and at last those that were passed already.
    """
    opening = _Opening(folder, keep_folders, remove_outside, remove_text, suggest_labels)
    session = opening.session

    def run() -> None:
        try:
            opening.run(None)
        except Exception as error:  # otherwise it is not reported, and the app waits forever
            session.complete([Finding("the remaining files", reason(error), path=session.folder)], [])

    threading.Thread(target=run, name="ultrasound_deidentification opens files", daemon=True).start()
    return session


class _Room:
    """The memory for the files that are open at the same time. First come, first served."""

    def __init__(self, limit: float | None = None):
        self._limit = ROOM if limit is None else limit
        self._sizes, self._changed = [], threading.Condition()

    def _has_room(self, size: float) -> bool:
        # The largest one does not count, or it could never be opened
        return sum(both := [*self._sizes, size]) - max(both) <= self._limit

    def enter(self, size: float) -> None:
        """Wait until there is room for one more."""
        with self._changed:
            self._changed.wait_for(lambda: self._has_room(size))
            self._sizes.append(size)

    def takes(self, size: float) -> bool:
        """The same without waiting. False if there is no room now, or if half of all FILES are here already."""
        with self._changed:
            if len(self._sizes) >= FILES // 2 or not self._has_room(size):
                return False
            self._sizes.append(size)
            return True

    def leave(self, size: float) -> None:
        with self._changed:
            self._sizes.remove(size)
            self._changed.notify_all()


def _memory(path: Path) -> float:
    """How many bytes the pictures of a file take, roughly."""
    try:
        return size_when_open(path, kind_of(path)) or A_PHOTO
    except Exception:  # opening it reports what is wrong with it
        return A_PHOTO


class _Later(NamedTuple):
    """A file that has arrived, and is searched later."""

    number: int
    item: Item
    size: float  # bytes, when it is open
    is_over: threading.Event
    search: Callable[[np.ndarray], None]  # with its frames


def _turn(number: int, session: Session) -> tuple[bool, float]:
    """How soon the text of a file is needed: that of files which the person has passed already comes last."""
    return number < session.now, number


class _Opening:
    """Opens the files of one folder for a session: which files, in which order, and within which limits."""

    def __init__(
        self,
        folder: str | Path,
        keep_folders: Iterable[str],
        remove_outside: bool = True,
        remove_text: bool = True,
        suggest_labels: bool = False,
    ):
        if not remove_outside and not remove_text:
            raise DataError(NOTHING_REMOVED)
        give_back_memory()  # of the folder before
        self.root, self.insides = Path(folder).resolve(), {}
        self.classes = {folded(name): name for name in keep_folders}
        self.keeps = {"keeps_outside": not remove_outside, "keeps_text": not remove_text}
        # Where nobody searches for text, nobody reads any either
        self.suggests = suggest_labels and remove_text and label_reader.is_usable()
        self.listing = look_into(self.root)
        # Segmentation masks are no scans: they are counted for a note, and not opened
        self.outlines = {path for path in self.listing.files if self._belongs(path) and is_outline(self._inside(path))}
        known = {PATIENTS_FILE} | ({STRUCTURES_FILE} if self.outlines else set())
        scans = (
            path
            for path in sorted(self.listing.files + self.listing.others)
            if self._belongs(path) and path not in self.outlines
        )
        # Every file keeps its number in the sorted folder, also in messages about files that cannot be used
        self.numbered = [
            (number, path) for number, path in enumerate(scans, 1) if self._inside(path).as_posix().lower() not in known
        ]
        self.table = patient_table(self.root)
        self.short = counts_patients(self._inside(path).as_posix() for _, path in self.numbered)
        self.found_before = search.found_before(self.root / PRIVATE_FOLDER)
        self.session = Session(self.root, len(self.numbered), self.found_before)
        self.session.kept_folders = self.classes
        self.room, self.looks = _Room(), _Room(LOOKS)  # for the files that are searched, and that are looked at
        self._later: list[_Later] = []  # files that were looked at, and have to be opened once more for the search
        self._lock = threading.Lock()

    def _inside(self, path: Path) -> Path:
        """The path in the folder. Kept, because it is asked for several times, and `relative_to` is slow: with 20,000
        files, both together made the person wait for a second."""
        if (inside := self.insides.get(path)) is None:
            inside = self.insides[path] = Path(str(path)[len(os.path.join(self.root, "")) :])
        return inside

    def _belongs(self, path: Path) -> bool:
        return not is_hidden(self._inside(path)) and PRIVATE_FOLDER not in self._inside(path).parts

    def run(self, progress: Callable[[int, int], None] | None) -> None:
        """Fill the session, and return when all files are searched. With `progress`, it goes file by file: the next
        one arrives only when the search for text in this one is over."""
        session = self.session
        names, taken, coming = {}, set(), [(Future(), threading.Event()) for _ in self.numbered]
        # The order matters: `searches` gets its work from `pool`, so it has to end after it
        with (
            quiet,
            networks,
            ThreadPoolExecutor(SEARCHES) as searches,
            ThreadPoolExecutor(FILES) as pool,
            self._until_interrupted(),
        ):
            pool.submit(self._let_in, pool, searches, coming)
            # In the order of the folder, whichever file is ready first: the new names follow this order
            for n, (arrives, is_over) in enumerate(coming, 1):
                result = arrives.result()
                if session.stopped:
                    return
                if isinstance(result, Item):
                    if result._patient not in names:
                        names[result._patient] = new_patient(taken, is_known(result._patient))
                    result.name = f"{names[result._patient]}_{new_ending()}"
                session.arrived(result)
                if progress:
                    is_over.wait()
                    progress(n, len(self.numbered))
        if session.stopped:
            return
        session.complete(
            [
                Finding(f"folder {shown_name(path)}", CLOSED, path=path)
                for path in self.listing.closed
                if self._belongs(path)
            ],
            [
                *_notes_on_networks(searches_text=not self.keeps["keeps_text"]),
                *_folder_notes(self.root, self.listing, self.classes),
                *_note_on_outlines(len(self.outlines)),
                *table_notes(self.table, (self._inside(path) for _, path in self.numbered)),
                *patient_notes([(item._patient, item._person, item._issuer) for item in session.items]),
            ],
        )

    @contextlib.contextmanager
    def _until_interrupted(self) -> Iterator[None]:
        # After Ctrl+C in a script or a notebook, the files that are open would all be searched to their end
        try:
            yield
        except KeyboardInterrupt:
            self.session.stop()
            raise

    def _let_in(
        self, pool: ThreadPoolExecutor, searches: ThreadPoolExecutor, coming: list[tuple[Future, threading.Event]]
    ) -> None:
        # A thread of its own, because it waits for memory while `run` waits for files
        for (number, path), each in zip(self.numbered, coming):
            if self.session.stopped:
                each[0].set_result(None)  # `run` may be waiting for this one, and ends with it
                return
            size = _memory(path)
            room = self.room if size > TOO_BIG else self.looks
            room.enter(size)
            pool.submit(self._open_one, searches, number, path, size, room, *each)

    def _open_one(
        self,
        searches: ThreadPoolExecutor,
        number: int,
        path: Path,
        size: float,
        room: _Room,
        arrives: Future,
        is_over: threading.Event,
    ) -> None:
        """Open one file. `arrives` gets the file as soon as a person can look at it, or what is wrong with it.
        `is_over` is set when its text is searched as well, which can be later. `room`: where it has its place."""
        session, search = self.session, None

        def may_stay() -> bool:
            # Whether it can be searched while it is open. If others wait for that, it has to wait as well
            nonlocal room
            if room is self.looks and not self._later and self.room.takes(size):
                room.leave(size)
                room = self.room
            return room is self.room

        try:
            if session.stopped:
                raise Stopped
            if path in self.listing.others:
                raise FileProblem("it is a link to a missing file" if path.is_symlink() else "it is not a regular file")
            if not (kind := kind_of(path)):
                raise FileProblem("this file format is not supported. Export the examination as DICOM, PNG or MP4")
            here = partial(self._arrive, number, arrives)
            search = _open(path, kind, number, session, self.found_before, here, self.keeps, self.suggests, may_stay)
        except Exception as error:  # damaged files fail in many ways; every one is listed
            self._report(error, number, path, arrives)
        finally:
            room.leave(size)
            if search:
                with self._lock:
                    self._later.append(_Later(number, arrives.result(), size, is_over, search))
                searches.submit(self._search_the_most_urgent)
            else:
                is_over.set()

    def _search_the_most_urgent(self) -> None:
        """Open one of the files once more that have arrived without a search, and search it."""
        session = self.session
        with self._lock:  # asked anew each time, because the person has gone on
            each = min(self._later, key=lambda each: _turn(each.number, session))
            self._later.remove(each)
        self.room.enter(each.size)
        try:
            if session.stopped:
                raise Stopped
            item = each.item
            with opened(item.source, item.kind, waits=False) as picture:
                if stamp(item.source) != item._stamp:
                    raise FileProblem(CHANGING)
                item._open = weakref.ref(picture.frames)
                each.search(picture.frames)
        except Exception:  # as in `_open_one`: the file is in the list, and says there why it cannot be approved
            if not session.stopped:
                session.not_searched(each.item)
        finally:
            self.room.leave(each.size)
            each.is_over.set()

    def _report(self, error: Exception, number: int, path: Path, arrives: Future) -> None:
        if not arrives.done():
            arrives.set_result(Finding(label(path, number), reason(error), path=path))
        elif not self.session.stopped:  # it is in the list already, and says there why it cannot be approved
            self.session.not_searched(arrives.result())

    def _arrive(self, number: int, arrives: Future, item: Item) -> None:
        """A person can look at this file. It gets what the folder says about it: its number and the patient."""
        inside = self._inside(item.source)
        item.number = number
        item._patient = (
            self.table.get(listed_as(self.table, inside))
            or item._patient
            or named_patient(item.source, self.root, self.short)
            or f"file {item._digest}"
        )
        arrives.set_result(item)


def _open(
    path: Path,
    kind: str,
    number: int,
    session: Session,
    found_before: dict[str, Found],
    here: Callable[[Item], None],
    keeps: dict[str, bool],
    suggests: bool,
    may_stay: Callable[[], bool],
) -> Callable[[np.ndarray], None] | None:
    """The path of one file, from its bytes to a proposal that a person reviews.

    1. Decoding: `originals.opened` gives all frames as 8-bit gray levels or RGB, whatever the format (`files.py`).
    2. Brightest picture: the highest value of every pixel in all frames (`item.overview`). The region is searched in
       this one picture, and a small copy of it is kept for the overview of all files.
    3. Region: a network marks the pixels of the scan, and a sector or a rectangle is fitted to them
       (`find_area.by_network`, `fit_area.py`). Where it sees no scan, rules propose a region from the frames and from
       the places with text (`find_area.by_both`), so there the text is searched first.
    4. Arrival: `here` hands the file to the session. From then on, a person can look at it and approve it.
    5. Text: a second network searches the frames (`text_search.text_in_frames`). `session.searched` records what it
       found, which becomes black in the copy. If there is no room for the open file (`may_stay`), this returns what is
       left to do with its frames later.

    If text stays (`keeps_text`), it is never searched for: step 5 is left out, and in step 3 the rules go without the
    places with text, unless an earlier session has found them.

    With `suggests`, a third network looks at the places with text at the end of step 5 (`label_reader.py`). Its answers
    are compared with the labels of the list and never become text themselves.

    Steps 1 to 3 and every part of step 5 wait for one of the search threads (`text_search.networks`), which take first
    what a person needs first. What an earlier session found in the same file (`found_before`) is not searched again.
    """
    with contextlib.ExitStack() as files:
        before = stamp(path)

        def soon() -> tuple[bool, float]:  # is it one that was passed, and how far is it
            return False, number - AHEAD - 0.5

        look = networks.do(soon, lambda: _first_look(path, kind, before, files, found_before))
        picture, brightest, found, area = look.picture, look.brightest, look.found, look.area
        text, marked = (found.text, found.marked) if found else (None, "")
        if area:
            corners, is_proposed = None if _is_whole(area, brightest.shape) else area, True
        else:  # the rules need to know where there is text
            if text is None and not keeps["keeps_text"]:
                text, marked = _text_in(picture.frames, soon, session)
            # In a search thread, too: every thread that uses a network keeps one of its own
            corners, is_proposed = networks.do(soon, lambda: find_area.by_both(picture.frames, brightest, text or {}))
            if text is None and corners is None:  # it may be a screen full of text, so a person has to decide
                is_proposed = False
        item = _item(path, kind, picture, brightest, look.digest, corners, is_proposed)
        item._stamp, item._glance, item.keeps_outside, item.keeps_text = (
            before,
            look.glance,
            keeps["keeps_outside"],
            keeps["keeps_text"],
        )
        if item.keeps_outside:  # the scan was found all the same, in case a person wants to cut it out
            item.corners, item.undecided = None, False
        item._found_is_saved = found is not None and (item.keeps_text or found.text is not None)
        if item.keeps_text:  # `text` is None if nobody has ever searched, so a later session with the search does
            item.search, item._found = OFF, Found(text, area, marked)
            here(item)
            return None
        if text is None:  # step 4, before the text is known
            item._open = weakref.ref(picture.frames)
            here(item)
            search = partial(_search, item, area, session, suggests)
            if not may_stay():
                return search
            search(picture.frames)
        else:
            _has_text(item, area, session, suggests, picture.frames, brightest, text, marked)
            here(item)
        return None


def _is_whole(area: Corners, shape: tuple[int, int]) -> bool:
    """Whether an area leaves out nothing of the picture."""
    if area.keys() == {*CORNERS}:  # nothing of it lies beside its corners
        across = [x / shape[1] for x, _ in area.values()]
        if min(across) > 0.05 or max(across) < 0.95:  # to draw it takes longer than all else about a known file
            return False
    return bool(area_pixels(area, shape).all())


def _text_in(frames: np.ndarray, due: Due, session: Session) -> tuple[dict[Box, list[int]], str]:
    marked = np.zeros(frames.shape[1:3], bool)
    boxes = text_in_frames(frames, due, lambda: session.stopped, marked)
    return places(boxes), packed(marked)


def _search(item: Item, area: Corners | None, session: Session, suggests: bool, frames: np.ndarray) -> None:
    """Step 5 of `_open`, for a file that has arrived."""
    text, marked = _text_in(frames, partial(_turn, item.number, session), session)
    brightest = overview(frames, BRIGHTEST)
    brightest = brightest.max(axis=2) if brightest.ndim == 3 else brightest
    _has_text(item, area, session, suggests, frames, brightest, text, marked)


def _has_text(
    item: Item,
    area: Corners | None,
    session: Session,
    suggests: bool,
    frames: np.ndarray,
    brightest: np.ndarray,
    text: dict[Box, list[int]],
    marked: str,
) -> None:
    """The search in a file is over: the end of step 5. `area`: as the networks found it."""
    dark = [box for box in text if is_dark(brightest, box)]
    if suggests:  # as long as the file is open
        seen = {box: shown_in for box, shown_in in text.items() if box not in dark}
        item._read = networks.do(partial(_turn, item.number, session), lambda: _read(frames, seen))
    item._found = Found(text, area, marked)
    session.searched(
        item,
        {box: shown_in for box, shown_in in text.items() if box not in dark},
        dark,
        [DARK_TEXT] * bool(dark),
    )


class _FirstLook(NamedTuple):
    digest: str
    picture: Picture
    brightest: np.ndarray  # gray levels, (H, W)
    glance: bytes
    found: Found | None  # by an earlier session
    area: Corners | None


def _first_look(
    path: Path, kind: str, before: tuple[int, ...], files: contextlib.ExitStack, found_before: dict[str, Found]
) -> _FirstLook:
    """Steps 1 to 3 of `_open`. `before`: the stamp of the file. `files` closes the picture later."""
    digest = digest_of(path)
    header = header_of(path) if kind == "DICOM" else None
    if header is not None and (modality := str(header.get("Modality") or "")) not in ULTRASOUND:
        # The clean copy says that it is ultrasound, which must be true
        what = f" ({modality})" if modality in ("CR", "CT", "DX", "MG", "MR", "NM", "PT", "RF", "XA") else ""
        raise FileProblem(f"its header specifies another modality{what}, not ultrasound")
    picture = files.enter_context(opened(path, kind, waits=False, header=header))
    if stamp(path) != before:
        raise FileProblem(CHANGING)
    brightest = overview(picture.frames, BRIGHTEST)
    glance, brightest = at_a_glance(brightest), brightest.max(axis=2) if brightest.ndim == 3 else brightest
    found = found_before.get(digest)
    area = found.area if found else find_area.by_network(brightest)
    return _FirstLook(digest, picture, brightest, glance, found, area)


def _read(frames: np.ndarray, text: dict[Box, list[int]]) -> list[list[np.ndarray]]:
    """What the label reader sees at each place, in the first frame that shows it. That is one of the first TOGETHER,
    because the search looks at so many at a time.

    A suggestion is a help only, so whatever goes wrong here must not stop the text from being removed.
    """
    try:
        return label_reader.read(
            [
                label_reader.first_with_text([label_reader.crop_of(frames[k], box) for k in shown_in[:TOGETHER]])
                for box, shown_in in text.items()
            ]
        )
    except Exception:  # then nothing is suggested, and the person labels the file without that
        return []


def _item(
    path: Path,
    kind: str,
    picture: Picture,
    brightest: np.ndarray,
    digest: str,
    corners: Corners | None,
    is_proposed: bool,
) -> Item:
    """A file with all that is known without its text."""
    if set_before := read_area(path, brightest.shape):  # by a person, in SlicerUltrasound
        corners, is_proposed = set_before, True
    n_frames, header = len(picture.frames), picture.header
    item = Item(
        path,
        "",
        kind,
        brightest.shape,
        n_frames,
        corners,
        {},
        search=SEARCHING,
        fps=picture.fps,
        undecided=not is_proposed,
        _digest=digest,
        _colour=picture.frames.ndim == 4,
        _notes=[picture.warning] * bool(picture.warning) + [NO_RATE] * (not picture.fps_known),
    )
    item._notes += [ALMOST_BLACK] * int(brightest.max() < DARK)
    item._fan = corners if item.area_shape in FANS else None
    if header is not None:
        item._notes += [UNEVEN_RATE] * (n_frames > 1 and runs_unevenly(header))
        item._notes += [SCREENSHOT] * (header_words(header, "Modality") in (["OT"], ["SC"]))
        item._notes += [RENDERED] * is_rendered(header)
        item._place = place_of(header)
        # split and join: a line break inside a name would break the private table
        name, item._born, number, item._issuer = (
            " ".join(str(header.get(keyword) or "").split()).strip("^ ")
            for keyword in ("PatientName", "PatientBirthDate", "PatientID", "IssuerOfPatientID")
        )
        item.scanner = scanner_names(header)[0]
        item._people = people(header)
        item._person = " ".join(re.findall(r"\w+", f"{name} {item._born}".casefold()))
        if number:
            item._patient = f"DICOM patient ID {number}"
        elif name:
            # Tables are read without spaces at the end
            item._patient = f"DICOM patient name {name} {item._born}".strip()
    return item


def _folder_notes(root: Path, listing: Listing, classes: dict[str, str]) -> list[str]:
    notes = []
    if absent := sorted(classes[key] for key in classes.keys() - {folded(path.name) for path in listing.folders}):
        notes.append(
            f"No folder is named {' or '.join(absent)}. Check the spelling: otherwise, the new files carry no class "
            "information."
        )
    if links := sum(path.is_symlink() for path in listing.folders):
        notes.append(
            f"{counted(links, 'linked folder')} {'was' if links == 1 else 'were'} not opened. If the dataset includes "
            "these files, copy them into this folder."
        )
    hidden = (path for path in listing.files if is_hidden(path.relative_to(root)))
    if n := sum(map(_looks_like_a_scan, hidden)):
        notes.append(
            f"{counted(n, 'hidden scan')} {'was' if n == 1 else 'were'} excluded. If the dataset includes them, "
            "remove the leading dot from the name of the file or of its folder."
        )
    return notes


def _notes_on_networks(searches_text: bool) -> list[str]:
    no_text = searches_text and not text_search.is_usable()
    return [NO_TEXT_NETWORK] * no_text + [NO_REGION_NETWORK] * (not find_area.is_usable())


def _note_on_outlines(n: int) -> list[str]:
    return [
        f"{counted(n, 'file')} {'is' if n == 1 else 'are'} named as segmentation masks. They are not copied."
    ] * bool(n)


def _looks_like_a_scan(hidden: Path) -> bool:
    if hidden.name.startswith("._") or "__MACOSX" in hidden.parts:  # what a Mac knows about another file
        return False
    try:
        return bool(kind_of(hidden))
    except OSError:
        return False


def check_folder(folder: Path, out_dir: Path | None = None) -> str:
    """Refuse a folder that holds other things than scans, or where nothing can be saved. Better now than after hours
    of looking at pictures. Returns a warning if a cloud copies the folder, or "".

    `out_dir`: for the copies, if they do not go next to the folder. It need not exist."""
    folder = folder.resolve()
    place = next(each for each in (out_dir, *out_dir.parents) if each.is_dir()) if out_dir else folder.parent
    if any(_is_same(folder, each) for each in (Path.home(), Path(folder.anchor))):
        raise DataError(
            "This folder contains more than scans. Move the scans to a dedicated folder, and choose that folder."
        )
    if not _can_write(folder):
        raise DataError(
            "This folder is read-only, but the private linkage table has to be saved in it. Copy the folder to a local "
            "drive, for example into Documents, and choose the copy."
        )
    if not _can_write(place):
        raise DataError(
            "The new files are saved next to this folder, and that location is read-only. Choose another output "
            "folder, or move the scans to a new folder inside this one, and choose that folder."
            if place == folder.parent
            else "The output folder is read-only. Choose another one."
        )
    if (private := folder / PRIVATE_FOLDER).is_dir() and not _can_write(private):
        raise DataError(
            "Another user has de-identified this folder, and only that user has access to the private linkage table in "
            "it. Ask that user to continue, or copy the scans, without the table, to a folder of your own."
        )
    if any(SYNCHRONISED.search(part) for part in folder.parts):
        return (
            "This folder appears to be synchronized with a cloud service, such as OneDrive. The new files and the "
            "private linkage table would then be uploaded as well. If this is not permitted, move the files to a "
            "folder that is not synchronized, and start again."
        )
    return ""


def _is_same(one: Path, other: Path) -> bool:
    # Not by their names: on macOS, `resolve` leaves capital and small letters as they were typed
    try:
        return one.samefile(other)
    except OSError:  # one of them is not there
        return False


def _can_write(folder: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False
