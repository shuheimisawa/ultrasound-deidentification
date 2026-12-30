"""The page for de-identification: the requests it sends, answered with `session.Session`.

The shape of the retained region is computed in the session, so the page shows exactly what will be written.
"""

from __future__ import annotations

import json
import threading
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np
from pydicom.dataset import Dataset

from ultrasound_deidentification._slicer.dicom_header import LOSSLESS, OPTIONS, PRESETS, STANDARD
from ultrasound_deidentification._slicer.image_area import CORNERS, SECOND, Corners, area_pixels, resized
from ultrasound_deidentification.app import folder_window, inspection
from ultrasound_deidentification.app.last_search import Checked, LastSearch
from ultrasound_deidentification.app.server import File, Page, changes, picture, reads
from ultrasound_deidentification.clean_copies import (
    NO_RATE,
    copies_there,
    names_there,
    new_header,
    usual_folder,
    withdrawn_copies,
)
from ultrasound_deidentification.deidentify import APPROVED, SKIPPED, TO_REVIEW, UNEVEN_RATE, Session
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import BRIGHTEST, DARKEST, SHAPES, Item, borders, overview
from ultrasound_deidentification.labels import LABELS_FILE, UNCLEAR, takes_one
from ultrasound_deidentification.names import folded, label
from ultrasound_deidentification.originals import reason
from ultrasound_deidentification.output_folders import RENAMED
from ultrasound_deidentification.reel import Reel, Replaced
from ultrasound_deidentification.session import MayBeAName
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER, written_path

SMALL = 420  # pixels: the longer side of a file among all others
YELLOW = (255, 216, 77)  # of the border around what is kept, as `--keep` in app.css
TRIES = 3  # to open a file that another request closes meanwhile
SLOWEST, FASTEST = 5, 30  # frames per second in which a video plays, whatever its header says


class CleanPage(Page):
    """Look at every file of a session, adjust the area to keep, approve or skip, and write the clean copies.

    The files may still be arriving, see `Session`. The page asks for `news` until all are there. `options`: the DICOM
    fields that stay, with `LOSSLESS` if their pixels do, and `folders`: see `Session.export`.
    """

    html = "clean.html"

    def __init__(
        self,
        session: Session,
        out_dir: Path | None = None,
        options: Iterable[str] = STANDARD,
        folders: str = RENAMED,
    ):
        super().__init__()
        self.session, self.out_dir = session, out_dir  # `out_dir`: for the clean copies, None for the usual place
        self._saved_in: Path | None = None  # where the copies were written last
        self._checked = Checked(session.folder, session.folder / PRIVATE_FOLDER)
        self._goes_on = False  # whether a check that was cut off the last time was looked for
        self.options, self.folders = frozenset(options), folders
        self._copied = self._copies()
        # The session holds the pictures of one file, and an approval is about the area as it was when it was checked
        self._one_at_a_time = session.lock
        self._overviews: dict[tuple[int, str], File] = {}
        self._one_video_at_a_time, self._one_tries_again = threading.Lock(), threading.Lock()

    def save_in(self, out_dir: Path, options: Iterable[str], folders: str, kept_folders: Iterable[str]) -> None:
        """Something else was chosen for the copies. The pictures and all decisions stay as they are."""
        with self._one_at_a_time:  # after a save that still goes on
            self.out_dir, self.options, self.folders = out_dir, frozenset(options), folders
            self.session.kept_folders = {folded(name): name for name in kept_folders}
            self._copied = self._copies()

    def close(self) -> None:
        """Open no more files, and search no more."""
        with self._one_at_a_time:  # after a save that still goes on, or the last search that it begins would stay
            super().close()
            self.session.stop()
            self.session.forget_frames()

    @changes
    def leave(self) -> None:
        """Back to the front page, which keeps this one open."""
        with self._one_at_a_time:  # after a save that still goes on, or the last search that it begins would stay here
            self.session.forget_frames()
        super().leave()

    @reads
    def state(self) -> dict:
        """Everything but the pictures."""
        with self._one_at_a_time:
            return self.news(0) | {"shapes": SHAPES, "groups": self._groups()}

    @reads
    def news(self, known: int) -> dict:
        """What has happened in the background since the page knew of `known` events: files that arrived, or whose
        search for text has ended."""
        with self._one_at_a_time:
            session = self.session
            if session.is_complete and not self._goes_on:
                self._continue_check()
            return {
                "files": {i: self._short(i) for i in sorted({*session.news[known:]})},
                "known": len(session.news),
                "to_come": session.to_come,
                "complete": session.is_complete,
                "problems": [str(problem) for problem in session.problems],
                "notes": [*session.notes],  # a copy, because more may come before it is sent
            }

    @reads
    def facts(self, i: int) -> dict:
        """The same as `open` for a file that is open already."""
        self._known(i)
        with self._one_at_a_time:
            return self._file(i)

    @reads
    def open(self, i: int) -> dict:
        """A file with its area and the text that was found, once its first frame is there. With this answer, the page
        lets a person approve the file, so it must not come before there is something to see."""
        with self._one_at_a_time:
            self._overviews.clear()
        self._from_reel(i, lambda reel: reel.frame(0), again=True)
        return self.facts(i)

    @reads
    def frame(self, i: int, t: int) -> File:
        """One original picture."""
        if not 0 <= t < self._known(i).n_frames:
            raise LookupError
        return picture(self._from_reel(i, lambda reel: reel.frame(t)))

    @reads
    def brightest(self, i: int) -> File:
        """The brightest value of every pixel in all frames: shows bright letters that are visible for a moment."""
        return self._overview(i, BRIGHTEST)

    @reads
    def darkest(self, i: int) -> File:
        """The same for dark letters."""
        return self._overview(i, DARKEST)

    @reads
    def glance(self, i: int) -> File:
        """A file in one small picture, for looking at several files at once. Of a video, it shows the brightest value
        of all frames, so that no bright letter and no part of the scan is missing in it."""
        return File(self._known(i)._glance, "image/jpeg")

    @reads
    def small(self, i: int, drawn: int) -> File:
        """The same with the border of its area and its black boxes, among all other files. `drawn`: see `_short`."""
        item = self._known(i)
        glance = cv2.imdecode(np.frombuffer(item._glance, np.uint8), cv2.IMREAD_COLOR_RGB)
        scale = SMALL / max(glance.shape[:2])
        small = cv2.resize(glance, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else glance
        if not item.undecided:
            shape, corners = small.shape[:2], item.corners  # once, because they can change meanwhile
            corners = corners and resized(corners, item.shape, shape)
            small = _with_border(small, area_pixels(corners, shape))
        across, down = small.shape[1] / item.shape[1], small.shape[0] / item.shape[0]
        for left, top, right, bottom in item.black_boxes:
            small[floor(top * down) : ceil(bottom * down), floor(left * across) : ceil(right * across)] = 0
        return File(cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes(), "image/jpeg")

    @reads
    def moving(self, i: int) -> File:
        """The same video as it plays: a line of JSON with the number of pictures per second and the size of each in
        bytes, and then the pictures."""
        item = self._known(i)
        # One after the other, to save memory. Not with the lock of the session: an approval must not wait for a video
        with self._one_video_at_a_time, _in_our_words():
            pictures, pace = self.session.small_video(i, _pace(item))
        about = json.dumps({"pace": pace, "sizes": [len(each) for each in pictures]})
        return File(b"\n".join([about.encode(), b"".join(pictures)]))

    @changes
    def look(self, i: int, corner: str, x: float, y: float) -> dict:
        """What the area would be with a corner at another place. Changes nothing."""
        item, corners = self._known(i), self._moved(i, corner, x, y)
        return {"corners": corners, "area": _lines(item.kept_with(corners))}

    @changes
    def move(self, i: int, corner: str, x: float, y: float) -> dict:
        """Move a corner of the area."""
        with self._one_at_a_time:
            self.session.set_corners(i, self._moved(i, corner, x, y))
            return self._file(i)

    @changes
    def shape(self, i: int, shape: str) -> dict:
        """Keep one of the two kinds of fans, a rectangle, or the whole image."""
        self._known(i)
        if shape not in SHAPES:
            raise LookupError
        with self._one_at_a_time:
            self.session.set_shape(i, shape)
            return self._file(i)

    @changes
    def layout(self, i: int, upside_down: bool, two: bool) -> dict:
        """The probe is at the lower end, or two pictures are beside each other: look for the best area of this kind."""
        self._known(i)
        self.session.set_layout(i, upside_down is True, two is True)  # takes the lock itself, but not for the network
        return self.facts(i)

    @changes
    def text(self, i: int, boxes: list, keep: bool) -> dict:
        """Keep the text in these boxes, or make it black again."""
        self._known(i)
        if not all(isinstance(box, list) and all(type(edge) is int for edge in box) for box in boxes):
            raise LookupError
        with self._one_at_a_time:
            self.session.keep_text(i, map(tuple, boxes), keep is True)
            return self._file(i)

    @changes
    def box(self, i: int, box: list, black: bool) -> dict:
        """Draw a black box over what the search for text has missed, or take one away."""
        self._known(i)
        if len(box) != 4 or not all(type(edge) in (int, float) and abs(edge) < 1e5 for edge in box):
            raise LookupError
        with self._one_at_a_time:
            self.session.black_out(i, box, black is True)
            return self._file(i)

    @changes
    def label(self, i: int, group: str, label: str, on: bool, also: bool = False) -> dict:
        """Give a file a label, or take it away."""
        self._known(i)
        self._with_labels(group, label)
        with self._one_at_a_time:
            self.session.label(i, group, label, on is True, also is True)
            return self._labelled(i)

    @changes
    def new_label(self, i: int, group: str, label: str, sure: bool = False) -> dict:
        """Add a label to the list, and give it to this file. `ask`: it is not added yet, because it may be a name."""
        self._known(i)
        self._with_labels(group, label)
        with self._one_at_a_time:
            try:
                group, label = self.session.new_label(group, label, sure is True)
            except MayBeAName as error:
                return {"ask": str(error)}
            self.session.label(i, group, label)
            if self.front:
                self.front.learned(group, label)
            return self._labelled(i) | {"groups": self._groups()}

    @reads
    def metadata(self, i: int) -> dict:
        """What would be in the header of the copy, and what is gone. The original values come only with `originals`."""
        if self._known(i).kind != "DICOM":
            return {"rows": [], "kind": self._known(i).kind}
        return {"rows": inspection.compared(*self._headers(i)), "kind": "DICOM"}

    @reads
    def originals(self, i: int) -> dict:
        """The values in the original header, for a person who wants to see them on this computer."""
        return inspection.originals(self._headers(i)[0]) if self._known(i).kind == "DICOM" else {}

    @changes
    def approve(
        self, i: int, corners: dict | None, stays: list, labels: list | None = None, black: list | None = None
    ) -> dict:
        """A person reviewed the file and found no identifiers in the region with these corners.

        `stays`: the boxes of the text that was marked as retained. `labels`: the suggested labels that were shown, each
        with its group. The file gets them. `black`: the black boxes that were shown.
        """
        return self._approve({i: {"corners": corners, "stays": stays, "labels": labels or [], "black": black or []}})[i]

    @changes
    def approve_all(self, files: dict) -> dict:
        """The same for several files that were on the screen at once: number -> corners, stays, labels and
        black. All of them, or none."""
        if not files or not all(i.isdecimal() for i in files):
            raise LookupError
        return self._approve({int(i): seen for i, seen in files.items()})

    @changes
    def skip(self, i: int) -> dict:
        """Leave the file out."""
        self._known(i)
        with self._one_at_a_time:
            self.session.skip(i)
            return self._decided(i)

    @changes
    def back(self) -> dict:
        """Take back the newest decision. The page then shows its files again."""
        with self._one_at_a_time:
            return {i: self._decided(i) for i in self.session.take_back()}

    @reads
    def before_saving(self) -> dict:
        """What would be written, and how many earlier copies would only be removed."""
        # Without the lock: it looks for every copy on the disk, and an approval must not wait for that
        withdrawn = withdrawn_copies(self.session, self.out_dir, self.folders)
        out_dir = self.out_dir or usual_folder(self.session.folder, folders=self.folders)
        with self._one_at_a_time:
            states = Counter(item.status for item in self.session.items)
            fields = self.options - {LOSSLESS}
            return {
                "approved": states[APPROVED],
                "skipped": states[SKIPPED],
                "waiting": states[TO_REVIEW],
                "problems": len(self.session.problems),
                "withdrawn": withdrawn,
                "to": str(out_dir),
                "folders": self.folders,
                "lossless": LOSSLESS in self.options,
                "keeps_text": any(item.keeps_text for item in self.session.items),
                "keeps_outside": any(item.keeps_outside for item in self.session.items),
                "scanners": self.session.scanners_to_keep(self.options),
                "preset": next((name for name, kept in PRESETS.items() if fields == {*kept}), "Custom"),
                "fields": [option.label for name, option in OPTIONS.items() if name in self.options],
                "dicom": any(item.kind == "DICOM" and item.status == APPROVED for item in self.session.items),
                "labels": self._labels_to_save(),
                "earlier_labels": self.session.labels is None and (out_dir / LABELS_FILE).exists(),
            }

    def _labels_to_save(self) -> dict | None:
        # Every label that will be in the table, because a person has typed some of them
        session = self.session
        if session.labels is None:
            return None
        approved = [i for i, item in enumerate(session.items) if item.status == APPROVED]
        mine = [session.labels_of(i) for i in approved]
        used = Counter((group, label) for each in mine for group, labels in each.items() for label in labels)
        counts = {
            group: [[label, used[group, label]] for label in [*labels, UNCLEAR] if used[group, label]]
            for group, labels in session.labels.groups.items()
        }
        return {
            "files": sum(map(bool, mine)),
            "used": [{"group": group, "labels": labels} for group, labels in counts.items() if labels],
        }

    @changes
    def save(self) -> dict:
        """Write the approved files. The page then follows the last search in them, see `searched`."""
        with self._one_at_a_time:
            before, earlier = self.last_search, None
            if before and before.folder == (self.out_dir or usual_folder(self.session.folder, folders=self.folders)):
                before.stop(and_earlier=False)  # its files change now, and the next check looks at all of them
                earlier = before.earlier
            elif before and not before.was_told:
                earlier = before  # it goes on: nobody has its result yet
            self.report(0, 0)
            try:
                summary = self.session.export(
                    self.out_dir, progress=self.report, options=self.options, folders=self.folders
                )
            except BaseException:
                if before and before is not earlier and not before.was_told:
                    self._check(before.folder, before.search_text, earlier)
                raise
            self._saved_in, self._goes_on, self._copied = summary.out_dir, True, self._copies()
            self._check(summary.out_dir, not any(item.keeps_text for item in self.session.items), earlier)
        return {
            "summary": str(summary),
            "fields": summary.fields,
            "written": summary.exported,
            "folder": str(summary.out_dir),
            "table": str(summary.key_file),
        }

    def _check(self, folder: Path, search_text: bool, earlier: LastSearch | None) -> None:
        # With the numbers that the files have here: the number of a copy in its folder would lead to another file
        number_of = {item._digest: item.number for item in self.session.items}
        numbers = {row["new_file"]: number_of[row["sha256"]] for row in self._rows() if row["sha256"] in number_of}
        self.last_search = LastSearch(folder, search_text, self._checked, numbers, earlier)

    def _continue_check(self) -> None:
        """Go on with a check that was cut off, such as by the end of the app: nobody has got its result."""
        self._goes_on = True
        other = self.last_search if self.last_search and not self.last_search.was_told else None
        if (unfinished := self._checked.unfinished()) and not (other and other.folder == unfinished[0]):
            folder, search_text = unfinished
            search_text = search_text and not any(item.keeps_text for item in self.session.items)
            self._check(folder, search_text, other)

    def _rows(self) -> list[dict]:
        return copies_there(self.session.folder, self.out_dir, self.folders)

    def _copies(self) -> set[str]:
        """Which originals have a copy in the output folder now: their checksums and their paths."""
        return {row[each] for row in self._rows() for each in ("sha256", "original_file")}

    @changes
    def show_folder(self) -> dict:
        """Open the folder with the new files in the file manager. `opens`: False if this computer has none."""
        if self._saved_in is None:
            raise LookupError
        return {"opens": folder_window.show(self._saved_in)}

    def _approve(self, files: dict[int, dict]) -> dict[int, dict]:
        with self._one_at_a_time:
            for i, seen in files.items():
                item = self._known(i)
                if not isinstance(seen, dict) or not isinstance(seen.get("stays"), list):
                    raise LookupError
                if not isinstance(seen.get("black", []), list):
                    raise LookupError
                if not all(
                    isinstance(each, list) and [*map(type, each)] == [str, str] for each in seen.get("labels", [])
                ):
                    raise LookupError
                if self.session.could_not_be_seen(i):
                    raise DataError("Some frames of this file could not be displayed. Open it again before approval.")
                # Less text may stay than was seen, as after a search that has ended meanwhile, but not more
                if (
                    seen.get("corners") == _plain(item.corners)
                    and all(list(box) in seen["stays"] for box in item.text_that_stays())
                    and sorted(map(list, item.black_boxes)) == seen.get("black", [])
                ):
                    continue
                raise DataError(
                    "The retained region was changed elsewhere, for example in another tab. Review the file again."
                )
            self.session.approve(*files)  # first, because it can be refused
            for i, seen in files.items():
                self.session.accept(i, map(tuple, seen.get("labels", [])))
            self.session.now = self.session.items[max(files)].number + 1  # what is looked at next is searched first
            return {i: self._decided(i) | (self._labelled(i) if self.session.labels else {}) for i in files}

    def _headers(self, i: int) -> tuple[Dataset, Dataset]:
        with _in_our_words("The metadata of this file cannot be shown: {}."):
            names_there(self.session, self.out_dir)  # without the lock: an approval must not wait until they are read
            with self._one_at_a_time:
                return new_header(self.session, self.session.items[i], self.out_dir, self.options)

    def _with_labels(self, *texts: str) -> None:
        """An error if labels are off, or if one of these is no text."""
        if self.session.labels is None or not all(isinstance(text, str) for text in texts):
            raise LookupError

    def _groups(self) -> list[dict] | None:
        labels = self.session.labels
        return labels and [
            {"name": name, "labels": [*there, UNCLEAR], "one": takes_one(name)} for name, there in labels.groups.items()
        ]

    def _labelled(self, i: int) -> dict:
        # What a label changes: nothing about the picture, so the approval of the file stays
        return {
            "labels": self.session.labels_of(i),
            "suggested": [each._asdict() for each in self.session.suggested(i)],
            "unsaved": self.session.unsaved or self.session.labels.unsaved,
        }

    def _known(self, i: int) -> Item:
        if not 0 <= i < len(self.session.items):
            raise LookupError
        return self.session.items[i]

    def _from_reel(self, i: int, ask: Callable[[Reel], np.ndarray], again: bool = False) -> np.ndarray:
        """What `ask` gets from the frames of a file. Without the lock, because they may still be on their way."""
        self._known(i)
        with _in_our_words():
            for attempt in range(TRIES):
                # Whoever tries again does so alone, or two requests could go on closing each other's file
                with self._one_tries_again if attempt else nullcontext():
                    with self._one_at_a_time:
                        if self.session.stopped:  # it would be opened for nobody
                            raise Replaced("the page was closed")
                        reel = self.session.show(i, again)
                    try:
                        return ask(reel)
                    except Replaced:  # by a request for another file
                        if attempt == TRIES - 1:
                            raise

    def _overview(self, i: int, view: str) -> File:
        with self._one_at_a_time:
            if there := self._overviews.get((i, view)):
                return there
        file = picture(overview(self._from_reel(i, lambda reel: reel.frames()), view))
        self._overviews[i, view] = file
        return file

    def _moved(self, i: int, corner: str, x: float, y: float) -> Corners:
        item = self._known(i)
        if (
            item.corners is None
            or corner not in (*CORNERS, *((SECOND,) if item.has_two else ()))
            or not all(type(value) in (int, float) and abs(value) < 1e5 for value in (x, y))
        ):
            raise LookupError
        return item.moved(corner, float(x), float(y))

    def _short(self, i: int) -> dict:
        item = self.session.items[i]
        # The number and the harmless words of the old name, as everywhere: a screenshot must not give a patient away
        return {
            "name": item.name,
            "old": label(item.source, item.number),
            "kind": item.kind,
            "frames": item.n_frames,
            "status": item.status,
            "search": item.search,
            "shape": item.area_shape,
            "copied": bool(self._copied & {item._digest, written_path(item.source)}),
            # Another number for every other area or box, as a part of the address of `small`: a browser keeps what it
            # has seen
            "drawn": zlib.crc32(repr((item.corners, sorted(item.black_boxes))).encode()) % 10**9,
        }

    def _decided(self, i: int) -> dict:
        # After a decision or a change. `unsaved`: it could not be written into the private folder, so the page says so:
        # otherwise a person learns only from the summary of an export that the review of hours ends with the program
        labels = self.session.labels
        return self._short(i) | {"unsaved": self.session.unsaved or labels is not None and labels.unsaved}

    def _file(self, i: int) -> dict:
        item = self.session.items[i]
        inside, staying = set(item.text_inside()), set(item.text_that_stays())
        labels = self._labelled(i) if self.session.labels else {}
        return (
            self._decided(i)
            | labels
            | {
                "height": item.shape[0],
                "width": item.shape[1],
                "corners": _plain(item.corners),
                "upside_down": item.upside_down,
                "two": item.has_two,
                "area": _lines(item.keep),
                "notes": item.notes,
                # Among several files, only what bears on the decision about them
                "warnings": [note for note in item.notes if note not in (NO_RATE, UNEVEN_RATE)],
                "fps": _pace(item),
                "text": [
                    {"box": box, "frames": frames, "inside": box in inside, "stays": box in staying}
                    for box, frames in item.text.items()
                ],
                "boxes": sorted(item.black_boxes),
            }
        )


def _pace(item: Item) -> float:
    return min(FASTEST, max(SLOWEST, item.fps))


@contextmanager
def _in_our_words(text: str = "This file cannot be displayed: {}. It cannot be approved at present.") -> Iterator[None]:
    # The text of an error could quote the file or its name, so only `reason` speaks of it
    try:
        yield
    except Exception as error:  # damaged files fail in many ways
        raise DataError(text.format(reason(error))) from None


def _with_border(picture: np.ndarray, area: np.ndarray) -> np.ndarray:
    """An RGB picture with a line around an area, bool (H, W)."""
    # Drawing the area as a smooth surface and cutting it at one half avoids a staircase
    surface = cv2.GaussianBlur(area.astype(np.float32), (0, 0), max(area.shape) / 260)
    contours, _ = cv2.findContours((surface > 0.5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return cv2.polylines(picture.copy(), contours, True, YELLOW, 2, cv2.LINE_AA)


def _plain(corners: Corners | None) -> dict[str, list[float]] | None:
    return None if corners is None else {name: [float(value) for value in point] for name, point in corners.items()}


def _lines(keep: np.ndarray) -> list[list[list[float]]]:
    return [line.tolist() for line in borders(keep)]
