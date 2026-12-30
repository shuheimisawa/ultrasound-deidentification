"""The files of a folder and the decisions about them: what is retained of each, and whether it was approved."""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import re
import stat
import threading
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable
from math import ceil, floor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ultrasound_deidentification import clean_copies, label_reader, search
from ultrasound_deidentification._slicer.dicom_header import OPTION_OF, STANDARD
from ultrasound_deidentification._slicer.image_area import (
    SECOND,
    Corners,
    is_cut_off,
    is_upside_down,
    names_in,
    rectangle_corners,
    resized,
    turned_over,
    with_tip,
    with_wide_top,
    without_window,
)
from ultrasound_deidentification.clean_copies import Summary
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.find_area import in_layout
from ultrasound_deidentification.item import (
    APPROVED,
    FAILED,
    FAN,
    FANS,
    POINTED,
    RECTANGLE,
    SEARCHED,
    SEARCHING,
    SKIPPED,
    TO_REVIEW,
    WHOLE,
    Item,
    brightest_of,
    small_video,
)
from ultrasound_deidentification.labels import UNCLEAR, Groups, Labels, is_standard, takes_one, why_not
from ultrasound_deidentification.names import is_harmless, may_name_someone
from ultrasound_deidentification.originals import Finding, is_hidden, look_into, quiet, unchanged
from ultrasound_deidentification.output_folders import RENAMED
from ultrasound_deidentification.reel import Reel
from ultrasound_deidentification.search import Found, corners_from, packed, unpacked
from ultrasound_deidentification.tables import Ledger, locked
from ultrasound_deidentification.text_search import Box
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER, counted

DECISIONS_FILE, DECISIONS_LOCK = "PRIVATE_review_decisions.json", "PRIVATE_review_decisions.lock"
SET_ASIDE_FILE = "PRIVATE_review_decisions_before.json"  # the decisions before the review began anew
NOT_SEARCHED = "Text detection failed for this file, so it cannot be approved. Skip it."
MAY_BE_A_NAME = (
    "This is also in the name of a file or folder, or of a person in the DICOM header. Add it only if it names no one."
)
NOW_AND_THEN = 30  # seconds: how often it is saved what was found, while files are still being opened


class MayBeAName(DataError):
    """A new label that a person has to look at once more, see `Session.new_label`."""


def _one_at_a_time(method: Callable) -> Callable:
    """Marks a method of `Session` that holds its `lock` from the first look to the last change. Otherwise, a file whose
    search for text fails between the two could stay approved."""

    @functools.wraps(method)
    def alone(self: Session, *args: object, **kwargs: object) -> object:
        with self.lock:
            return method(self, *args, **kwargs)

    return alone


class Session:
    """The files of one folder and the decisions about them. `i` counts from 0.

    The files can arrive one after the other, while the user already looks at the first ones: see `arrived` and
    `searched`. These two are called by the threads that open the files, and everything else by the one that serves the
    person. So every change is made while holding `lock`: the methods take it themselves. Only `frames`, `show`,
    `forget_frames` and `export` do not, because they open files: whoever calls them from several threads holds it.
    """

    def __init__(self, folder: Path, to_come: int = 0, found_before: dict[str, Found] | None = None):
        self.folder, self.to_come = folder, to_come  # the number of files that are not open yet
        self.is_complete = False  # every file is here and searched
        self.items: list[Item] = []
        self.problems: list[Finding] = []
        self.notes: list[str] = []
        self.lock = threading.RLock()
        self.news: list[int] = []  # numbers of the files that arrived, or whose search for text ended, one by one
        self.stopped = False
        self.now = 0  # the number of the file on the screen
        self._arrival = threading.Condition(self.lock)
        self._saved: dict = {}  # decisions of earlier sessions. Files that are not here yet have only these
        self._by_content: dict[str, str] = {}  # SHA-256 -> name of the file in `_saved`
        self._began_anew = -math.inf  # decisions from before this time do not count, see `remember_decisions`
        self._names: dict[Path, str] = {}  # of the files in the table of decisions, see `_called`
        self._found_before = found_before or {}
        self._found_goes_on = bool(found_before)  # what is found now can be added to what is saved
        self._found_saved_at = -math.inf  # on the clock `time.monotonic`
        self._new_found: list[Item] = []  # files whose search is over, and not saved yet
        self._patients: set[str] = set()  # see `_people`
        self._met = 0  # how many files are in there
        self._verdicts: dict[tuple[str, str], str] = {}  # see `_names_someone`
        self.kept_folders: dict[str, str] = {}  # names of folders that stay, by their `names.folded` form
        self.folder_numbers: dict[str, int] = {}  # of folders that were numbered before the first export
        self.shifts: dict[str, int] = {}  # original patient -> days by which kept dates move
        self._names_there: tuple | None = None  # see `clean_copies.names_there`
        self._copied: dict[Path, tuple] = {}  # see `clean_copies._write_all`
        self.labels: Labels | None = None  # None: nobody wants any
        self._suggested: dict[int, tuple[tuple, list[Suggestion]]] = {}  # see `suggested`
        self._shown: tuple[int, Reel] | None = None
        self._unseen: set[int] = set()  # numbers of the files that could not be opened as a whole the last time
        self._decisions: Ledger | None = None
        self._unwritten: set[int] = set()  # numbers of the files about which something is not saved yet
        self._latest = 0.0  # when the newest decision was made
        self.unsaved = False  # decisions that last only as long as the program
        self._only_mine: set[Path] = set()  # private folders of this session that no group can open yet

    def arrived(self, result: Item | Finding) -> None:
        """One more file is open, or cannot be used."""
        with self.lock:
            self.to_come -= 1
            if isinstance(result, Finding):
                self.problems.append(result)
            else:
                result._at = len(self.items)
                self.items.append(result)
                self._announce(result)
            self._arrival.notify_all()

    def searched(self, item: Item, text: dict[Box, list[int]], dark: list[Box], notes: Iterable[str]) -> None:
        """The search for text in a file is over. `dark`: text that is invisible on a screen.

        By then, the file may already be approved. The approval stays valid: all text becomes black, so less of the
        picture stays than was seen, never more.
        """
        with self.lock:
            item.text, item.dark_text, item.search = text, dark, SEARCHED
            item._notes += notes
            self._announce(item)

    def not_searched(self, item: Item) -> None:
        """The search for text in a file has failed, so it cannot be approved."""
        with self.lock:
            item.search = FAILED
            item._notes.append(NOT_SEARCHED)
            self._announce(item)

    def complete(self, problems: Iterable[Finding], notes: Iterable[str]) -> None:
        """All files are here, and all are searched. What there is to say about the folder as a whole."""
        for folder in tuple(self._only_mine):  # without the lock: this looks at every file once more
            self._share(folder)
        clean_copies.remember_patients(self)  # the same
        with self.lock:
            self.to_come, self.is_complete = 0, True
            self.problems += problems
            self.notes += notes
            if not self._found_before.keys() <= {item._digest for item in self.items}:  # some of the files are gone
                self._found_goes_on, self._new_found = False, [item for item in self.items if item._found]
            self._found_before = {}
            self._save_decisions()  # with what was found
            self._arrival.notify_all()

    def wait_for_a_file(self) -> bool:
        """Wait until the first file is open. False if there is none that can be used, or after `stop`."""
        with self.lock:
            self._arrival.wait_for(lambda: self.items or not self.to_come or self.stopped)
            return bool(self.items)

    def stop(self) -> None:
        """Open no more files. What was decided stays saved, and what was found, so that it is not searched again."""
        with self.lock:
            self.stopped = True
            if self._decisions and (self.unsaved or not self.is_complete or self._decisions.has_changes()):
                self._save_decisions(whole=True)  # the last chance
            if self.labels:
                self.labels.finish()
            self._arrival.notify_all()

    def _announce(self, item: Item) -> None:
        # A file has arrived, or its search has ended: its decision is brought up to date, and `news` tells the page
        if item._at is None:  # its text was found before it is here
            return
        self._apply_saved_decision(item)
        if item.is_settled:
            item.kept_text = frozenset(item.kept_text & item.text.keys())
        self._check_approval(item)
        if item.status != TO_REVIEW:  # the text that was found belongs to what is saved about an approval
            self._unwritten.add(item._at)
        if item._found and not item._found_is_saved:
            self._new_found.append(item)
        self.news.append(item._at)

    def _check_approval(self, item: Item) -> None:
        # An approval of an earlier session, of another program, or from before the search for text was over
        if item.status != APPROVED:
            return
        if _why_not_approvable(item) or item.is_settled and item.shows_more():
            self._decide([item._at], TO_REVIEW)
        elif item.is_settled:
            item._was_black = packed(item.black_text())

    @_one_at_a_time
    def __repr__(self) -> str:
        states = Counter(item.status for item in self.items)
        lines = [
            f"{counted(len(self.items), 'file')}: "
            + ", ".join(f"{states[state]} {state}" for state in (TO_REVIEW, APPROVED, SKIPPED))
        ]
        if self.problems:
            lines += [
                f"{counted(len(self.problems), 'file')} cannot be processed:",
                *(f"  {problem}" for problem in self.problems),
            ]
        return "\n".join(lines + self.notes)

    @_one_at_a_time
    def approve(self, *files: int) -> None:
        """A person has reviewed the file, or several at once, and found no identifiers in the retained region.

        They do not have to wait for the search for text: what it still finds becomes black, so less stays than they
        have seen, never more.
        """
        for item in (self.items[i] for i in files):  # all of them first, so that nothing is half done
            if why_not := _why_not_approvable(item):
                raise DataError(why_not)
        for item in (self.items[i] for i in files):
            if item.search == SEARCHING:  # text that was kept in an earlier session is not marked on the page yet
                item.kept_text = frozenset()
            item._was_black = packed(item.black_text())
        self._decide(files, APPROVED)
        self._save_decisions()

    @_one_at_a_time
    def skip(self, i: int) -> None:
        """Leave the file out of the export."""
        self._decide([i], SKIPPED)
        self._save_decisions()

    @_one_at_a_time
    def take_back(self) -> list[int]:
        """Take back the newest decision. Returns the numbers of its files: several if they were approved at once."""
        decided = {i: item._decided for i, item in enumerate(self.items) if item.status != TO_REVIEW}
        last = max(decided.values(), default=0)
        newest = [i for i, when in decided.items() if when == last]
        if newest:
            self._decide(newest, TO_REVIEW)
            self._save_decisions()
        return newest

    @_one_at_a_time
    def set_corners(self, i: int, corners: Corners) -> None:
        """Change the area to keep. `corners`: upper_left, upper_right, lower_left, lower_right -> (x, y) in pixels.

        Upright sides give a rectangle, sides that meet above the picture a fan. The approval is withdrawn. A fan that
        the scanner has cut off has the corners of the window as well, see `image_area.WINDOW`.
        """
        points = {name: tuple(float(value) for value in corners[name]) for name in names_in(corners)}
        if not np.isfinite(list(points.values())).all():
            raise DataError("Every corner requires two numbers, x and y.")
        self._change(i, corners=points, undecided=False)

    @_one_at_a_time
    def set_shape(self, i: int, shape: str) -> None:
        """Keep one of the two kinds of FANS, a rectangle around the present area, or the whole image.

        The last fan comes back: the one that was found, or as a person has corrected it. The approval is withdrawn,
        unless the shape stays the same. If a fan is cut off, choosing it again gives the whole fan.
        """
        item = self.items[i]
        if shape == item.area_shape:
            if shape in FANS and is_cut_off(item.corners):
                self.set_corners(i, without_window(item.corners))
            return
        if shape == WHOLE:
            self.keep_whole_image(i)
            return
        second = {SECOND: item.corners[SECOND]} if item.has_two else {}
        if shape in FANS and (fan := item.corners if item.area_shape in FANS else item._fan):
            if (fan["upper_left"] == fan["upper_right"]) != (shape == POINTED):
                fan = with_tip(fan) if shape == POINTED else with_wide_top(fan)
            self.set_corners(i, {name: point for name, point in fan.items() if name != SECOND} | second)
            return
        left, top, right, bottom = _bounds_of(item)
        across, down = second.get(SECOND, (0, 0))  # the box is around both pictures, and the corners are of the first
        box = max(left, left - across), max(top, top - down), min(right, right - across), min(bottom, bottom - down)
        self.set_corners(i, _shape_in(box, shape) | second)

    def set_layout(self, i: int, upside_down: bool, two: bool) -> None:
        """Say how the picture lies on the screen: with the probe at the lower end, or twice beside each other.

        The network looks again for the best area of this kind. If it finds none, the present area is turned over or
        divided, for a person to correct. The approval is withdrawn.
        """
        with self.lock:
            item = self.items[i]
            if (upside_down, two) == (item.upside_down, item.has_two):
                return
            decided = item._decided
        # Without the lock, because the network takes a while, and files that arrive must not wait for it
        found = in_layout(small := brightest_of(item._glance), upside_down, two) if item._glance else None
        with self.lock:
            if item._decided != decided:  # something newer was chosen meanwhile
                return
            if found:
                self.set_corners(i, resized(found, small.shape, item.shape))
            else:
                self._turn_or_divide(i, upside_down, two)

    def _turn_or_divide(self, i: int, upside_down: bool, two: bool) -> None:
        item = self.items[i]
        left, top, right, bottom = _bounds_of(item)
        shape = item.area_shape if item.area_shape in (*FANS, RECTANGLE) else RECTANGLE
        corners = {name: point for name, point in (item.corners or {}).items() if name != SECOND}
        if two and not item.has_two:
            middle = (left + right) / 2
            corners = _shape_in((left, top, middle - 1, bottom), shape) | {SECOND: (middle - left, 0)}
        elif item.has_two and two:
            corners[SECOND] = item.corners[SECOND]
        elif not corners:
            corners = _shape_in((left, top, right, bottom), FAN)
        if upside_down and shape == RECTANGLE:
            corners |= _shape_in((left, top, corners["lower_right"][0], bottom), FAN)
        if upside_down != is_upside_down(corners):
            corners = turned_over(corners, (top + bottom) / 2)
        self.set_corners(i, corners)

    @_one_at_a_time
    def keep_whole_image(self, i: int) -> None:
        """Remove nothing, for pictures that are already cropped. The approval is withdrawn."""
        self._change(i, corners=None, undecided=False)

    @_one_at_a_time
    def keep_text(self, i: int, boxes: Iterable[Box], keep: bool = True) -> None:
        """Keep the text in these boxes of `Item.text`, or make it black again, in all frames.

        Without this, all recognized text becomes black. The approval is withdrawn.
        """
        item, boxes = self.items[i], frozenset(boxes)
        if not boxes <= item.text.keys():
            raise DataError("No text was detected at this position.")
        self._change(i, kept_text=item.kept_text | boxes if keep else item.kept_text - boxes)

    @_one_at_a_time
    def black_out(self, i: int, box: Iterable[float], black: bool = True) -> None:
        """Draw a black box over a file, for what the search for text has missed, or take one away.

        `box`: left, top, right, bottom in pixels. Every pixel that it touches becomes black in all frames, also if
        nobody searches for text. The approval is withdrawn.
        """
        item, edges = self.items[i], [*box]
        if len(edges) != 4 or not np.isfinite(edges).all():
            raise DataError("A box requires four numbers: left, top, right and bottom.")
        (left, right), (top, bottom) = sorted(edges[::2]), sorted(edges[1::2])
        height, width = item.shape
        drawn = max(0, floor(left)), max(0, floor(top)), min(width, ceil(right)), min(height, ceil(bottom))
        if drawn[0] >= drawn[2] or drawn[1] >= drawn[3]:
            raise DataError("The box is outside the image. Draw it over the image.")
        if not black and drawn not in item.black_boxes:
            raise DataError("There is no black box at this position.")
        self._change(i, black_boxes=item.black_boxes | {drawn} if black else item.black_boxes - {drawn})

    @_one_at_a_time
    def remember_decisions(self, anew: bool = False) -> int:
        """From now on, save every decision in the private folder, and take over the saved ones of unchanged files, also
        of those that were renamed or moved inside the folder.

        `anew`: take over none, so that every file is reviewed again. The earlier decisions stay in a file of their own
        (SET_ASIDE_FILE), and the new names of patients and files stay the same. Returns how many files have a decision.
        """
        decisions = Ledger(self.folder / PRIVATE_FOLDER / DECISIONS_FILE)
        if anew:
            self._began_anew = time.time()  # another tab may still write older ones
            try:
                before = _read_decisions(decisions)
                if any(map(_was_decided, before.values())):  # not twice in a row
                    decisions.write(json.dumps(before))
                    os.replace(decisions.path, decisions.path.with_name(SET_ASIDE_FILE))
            except OSError as error:
                raise DataError(
                    "The earlier decisions could not be set aside. Close other programs that use the folder "
                    f"{PRIVATE_FOLDER}, and check that you may write to it."
                ) from error
        self._decisions = decisions  # not before: `stop` would save over them
        self._save_decisions()
        if self.labels:
            self.labels.remember(decisions.path.parent)
        return sum(item.status != TO_REVIEW for item in self.items)

    @_one_at_a_time
    def read_decisions(self) -> None:
        """Take over what was decided in another tab or program since."""
        if self._decisions is None or self._decisions.is_as_left():
            return
        try:
            saved = _read_decisions(self._decisions)
        except OSError as error:
            raise DataError(
                "The saved decisions could not be read. Close other programs that use the folder "
                f"{PRIVATE_FOLDER}, and check that you have access to it."
            ) from error
        self._saved = {name: each for name, each in saved.items() if _decided_at(_newest(each)) > self._began_anew}
        self._by_content = {str(each.get("sha256")): name for name, each in self._saved.items() if _was_decided(each)}
        for item in self.items:
            self._apply_saved_decision(item)

    def _apply_saved_decision(self, item: Item) -> None:
        # The saved decision about a file, if it is newer and the file is still the same
        old = self._saved.get(self._called(item))
        if isinstance(old, dict):
            lost, before = {*map(str, old.get("withdrawn", ()))}, str(old.get("sha256"))
            if before != item._digest:  # another file had its place
                status, _ = _status_under((item.keeps_outside, item.keeps_text), _by_setting(old))
                lost = lost - {before} if status == APPROVED else lost | {before}
            item._withdrawn = sorted(lost - {item._digest})
        if not isinstance(old, dict) or old.get("sha256") != item._digest:
            old = self._decision_before_a_move(item)
        if not isinstance(old, dict) or old.get("sha256") != item._digest:
            return
        now, known = (item.keeps_outside, item.keeps_text), _by_setting(old, self._began_anew)
        for setting, each in known.items():
            if setting != now and _decided_at(each) >= _decided_at(item._elsewhere.get(setting, {"decided": 0})):
                item._elsewhere[setting] = each
        status, decided = _status_under(now, known)
        if not status or decided <= item._decided:
            return
        # Without a decision under this setting, the corners come from one that kept the area around the scan as well,
        # or did not, and the text that stays from one that searched for text as well
        latest = sorted(known, key=lambda setting: (setting == now, _decided_at(known[setting])), reverse=True)
        border = next((known[setting] for setting in latest if setting[0] == now[0]), None)
        words = next((known[setting] for setting in latest if setting[1] == now[1]), None)
        try:
            corners, undecided, kept_text = item.corners, item.undecided, item.kept_text
            if border:
                corners, undecided = corners_from(border["corners"]), bool(border["undecided"])
            if words:
                # None: saved by an earlier version, before it was known which text there is
                kept_text = frozenset(map(tuple, words["kept_text"] or ()))
            if item.is_settled:  # otherwise it is not known yet which text there is
                kept_text = frozenset(kept_text & item.text.keys())
            # The boxes that a person drew count under every setting, as they are now: what they cover is in the image.
            # An approval from before one was taken away does not cover what was below it, see `_check_approval`
            newest = max(known.values(), key=_decided_at)
            black_boxes = frozenset(tuple(map(int, box)) for box in newest.get("black_boxes", ()))
            height, width = item.shape
            if not all(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height for x0, y0, x1, y1 in black_boxes):
                raise ValueError("not a box")
            was_black = known[latest[0]].get("was_black", "")
            unpacked(was_black, item.shape)  # an error if it is damaged
            item.undecided, item.kept_text, item.black_boxes = undecided, kept_text, black_boxes
        except (KeyError, TypeError, ValueError, zlib.error):
            return
        if status == APPROVED and not was_black:
            status = TO_REVIEW  # an early version did not save what was black: more could stay than was seen
        item.corners, item.status, item._decided, item._was_black = corners, status, decided, was_black
        self._latest = max(self._latest, decided)
        self._check_approval(item)

    def _decision_before_a_move(self, item: Item) -> dict | None:
        # The one about a file with the same content that is no longer at its place. A copy of a file that is still
        # there is a file of its own: it can stand for another patient
        name = self._by_content.get(item._digest)
        return self._saved[name] if name is not None and not os.path.lexists(self.folder / name) else None

    def _called(self, item: Item) -> str:
        # Kept, because pathlib needs 40 µs for each name
        if (name := self._names.get(item.source)) is None:
            name = self._names[item.source] = item.source.relative_to(self.folder).as_posix()
        return name

    @_one_at_a_time
    def label(self, i: int, group: str, label: str, on: bool = True, also: bool = False) -> None:
        """Give a file a label of the list, or take it away, also one that is only suggested. This does not touch its
        approval: the picture that a person has approved stays the same. See `labels.Labels.choose`."""
        if on is True and (reason := self._names_someone(group, label)):  # the list was made without knowing the folder
            raise DataError(reason)
        self.labels.choose(self.items[i]._digest, group, label, on, also)

    @_one_at_a_time
    def new_label(self, group: str, label: str, sure: bool = False) -> tuple[str, str]:
        """Add a label to the list, see `labels.Labels.add`. It must not name a patient of this folder.

        A word such as Smith can also stand in the name of a file. So can Pneumonia, so then a person decides: without
        `sure`, this raises `MayBeAName`."""
        self.labels.known = self._people()
        if not sure and not any(why_not(text, self.labels.known) for text in (group, label)):
            others = self._words_around()
            if any(may_name_someone(text, others) for text in (group, label) if not is_standard(text)):
                raise MayBeAName(MAY_BE_A_NAME)
        return self.labels.add(group, label)

    def _people(self) -> set[str]:
        """Names and numbers of the patients of this folder."""
        # Without the word for where the patient was found, see `Item._patient`: File is no name
        found_in = re.compile("^(DICOM patient (ID|name)|listed|named|file [0-9a-f]*$) ?")
        arrived, self._met = self.items[self._met :], len(self.items)
        new = {f"{item._person} {item._people[0]} {found_in.sub('', item._patient)}" for item in arrived}
        if not new <= self._patients:
            self._patients |= new
            self._verdicts.clear()
        return self._patients

    def _words_around(self) -> set[str]:
        """What may be a name: the words in the paths of the files that are not known as harmless, and everybody in the
        headers who is no patient, such as doctors."""
        names = [self.folder.name, *(self._called(item).removesuffix(item.source.suffix) for item in self.items)]
        words = {word for name in names for word in re.findall(r"[^\W\d_]+", name)}
        return {word for word in words if not is_harmless(word) and not is_standard(word)} | {
            item._people[1] for item in self.items
        }

    def _names_someone(self, group: str, label: str) -> str:
        # A word of the lists of this program names nobody, also if a patient is called Long or Rest. The answer is kept
        # until another patient arrives: many files have the same label, and there can be very many patients
        people = self._people()
        if (group, label) not in self._verdicts:
            reasons = (why_not(each, people) for each in (group, label) if not is_standard(each))
            self._verdicts[group, label] = next(filter(None, reasons), "")
        return self._verdicts[group, label]

    @_one_at_a_time
    def use_labels(self, groups: Groups | None) -> None:
        """Label the files with this list from now on, or not at all. What was chosen already stays."""
        before, self.labels = self.labels, None
        self._suggested.clear()
        if groups is not None:
            self.labels = Labels({group: [*labels] for group, labels in groups.items()})
            if before:
                self.labels.chosen, self.labels._when = before.chosen, before._when
                self.labels.declined = before.declined
            if self._decisions:
                self.labels.remember(self._decisions.path.parent)

    def labels_of(self, i: int) -> Groups:
        """The labels that a person has given to a file."""
        return self.labels.of(self.items[i]._digest) if self.labels else {}

    @_one_at_a_time
    def suggested(self, i: int) -> list[Suggestion]:
        """The labels of the list that seem to be typed on the image. The text can be misread, or be that of the image
        before, so they count only once a person has approved the file with them, see `accept`. What a person took away
        is not suggested again, and a second zone not beside the one that they chose."""
        item = self.items[i]
        if not self.labels or not item._read:
            return []
        group_of = {}
        for group, labels in self.labels.groups.items():
            for label in labels:
                group_of.setdefault(label, group)
        names = tuple(group_of)
        if self._suggested.get(i, ((),))[0] != names:
            there = {name for found in label_reader.labels_in(item._read, [*names]) for name in found}
            some = [Suggestion(group_of[name], name) for name in names if name in there]
            # Long on the image can be the name of the patient
            self._suggested[i] = names, [each for each in some if not self._names_someone(*each)]
        chosen = self.labels_of(i)

        def is_open(each: Suggestion) -> bool:
            there = chosen.get(each.group)
            if (each.group, each.label) in self.labels.declined.get(item._digest, ()):
                return False
            return not there or not takes_one(each.group) and each.label not in there and UNCLEAR not in there

        return [*filter(is_open, self._suggested[i][1])]

    @_one_at_a_time
    def accept(self, i: int, shown: Iterable[tuple[str, str]]) -> None:
        """Give a file those of its suggested labels that a person saw (group and label) when they approved it."""
        for each in set(self.suggested(i)) & {Suggestion(*each) for each in shown}:
            self.label(i, *each, also=True)

    def _refuse_names_as_labels(self) -> None:
        """A label can have been added before the file of a patient with that name was opened."""
        for i, item in enumerate(self.items):
            if item.status == APPROVED and self.labels:
                for group, labels in self.labels_of(i).items():
                    if any(self._names_someone(group, label) for label in labels):
                        raise DataError(
                            f"A label of file {item.number} could identify a patient: it holds a name, a date or a "
                            "long number. Remove it from that file, and save again."
                        )

    @_one_at_a_time
    def scanners_to_keep(self, options: Iterable[str]) -> list[str]:
        """Maker and model of the scanners of the approved files, as an export with these `options` keeps them."""
        approved, options = [item for item in self.items if item.status == APPROVED], set(options)
        names = {
            " ".join(name for keyword, name in item.scanner.items() if OPTION_OF[keyword] in options)
            for item in approved
        }
        return sorted(names - {""})

    def frames(self, i: int) -> np.ndarray:
        """The original pictures, uint8 (T, H, W) or RGB (T, H, W, 3)."""
        return self.show(i, again=True).frames()

    def show(self, i: int, again: bool = False) -> Reel:
        """The same without waiting for them: they come one after the other. `again`: try once more if that failed."""
        self.now = self.items[i].number
        if self._shown is None or self._shown[0] != i or again and self._shown[1].has_failed:
            self.forget_frames()  # before the next one is opened, to save memory
            self._unseen.add(i)  # unless the next line goes well
            self._shown = i, Reel(self.items[i])
            self._unseen.discard(i)
        return self._shown[1]

    def small_video(self, i: int, fps: float) -> tuple[list[bytes], float]:
        """See `item.small_video`. Leaves the open file as it is, and needs no `lock`."""
        return small_video(_frames_of(self.items[i]), fps)

    def could_not_be_seen(self, i: int) -> bool:
        """Whether not all frames of the file could be opened when it was on the screen last."""
        return i in self._unseen or self._shown is not None and self._shown[0] == i and self._shown[1].has_failed

    def forget_frames(self) -> None:
        """Free the pictures held in memory."""
        if self._shown:
            if self._shown[1].has_failed:
                self._unseen.add(self._shown[0])
            self._shown[1].close()
        self._shown = None

    def export(
        self,
        out_dir: str | Path | None = None,
        keys_dir: str | Path | None = None,
        progress: Callable[[int, int], None] | None = None,
        options: Iterable[str] = STANDARD,
        folders: str = RENAMED,
    ) -> Summary:
        """Write clean copies of the approved files. Afterwards, the clean folder holds no other copy of these files.

        Copies from an earlier export go if their file is no longer approved, has another area or gets another name.
        The others stay until the new ones are there: if the disk is full, or an original cannot be read, none is lost.
        DICOM stays DICOM, photos become PNG and videos AVI, all at their original size. `patients.csv` says which files
        belong to the same patient, `fans.csv` where the beams of each file start and end, `regions.csv` which part of
        it is ultrasound image, and `labels.csv` which labels a person gave them. The private table of old names keeps
        the new names the same in later exports.

        `out_dir`: by default the folder clean_files next to the originals, or the one used for them before. `keys_dir`:
        by default the folder PRIVATE_do_not_share inside the originals. `progress(done, total)` is called after each
        file. `options`: names of the `dicom_header.OPTIONS` that stay in DICOM files, and
        `dicom_header.LOSSLESS` to keep their pixels exactly, instead of JPEG with quality 95. `fields_report.csv` in
        the clean folder lists what the new files hold.

        `folders`: one of `output_folders.LAYOUTS`. RENAMED keeps the folders inside folders and gives them new names,
        except `kept_folders`. ORIGINAL keeps the names of all folders and files, which may name patients, so the output
        folder has to say so with `output_folders.MARK` in its name. BY_PATIENT makes one folder for each patient, with
        the new name of the patient. ONE_FOLDER makes none.

        An output folder that holds copies from another input folder is one study with it: patients who are known by an
        ID keep the new name and the shift of the dates that they got there, see `known_patients.py`.
        """
        if not self.is_complete:
            raise DataError(
                "Some files are still being opened, and the assignment of patients depends on them. Wait until all "
                "files are loaded."
            )
        self._refuse_names_as_labels()
        if self.unsaved:
            self._save_decisions()
        return clean_copies.export(self, out_dir, keys_dir, folders, progress, frozenset(options))

    def _decide(self, files: Iterable[int], status: str) -> None:
        # Later than all decisions before, also if the clock of the computer is coarse or was set back: the newest one
        # counts, and what was decided at once has the same time
        self._latest = max(time.time(), float(np.nextafter(self._latest, np.inf)))
        for i in files:
            self.items[i].status, self.items[i]._decided = status, self._latest
            self._unwritten.add(i)

    def _change(self, i: int, **values: object) -> None:
        item = self.items[i]
        if item.area_shape in FANS:
            item._fan = item.corners  # comes back after another shape, also if a person has corrected it
        for name, value in values.items():
            setattr(item, name, value)
        self._decide([i], TO_REVIEW)
        self._save_decisions()

    @_one_at_a_time
    def _save_decisions(self, whole: bool = False) -> None:
        """Save what was decided since the last time, or with `whole` everything anew.

        With every decision, only what it changes is written: the user should not wait, even with 20,000 files.
        """
        if self._decisions is None:
            return
        private = self._decisions.path.parent
        try:
            self.make_private(private)
            with locked(private / DECISIONS_LOCK, patience=2) as is_mine:
                if not is_mine:  # what the other program is writing would be lost. The next save has all of it
                    self.unsaved = True
                    return
                if not self._decisions.is_as_left():  # another tab has decided since
                    self.read_decisions()
                    whole = True
                if whole:
                    self._write_decisions()
                elif self._unwritten:
                    self._decisions.add("{" + ", ".join(self._entry(self.items[i]) for i in self._unwritten) + "}")
                self._unwritten.clear()
                self.unsaved = False
                self._write_found()
        except (OSError, DataError):
            self.unsaved = True  # the decisions then last as long as the program runs; the export says so

    def _write_decisions(self) -> None:
        entries = [self._entry(item) for item in self.items]
        # What was decided about files that are not here: not yet, or they are away for now, as on another drive
        here = {self._called(item) for item in self.items}
        if away := {name: each for name, each in self._saved.items() if name not in here and isinstance(each, dict)}:
            contents = {item._digest for item in self.items}  # the others were renamed or moved
            away = {name: each for name, each in away.items() if each.get("sha256") not in contents}
            entries += [json.dumps(away)[1:-1]] * bool(away)
        self._decisions.write("{" + ", ".join(entries) + "}")

    def _entry(self, item: Item) -> str:
        """The decision about a file as JSON text, without the braces around it."""
        values = {
            "sha256": item._digest,
            "status": item.status,
            "corners": item.corners,
            "undecided": item.undecided,
            "kept_text": sorted(item.kept_text),
            "black_boxes": sorted(item.black_boxes),
            "keeps": [item.keeps_outside, item.keeps_text],
            "decided": item._decided,
            "was_black": item._was_black,
            "elsewhere": [_alone(each) for each in item._elsewhere.values()],
            "withdrawn": item._withdrawn,
        }
        return json.dumps({self._called(item): values}, default=float)[1:-1]

    def _write_found(self) -> None:
        waits = not self.is_complete and not self.stopped and time.monotonic() - self._found_saved_at < NOW_AND_THEN
        if not self._new_found or waits:
            return
        found = {item._digest: item._found for item in self._new_found}
        with contextlib.suppress(OSError):  # it only saves time
            (search.remember_more if self._found_goes_on else search.remember)(self._decisions.path.parent, found)
            self._found_goes_on = True
        self._found_saved_at = time.monotonic()
        for item in self._new_found:
            item._found_is_saved = True
        self._new_found.clear()

    @_one_at_a_time
    def make_private(self, folder: Path) -> None:
        """Make the folder for the private files. Accounts without access to the originals have none to these either.

        Only the user can open it at first, and a whole group as soon as all files are here and it can read all of them.
        A folder that was there before keeps its rights.
        """
        if not folder.is_dir():
            with contextlib.suppress(FileExistsError):  # another tab was faster, and decides about its rights
                folder.mkdir(stat.S_IRWXU, parents=True)
                self._only_mine.add(folder)
        if self.is_complete:
            self._share(folder)

    def _share(self, folder: Path) -> None:
        """Open a private folder of this session for the group, if the group can read all originals."""
        with self.lock:
            if folder not in self._only_mine:
                return
            self._only_mine.remove(folder)
        with contextlib.suppress(OSError, DataError):  # some drives know no rights
            still_mine = stat.S_IMODE(folder.stat().st_mode) & 0o777 == stat.S_IRWXU  # nobody has changed it since
            if self.items and still_mine and _is_for_the_group(self.folder, folder):
                folder.chmod(stat.S_IRWXU | self.folder.stat().st_mode & (stat.S_IRWXG | stat.S_ISGID))


class Suggestion(NamedTuple):
    """A label of the list that seems to be on an image."""

    group: str
    label: str


def _is_for_the_group(originals: Path, private: Path) -> bool:
    """Whether the group of the private folder can read all originals, and enter every folder on the way to them that is
    not on the way to the private folder as well."""
    listing, group = look_into(originals), private.stat().st_gid

    def may(path: Path, for_group: int, for_others: int) -> bool:
        facts = path.stat()
        return bool(facts.st_mode & (for_group if facts.st_gid == group else for_others))

    def counts(path: Path) -> bool:
        inside = path.relative_to(originals)
        return not is_hidden(inside) and PRIVATE_FOLDER not in inside.parts

    if any(map(counts, listing.closed)):  # nobody knows what is in there
        return False
    files = [path.resolve() for path in filter(counts, listing.files)]  # a link leads to another folder
    on_the_way = {folder for path in files for folder in path.parents} - {*private.resolve().parents}
    return all(may(path, stat.S_IRGRP, stat.S_IROTH) for path in files) and all(
        may(path, stat.S_IXGRP, stat.S_IXOTH) for path in on_the_way
    )


def _read_decisions(decisions: Ledger) -> dict:
    # Name of the file -> what was decided about it. Empty if there is nothing, or if the file is damaged. Any other
    # error is raised: if a drive or another program gives no access for a moment, the next save must not replace all
    # that was decided
    try:
        saved, later = decisions.read()
    except ValueError:
        return {}
    saved = saved if isinstance(saved, dict) else {}
    for name, each in (pair for change in later for pair in change.items()):
        if name not in saved or _decided_at(_newest(each)) >= _decided_at(_newest(saved[name])):
            saved[name] = each
    return saved


# What the front page leaves in the images: the area around the scan, and text. An approval covers what a person has
# seen, so each setting has its own, and all of them are kept: whoever tries another setting loses no work
Setting = tuple[bool, bool]
SETTINGS: tuple[Setting, ...] = ((False, False), (True, False), (False, True))  # something has to be removed


def _by_setting(saved: object, since: float = 0.0) -> dict[Setting, dict]:
    """The decisions about a file that were saved, by the setting under which they were made. Only those after `since`,
    see `Session.remember_decisions`."""
    found: dict[Setting, dict] = {}
    if not isinstance(saved, dict):
        return found
    more = saved.get("elsewhere", [])
    for each in [saved, *(more if isinstance(more, list) else [])]:
        if not isinstance(each, dict) or each.get("status") not in (TO_REVIEW, APPROVED, SKIPPED):
            continue
        keeps = each.get("keeps", [False, False])
        if isinstance(keeps, list) and len(keeps) == 2 and _decided_at(each) > since:
            found.setdefault((bool(keeps[0]), bool(keeps[1])), _alone(each))
    return found


def _alone(saved: dict) -> dict:
    return {name: value for name, value in saved.items() if name not in ("sha256", "elsewhere")}


def _newest(saved: object) -> object:
    return max(_by_setting(saved).values(), key=_decided_at, default=saved)


def _status_under(now: Setting, known: dict[Setting, dict]) -> tuple[str, float]:
    """What the decisions about a file mean under one setting, and when that was decided. "" without any.

    An approval counts only under the setting it was made with. A file that was left out is left out under all of them,
    until a person takes that back: the reason can be the scan itself.
    """
    if not known:
        return "", 0.0
    latest = max(known.values(), key=_decided_at)
    mine = known.get(now, {"status": TO_REVIEW, "decided": 0})
    if SKIPPED in (latest["status"], mine["status"]) and _decided_at(latest) > _decided_at(mine):
        return SKIPPED if latest["status"] == SKIPPED else TO_REVIEW, _decided_at(latest)
    return mine["status"], _decided_at(mine if now in known else latest)


def _was_decided(saved: object) -> bool:
    return any(each["status"] in (APPROVED, SKIPPED) for each in _by_setting(saved).values())


def _decided_at(saved: object) -> float:
    try:
        return float(saved.get("decided", 1))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def reviewed_before(folder: Path, names: Iterable[str]) -> dict[Setting, dict[str, int]]:
    """What an earlier review of a folder has left behind, for each setting: how many of the files `names` (relative to
    it, with /) are approved, skipped, and to review, and how many of the last are approved under another setting. By
    their names alone, because reading all files would take long: when they are opened, a file that has changed counts
    as new, and one that was renamed keeps its decision."""
    saved = {}
    with contextlib.suppress(OSError):
        saved = _read_decisions(Ledger(folder / PRIVATE_FOLDER / DECISIONS_FILE))
    of_each, counts = [_by_setting(saved.get(name)) for name in names], {}
    for setting in SETTINGS:
        states = [_status_under(setting, known)[0] for known in of_each]
        approved, skipped = states.count(APPROVED), states.count(SKIPPED)
        elsewhere = sum(
            status == TO_REVIEW and any(each["status"] == APPROVED for each in known.values())
            for status, known in zip(states, of_each)
        )
        left = len(of_each) - approved - skipped
        counts[setting] = {"approved": approved, "skipped": skipped, "left": left, "elsewhere": elsewhere}
    return counts


def _why_not_approvable(item: Item) -> str:
    """Why a file cannot be approved as it is, or "". The same rule for a new approval and for one that is checked again
    after the search for text or in a later session."""
    if item.undecided:
        return "Choose the retained region first."
    if item.search == FAILED:
        return NOT_SEARCHED
    if not item.keep.any():
        return "The retained region is empty. Adjust it, or skip the file."
    return ""


def _bounds_of(item: Item) -> tuple[float, float, float, float]:
    """The first and the last column and row of the present area, as (left, top, right, bottom)."""
    area = item.area
    rows, columns = (np.flatnonzero(area.any(axis)) for axis in (1, 0))
    if not len(rows):
        rows, columns = np.arange(item.shape[0]), np.arange(item.shape[1])
    return columns[0], rows[0], columns[-1], rows[-1]


def _shape_in(box: tuple[float, float, float, float], shape: str) -> Corners:
    """A rectangle, or a fan to start from."""
    left, top, right, bottom = box
    corners = rectangle_corners(left, top, right, bottom)
    if shape in FANS:
        inward = (0.5 if shape == POINTED else 0.4) * (right - left)
        corners |= {"upper_left": (left + inward, top), "upper_right": (right - inward, top)}
    return corners


def _frames_of(item: Item) -> np.ndarray:
    """The pictures of a file: those that are open for the search, or read once more."""
    if (frames := item._open()) is not None:
        return frames
    with quiet, unchanged(item.source, item.kind, item._digest, waits=False) as picture:
        return picture.frames
