"""People who click at random while files are still opened and searched: what is approved is what was on the screen, and
what is written is what was approved.

A longer run, from the main folder: `python tests/test_random_review.py FIRST_SEED LAST_SEED FILES STEPS`
"""

import faulthandler
import multiprocessing
import random
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

import synthetic
from ultrasound_deidentification import deidentify, files, text_search
from ultrasound_deidentification import session as sessions
from ultrasound_deidentification._slicer.image_area import CORNERS, rectangle_corners
from ultrasound_deidentification.app import last_search
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.deidentify import APPROVED, SKIPPED, TO_REVIEW, load_files, load_in_background
from ultrasound_deidentification.files import DataError, read_pixels
from ultrasound_deidentification.item import FAILED, SHAPES

PATIENCE = 60  # seconds
HEIGHT, WIDTH = 90, 120
TEXT = (20, 12, 60, 24), (70, 50, 100, 60)  # where the pictures have some
UNCLEAR, NOT_SEARCHABLE = 250, 251  # the first pixel of a picture without a region, and of one whose search fails
OURS = "ultrasound_deidentification", "text", "ThreadPoolExecutor"  # names of threads


def make_scans(folder: Path, n: int, rng: random.Random) -> Path:
    """Small pictures and videos. Every fifth has no region that is found, every seventh cannot be searched for text."""
    folder.mkdir()
    for number in range(n):
        frames = np.random.default_rng(number).integers(60, 200, (rng.choice([1, 1, 4, 17]), HEIGHT, WIDTH), np.uint8)
        frames[:, 0, 0] = UNCLEAR if number % 5 == 4 else NOT_SEARCHABLE if number % 7 == 6 else 60
        if len(frames) == 1:
            cv2.imwrite(str(folder / f"{number:03}.png"), frames[0])
        else:
            patient = str(number % 3)
            synthetic.write_dicom(folder / f"{number:03}.dcm", frames, f"A{patient}", patient, "19500201", "F")
    (folder / "damaged.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(50))
    return folder


def replace_the_networks(monkeypatch: pytest.MonkeyPatch, rng: random.Random) -> list:
    """Their answers are known, and take a random time. Returns a list that gets an entry with every search for text.
    Now and then, a file on the screen breaks off."""
    searches, really = [], files._dicom_frames

    def frames(*asked):
        for frame in really(*asked):
            if threading.current_thread().name.endswith("reel") and rng.random() < 0.02:
                raise MemoryError
            yield frame

    def in_part(part, marked):
        searches.append(1)
        time.sleep(rng.random() / 50)
        if part[0, 0, 0].max() == NOT_SEARCHABLE:
            raise RuntimeError("Testcase Anna")
        for x0, y0, x1, y1 in TEXT:
            marked[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] = True
        return list(TEXT)

    def region(picture):
        time.sleep(rng.random() / 100)
        return None if picture[0, 0] == UNCLEAR else rectangle_corners(10, 8, 110, 80)

    def look_again(*_):
        time.sleep(rng.random() / 50)
        return rng.choice([None, rectangle_corners(15, 8, 100, 70)])

    def check(folder, report, search_text):
        assert search_text or not searches
        for n in range(500):
            report(n, 500)
            time.sleep(0.01)
        return []

    monkeypatch.setattr(files, "_dicom_frames", frames)
    monkeypatch.setattr(text_search, "_in_part", in_part)
    monkeypatch.setattr(deidentify.find_area, "by_network", region)
    monkeypatch.setattr(deidentify.find_area, "by_both", lambda *_: (None, False))
    monkeypatch.setattr(sessions, "in_layout", look_again)
    monkeypatch.setattr(last_search, "find_patient_details", check)
    return searches


class Review:
    """A page, the people who click in it, and what they have seen and decided."""

    def __init__(self, folder: Path, removes_text: bool = True):
        self.session = load_in_background(folder, remove_text=removes_text)
        self.session.remember_decisions()
        self.page, self.lock = CleanPage(self.session), self.session.lock
        self.decided: dict[int, tuple[str, float]] = {}  # what a person did last to a file, and when it was saved
        self.approved: dict[int, tuple[dict, np.ndarray]] = {}  # what was on the screen then, and which pixels stay
        self.done, self.errors = Counter(), []
        really = self.session._change

        def change(i: int, **values: object) -> None:  # another layout comes some time after it was asked for
            really(i, **values)
            self._decides([i], TO_REVIEW)

        self.session._change = change

    def person(self, rng: random.Random, steps: int) -> None:
        """Clicks `steps` times. What this person sees can be out of date: others click as well."""
        screen = {}
        try:
            for _ in range(steps):
                self._click(rng, screen)
                self.check()
                time.sleep(rng.random() / 200)
        except BaseException as error:  # noqa: BLE001 - told by the thread that waits for this one
            self.errors.append(error)
            raise

    def _click(self, rng: random.Random, screen: dict) -> None:
        page, n = self.page, len(self.session.items)
        if not n:
            return
        i, action = rng.randrange(n), rng.choice(ACTIONS)
        try:
            if action == "open":
                page.open(i)
                self._sees(screen, i, page.facts)
            elif action == "watch":
                page.frame(i, rng.randrange(self.session.items[i].n_frames))
                rng.choice([page.brightest, page.darkest, page.moving, page.glance])(i)
                page.small(i, 0)
                page.news(rng.randrange(n))
                page.before_saving()
            elif action == "look":
                page.look(i, rng.choice(CORNERS), rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT))
            elif action == "move":
                where = rng.choice(CORNERS), rng.uniform(-9, WIDTH), rng.uniform(-9, HEIGHT)
                self._sees(screen, i, lambda i: page.move(i, *where), TO_REVIEW)
            elif action == "shape":
                shape = rng.choice(SHAPES)
                same = self.session.items[i].area_shape == shape
                self._sees(screen, i, lambda i: page.shape(i, shape), None if same else TO_REVIEW)
            elif action == "layout":
                page.layout(i, rng.random() < 0.5, rng.random() < 0.5)
                self._sees(screen, i, page.facts)
            elif action == "text" and i in screen:
                boxes = [list(text["box"]) for text in screen[i][0]["text"]]
                self._sees(screen, i, lambda i: page.text(i, boxes[:1], rng.random() < 0.7), TO_REVIEW)
            elif action == "box":
                boxes = self.session.items[i].black_boxes
                box = [rng.randrange(WIDTH), rng.randrange(HEIGHT), rng.randrange(WIDTH), rng.randrange(HEIGHT)]
                black, box = (False, [*min(boxes)]) if boxes and rng.random() < 0.4 else (True, box)
                self._sees(screen, i, lambda i: page.box(i, box, black), TO_REVIEW)
            elif action == "approve" and screen:
                self._approves(screen, [rng.choice([*screen])])
            elif action == "approve all" and screen:
                self._approves(screen, rng.sample([*screen], min(len(screen), 4)))
            elif action == "skip":
                with self.lock:
                    assert page.skip(i)["status"] == SKIPPED
                    self._decides([i], SKIPPED)
            elif action == "back":
                with self.lock:
                    self._decides(page.back(), TO_REVIEW)
            elif action == "save":
                self._saves()
            self.done[action] += 1
        except DataError as error:
            assert "Testcase" not in str(error)
            self.done[f"{action} refused"] += 1
        except LookupError:  # such as a corner of the whole image
            assert action in ("look", "move")

    def _sees(self, screen: dict, i: int, ask, status: str | None = None) -> None:
        with self.lock:
            answer = ask(i)
            screen[i] = answer, self.session.items[i].keep
            assert status in (None, answer["status"])

    def _decides(self, files, status: str) -> None:
        for i in files:
            assert self.session.items[i].status == status
            self.decided[i] = status, self.session.items[i]._decided

    def _approves(self, screen: dict, files: list[int]) -> None:
        seen = {
            i: {
                "corners": answer["corners"],
                "stays": [list(text["box"]) for text in answer["text"] if text["stays"]],
                "black": [list(box) for box in answer["boxes"]],
            }
            for i, (answer, _) in screen.items()
            if i in files and answer["shape"]  # without a region, the page offers no approval
        }
        if not (files := [*seen]):
            return
        with self.lock:
            before = [(item.status, item._decided) for item in self.session.items]
            try:
                self.page.approve_all({str(i): each for i, each in seen.items()})
            except DataError:
                assert before == [(item.status, item._decided) for item in self.session.items]  # all of them, or none
                raise
            for i in files:
                self.approved[i] = seen[i], screen[i][1]
            self._decides(files, APPROVED)

    def check(self) -> None:
        """What has to be true at any time."""
        with self.lock:
            for i, (status, when) in self.decided.items():
                item = self.session.items[i]
                if item._decided == when:
                    assert item.status == status
                else:  # nothing but an approval ends by itself
                    assert status == APPROVED and item.status == TO_REVIEW
            for i, item in enumerate(self.session.items):
                if item.status != APPROVED:
                    continue
                assert self.decided[i] == (APPROVED, item._decided)
                seen, stays = self.approved[i]
                assert item.search != FAILED and not item.undecided and item.keep.any()
                assert (item.corners and {name: [*point] for name, point in item.corners.items()}) == seen["corners"]
                assert {*map(list.__str__, map(list, item.text_that_stays()))} <= {*map(str, seen["stays"])}
                assert not (item.keep & ~stays).any()

    def _saves(self) -> None:
        with self.lock:
            answer = self.page.save()
            approved = [i for i, item in enumerate(self.session.items) if item.status == APPROVED]
            out = Path(answer["folder"])
            copies = {path.relative_to(out).as_posix() for kind in ("png", "dcm") for path in out.rglob(f"*.{kind}")}
            assert answer["written"] == len(approved)
            assert copies == {self.session.items[i].new_file for i in approved}
            for i in approved:
                item, stays = self.session.items[i], self.approved[i][1]
                before, after = read_pixels(item.source).frames, read_pixels(out / item.new_file).frames
                assert before.shape[:3] == after.shape[:3]
                if item.kind == "photo":
                    assert np.array_equal(after, np.where(item.keep, before, 0)) and not after[:, ~stays].any()
                else:
                    far = cv2.dilate(stays.astype(np.uint8), np.ones((39, 39), np.uint8)) == 0
                    assert after[:, far].max(initial=0) <= 8
                    assert np.abs(after[:, item.keep].astype(int) - before[:, item.keep]).mean() < 25


ACTIONS = [
    *["open"] * 6,
    *["watch"] * 3,
    "look",
    "move",
    "shape",
    "layout",
    "text",
    "text",
    "box",
    *["approve"] * 5,
    *["approve all"] * 2,
    "skip",
    "back",
    "save",
]


def left_over(before: set) -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread not in before and thread.name.startswith(OURS)]


def review_at_random(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
    n: int,
    steps: int,
    removes_text: bool,
    ends_early: bool,
) -> Counter:
    """Three people click `steps` times each. `ends_early`: the page is closed at some time. Returns what was done."""
    rng, before = random.Random(seed), {*threading.enumerate()}
    searches = replace_the_networks(monkeypatch, rng)
    scans = make_scans(folder / "scans", n, rng)
    review = Review(scans, removes_text)
    session, page = review.session, review.page
    people = [
        threading.Thread(target=review.person, args=(random.Random(f"{seed} {k}"), steps), daemon=True)
        for k in range(3)
    ]
    for each in people:
        each.start()
    if ends_early:
        time.sleep(rng.random() * steps / 60)
        page.close()
    until = time.monotonic() + PATIENCE + steps
    for each in people:
        each.join(max(0, until - time.monotonic()))
        if each.is_alive():
            faulthandler.dump_traceback(all_threads=True)
            raise AssertionError("They wait for each other")
    if review.errors:
        raise review.errors[0]
    if not ends_early:
        with session.lock:
            assert session._arrival.wait_for(lambda: session.is_complete, PATIENCE)
        assert len(session.items) == n and len(session.problems) == 1
    review.check()
    page.close()
    until = time.monotonic() + PATIENCE
    while left := left_over(before):
        if time.monotonic() > until:
            faulthandler.dump_traceback(all_threads=True)
            raise AssertionError(f"Still there after the end: {left}")
        time.sleep(0.01)
    assert not multiprocessing.active_children()
    assert removes_text or not searches

    # The next session finds everything as it was
    session.remember_decisions()
    again = load_files(scans, remove_text=removes_text)
    again.remember_decisions()
    for one, other in zip(session.items, again.items, strict=not ends_early):
        assert (one.status, one.corners, one.kept_text) == (other.status, other.corners, other.kept_text)
        assert one.black_boxes == other.black_boxes
    return review.done


@pytest.mark.parametrize(("removes_text", "ends_early"), [(True, False), (True, True), (False, False)])
def test_random_clicks(removes_text, ends_early, tmp_path, monkeypatch):
    review_at_random(tmp_path, monkeypatch, 1, 12, 50, removes_text, ends_early)


if __name__ == "__main__":
    total = Counter()
    first, last, n_files, n_steps = map(int, sys.argv[1:])
    for seed in range(first, last):
        with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
            try:
                total += review_at_random(Path(folder), patch, seed, n_files, n_steps, seed % 3 != 2, seed % 4 == 3)
            except BaseException:
                print(f"Seed {seed}")
                raise
    print(last - first, "runs:", dict(sorted(total.items())))
