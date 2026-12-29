"""An approval is about the pixels that a person has seen. It ends if more of them would stay than at that time."""

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from test_background import finished
from test_cleaning import photo, picture
from ultrasound_deidentification import deidentify
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.clean_copies import _approved_as
from ultrasound_deidentification.deidentify import APPROVED, TO_REVIEW, load_files, load_in_background
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import FAILED, SEARCHING, Item
from ultrasound_deidentification.search import FOUND_FILE, Found, packed, unpacked
from ultrasound_deidentification.session import DECISIONS_FILE, _black_before
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER


@pytest.fixture
def named(tmp_path) -> Path:
    """A folder with one scan that has a name in the middle of the picture."""
    screen = cv2.putText(picture(), "DOE JANE", (110, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2, cv2.LINE_AA)
    cv2.imwrite(str(photo(tmp_path / "scans" / "a.png")), screen)
    return tmp_path / "scans"


def forget_what_was_found(folder: Path) -> None:
    """As every update of the program does that changes a search."""
    (folder / PRIVATE_FOLDER / FOUND_FILE).unlink()


@pytest.mark.parametrize("later", ["it fails", "it misses the name", "the same"])
def test_an_approval_ends_if_the_text_is_not_found_again(later, named, monkeypatch):
    first = load_files(named)
    first.remember_decisions()
    first.approve(0)
    assert first.items[0].text_inside()
    forget_what_was_found(named)

    def search(frames: np.ndarray, *_: object) -> list:
        if later == "it fails":
            raise MemoryError
        return [[] for _ in frames]

    if later != "the same":
        monkeypatch.setattr(deidentify, "text_in_frames", search)
    again = load_files(named)
    again.remember_decisions()
    assert (again.items[0].search == FAILED) == (later == "it fails")
    assert again.items[0].status == (APPROVED if later == "the same" else TO_REVIEW)


def test_an_approval_that_does_not_say_what_was_black_is_none(named):
    """An early version did not save it. What the search does not find any more would stay without a word."""
    first = load_files(named)
    first.remember_decisions()
    first.approve(0)
    first.stop()
    path = named / PRIVATE_FOLDER / DECISIONS_FILE
    saved = json.loads(path.read_text())
    for decision in saved.values():
        del decision["was_black"]
    path.write_text(json.dumps(saved))
    again = load_files(named)
    again.remember_decisions()
    assert again.items[0].status == TO_REVIEW


def test_text_kept_in_an_earlier_session_is_black_after_an_approval_without_it(named, monkeypatch):
    # While the search runs, the page says that all text it finds becomes black
    first = load_files(named)
    first.remember_decisions()
    first.keep_text(0, first.items[0].text_inside())  # not approved
    forget_what_was_found(named)
    go_on, search = threading.Event(), deidentify.text_in_frames
    monkeypatch.setattr(deidentify, "text_in_frames", lambda *a: go_on.wait(60) and search(*a))
    again = load_in_background(named)
    again.remember_decisions()
    again.wait_for_a_file()
    item = again.items[0]
    assert item.search == SEARCHING
    again.approve(0)
    go_on.set()
    finished(again)
    assert item.status == APPROVED and item.text_inside() and not item.text_that_stays()


def test_an_approval_before_the_text_was_found_ends_as_well_if_it_is_not_found_again(named, monkeypatch):
    go_on, search = threading.Event(), deidentify.text_in_frames
    monkeypatch.setattr(deidentify, "text_in_frames", lambda *a: go_on.wait(60) and search(*a))
    first = load_in_background(named)
    first.remember_decisions()
    first.wait_for_a_file()
    first.approve(0)
    go_on.set()
    assert finished(first).items[0].status == APPROVED and first.items[0].text_inside()
    forget_what_was_found(named)
    monkeypatch.setattr(deidentify, "text_in_frames", lambda frames, *_: [[] for _ in frames])
    again = load_files(named)
    again.remember_decisions()
    assert again.items[0].status == TO_REVIEW


def test_nobody_approves_text_that_another_program_keeps_meanwhile(named):
    photo(named / "b.png", 1)
    here, elsewhere = load_files(named), load_files(named)
    for session in (here, elsewhere):
        session.remember_decisions()
    page, item = CleanPage(here), here.items[0]
    seen = page.open(0)
    elsewhere.keep_text(0, elsewhere.items[0].text_inside())  # not approved
    page.skip(1)  # saves, and so takes over what was decided elsewhere
    with pytest.raises(DataError, match="changed elsewhere"):
        page.approve(0, seen["corners"], [])
    with pytest.raises(DataError, match="changed elsewhere"):
        page.approve_all({"0": {"corners": seen["corners"], "stays": []}})
    assert item.status == TO_REVIEW
    now = page.facts(0)
    page.approve(0, now["corners"], [list(text["box"]) for text in now["text"] if text["stays"]])
    assert item.status == APPROVED and item.text_that_stays()


def test_a_change_to_the_kept_pixels_of_one_file_reaches_no_other(tmp_path):
    """The drawn area is kept for the next question about the same corners, and nobody can write into it."""
    corners = {
        "upper_left": (40.0, 5.0),
        "upper_right": (60.0, 5.0),
        "lower_left": (10.0, 70.0),
        "lower_right": (90.0, 70.0),
    }
    one, other = (
        Item(tmp_path / name, "", "photo", (80, 100), 1, dict(corners), {(45, 30, 55, 40): [0]}) for name in "ab"
    )
    kept = one.keep
    assert not kept[35, 50] and kept[60, 50] and one.area[35, 50]  # the text is black, the area holds it
    kept[:] = False
    assert other.keep[60, 50] and one.keep[60, 50] and other.area[35, 50]
    with pytest.raises(ValueError):
        one.area[:] = False
    other.kept_text = frozenset(other.text)
    assert other.keep[35, 50] and not one.keep[35, 50]


# The marks of the text become black, not the boxes around them


def test_only_the_marks_of_a_text_become_black(tmp_path):
    marked = np.zeros((80, 100), bool)
    marked[31:33, 46:50] = True
    box, unknown = (45, 30, 55, 40), (10, 60, 20, 70)
    item = Item(tmp_path / "a", "", "photo", (80, 100), 1, None, {box: [0], unknown: [0]}, dark_text=[(70, 0, 80, 5)])
    item._found = Found({}, None, packed(marked))
    expected = marked.copy()
    expected[60:70, 10:20] = expected[0:5, 70:80] = True  # whole boxes, where nothing says where their text is
    assert (item.black_text() == expected).all()
    item.kept_text = frozenset([box])
    assert (item.black_text() == (expected & ~marked)).all()
    written = _approved_as(item, frozenset())
    item._found = Found({}, None, packed(~marked))
    assert _approved_as(item, frozenset()) != written  # or an earlier copy, with more of the text, would stay


def test_the_letter_of_the_probe_beside_the_scan_hardly_covers_it(tmp_path):
    marked = np.zeros((80, 100), bool)
    marked[20:40, 42:62] = True  # a letter from 50 to 54 with an edge of 8 pixels
    corners = {"upper_left": (56, 0), "upper_right": (100, 0), "lower_left": (56, 80), "lower_right": (100, 80)}
    item = Item(tmp_path / "a", "", "photo", (80, 100), 1, corners, {(42, 20, 62, 40): [0]})
    item._found = Found({}, None, packed(marked))
    assert item.area[30, 56] and not item.keep[30, 42:58].any() and item.keep[30, 58:].all()
    assert (item.keep == (item.area & ~item.black_text())).all()
    assert not item.kept_with(None)[marked].any()  # with the whole image, all of the edge is black


def test_a_slanted_name_costs_only_itself_and_the_next_session_knows_that(tmp_path):
    layer = Image.new("L", (320, 240))
    ImageDraw.Draw(layer).text((160, 120), "DOE JANE 0815", 255, ImageFont.load_default(18), anchor="mm")
    letters = np.array(layer.rotate(35, Image.Resampling.BICUBIC)) > 100
    cv2.imwrite(str(photo(tmp_path / "scans" / "a.png")), np.where(letters, 255, picture()))
    first = load_files(tmp_path / "scans")
    first.remember_decisions()
    (item,) = first.items
    first.keep_whole_image(0)
    boxes = np.zeros(item.shape, bool)
    for x0, y0, x1, y1 in item.text:
        boxes[y0:y1, x0:x1] = True
    assert not item.keep[letters].any() and (item.keep & boxes).sum() > 0.3 * boxes.sum()
    (again,) = load_files(tmp_path / "scans").items
    assert item._found_is_saved and again._found_is_saved and (again.black_text() == item.black_text()).all()


@pytest.mark.parametrize("damage", ["AAAA", "x", 5])
def test_an_approval_with_damaged_marks_does_not_count(named, damage):
    first = load_files(named)
    first.remember_decisions()
    first.approve(0)
    first.stop()
    saved = named / PRIVATE_FOLDER / DECISIONS_FILE
    saved.write_text(json.dumps({"a.png": json.loads(saved.read_text())["a.png"] | {"was_black": damage}}))
    again = load_files(named)
    assert again.remember_decisions() == 0 and again.items[0].status == TO_REVIEW


def test_text_that_an_earlier_version_saved_as_boxes_is_still_known():
    saved = _black_before([[2, 3, 5, 9]], (12, 10))
    black = unpacked(saved, (12, 10))
    assert black[3:9, 2:5].all() and black.sum() == 18 and _black_before(saved, (12, 10)) == saved
