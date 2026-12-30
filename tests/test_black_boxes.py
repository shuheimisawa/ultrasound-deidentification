"""Black boxes that a person draws over what the search for text has missed."""

import json
import shutil

import cv2
import numpy as np
import pytest

from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.clean_copies import _approved_as
from ultrasound_deidentification.deidentify import APPROVED, TO_REVIEW, load_files
from ultrasound_deidentification.files import DataError, read_pixels

BOX = (480, 380, 540, 420)  # inside the scan of the first file


@pytest.fixture
def scans(raw_scans, tmp_path):
    return shutil.copytree(raw_scans, tmp_path / "scans")


def reviewed(scans, **options):
    session = load_files(scans, **options)
    session.remember_decisions()
    return session


def pixels_of(box, shape):
    inside = np.zeros(shape, bool)
    left, top, right, bottom = box
    inside[top:bottom, left:right] = True
    return inside


@pytest.mark.parametrize("options", [{}, {"remove_text": False}, {"remove_outside": False}])
def test_a_box_is_black_in_every_frame_of_every_kind_of_copy(scans, options):
    session = load_files(scans, **options)
    for i, item in enumerate(session.items):
        if item.undecided:
            session.keep_whole_image(i)
        rows, columns = np.nonzero(item.keep)
        x, y = int(np.median(columns)), int(np.median(rows))
        before = item.keep
        session.black_out(i, box := (x - 30, y - 20, x + 30, y + 20))
        assert (item.keep == (before & ~pixels_of(box, item.shape))).all() and not item.keep[y, x]
        session.approve(i)
    done = session.export()
    kinds = set()
    for item in session.items:
        (left, top, right, bottom), copy = *item.black_boxes, read_pixels(done.out_dir / item.new_file).frames
        original = read_pixels(item.source).frames
        assert len(copy) == item.n_frames and original[:, top:bottom, left:right].any()
        # DICOM and AVI are compressed as JPEG after the box is black, which adds a trace of the pixels around it
        limit = 0 if item.kind == "photo" else 24
        assert copy[:, top:bottom, left:right].max() <= limit
        if item.kind != "video":  # none in the middle, where no block of the JPEG has other pixels
            assert not copy[:, top + 16 : bottom - 16, left + 16 : right - 16].any()
        assert copy[:, bottom + 8 :].any()
        kinds.add(item.kind)
    assert "DICOM" in kinds and len(kinds) > 1


def test_every_pixel_that_a_box_touches_is_black_and_it_ends_with_the_image(scans):
    session = load_files(scans)
    item = session.items[0]
    height, width = item.shape
    session.black_out(0, (30.9, 40.2, 20.1, 50.01))  # drawn from the right to the left
    assert item.black_boxes == {(20, 40, 31, 51)}
    session.black_out(0, (-50, height - 5.5, width + 50, height + 90))
    assert item.black_boxes == {(20, 40, 31, 51), (0, height - 6, width, height)}
    with pytest.raises(DataError, match="outside the image"):
        session.black_out(0, (-50, 10, -20, 40))
    with pytest.raises(DataError, match="outside the image"):
        session.black_out(0, (50, 10, 50, 40))
    for wrong in ((1, 2, 3), (1, 2, 3, np.nan), (1, 2, np.inf, 4)):
        with pytest.raises(DataError, match="four numbers"):
            session.black_out(0, wrong)
    with pytest.raises(DataError, match="no black box"):
        session.black_out(0, (1, 1, 9, 9), False)
    session.black_out(0, (20, 40, 31, 51), False)
    assert item.black_boxes == {(0, height - 6, width, height)}


def test_a_box_is_stronger_than_text_that_a_person_keeps_and_than_another_region(scans):
    session = load_files(scans)
    item = session.items[0]
    item.text[BOX] = [0]
    session.keep_whole_image(0)
    session.keep_text(0, [BOX])
    assert item.keep[pixels_of(BOX, item.shape)].all()
    session.black_out(0, BOX)
    assert not item.keep[pixels_of(BOX, item.shape)].any()
    session.set_shape(0, "Rectangle")
    assert item.black_boxes == {BOX} and not item.keep[pixels_of(BOX, item.shape)].any()


def test_an_image_that_is_all_black_cannot_be_approved(scans):
    session = load_files(scans)
    session.black_out(0, (0, 0, *session.items[0].shape[::-1]))
    with pytest.raises(DataError, match="empty"):
        session.approve(0)


def test_the_boxes_come_back_with_the_next_session(scans):
    session = reviewed(scans)
    session.black_out(0, BOX)
    session.approve(0)
    session.black_out(1, BOX)
    again = reviewed(scans)
    assert [item.black_boxes for item in again.items[:3]] == [{BOX}, {BOX}, frozenset()]
    assert [item.status for item in again.items[:2]] == [APPROVED, TO_REVIEW]
    again.black_out(0, BOX, False)
    session.read_decisions()  # as another tab does
    assert not session.items[0].black_boxes and session.items[0].status == TO_REVIEW


def test_a_box_counts_under_every_setting(scans):
    """Whoever sees a name under one setting has found it for all of them."""
    session = reviewed(scans)
    session.approve(0)
    assert session.items[0].keep[pixels_of(BOX, session.items[0].shape)].any()
    reviewed(scans, remove_text=False).black_out(0, BOX)
    session = reviewed(scans)
    assert session.items[0].black_boxes == {BOX} and session.items[0].status == APPROVED  # less stays than was seen
    session.approve(0)
    other = reviewed(scans, remove_text=False)
    assert other.items[0].black_boxes == {BOX}
    other.black_out(0, BOX, False)
    session = reviewed(scans)  # nobody has seen under this setting what was below the box
    assert not session.items[0].black_boxes and session.items[0].status == TO_REVIEW


@pytest.mark.parametrize("damaged", [5, None, [[1, 2, 3]], [["a", 1, 2, 3]], [[9, 9, 5, 5]], [[-5, 0, 5, 5]], [7]])
def test_damaged_boxes_are_not_taken_over_with_their_approval(scans, damaged):
    session = reviewed(scans)
    session.black_out(0, BOX)
    session.approve(0)
    (path,) = (path for path in scans.rglob("*.json") if "black_boxes" in path.read_text(encoding="utf-8"))
    session._save_decisions(whole=True)
    saved = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    saved[session._called(session.items[0])]["black_boxes"] = damaged
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert reviewed(scans).items[0].status == TO_REVIEW


def test_decisions_of_an_earlier_version_have_no_boxes(scans):
    session = reviewed(scans)
    session.approve(0)
    (path,) = (path for path in scans.rglob("*.json") if "black_boxes" in path.read_text(encoding="utf-8"))
    session._save_decisions(whole=True)
    saved = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    for each in saved.values():
        del each["black_boxes"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    again = reviewed(scans).items[0]
    assert again.status == APPROVED and again.black_boxes == frozenset()


def test_a_box_makes_another_copy(scans):
    session = load_files(scans)
    item = session.items[0]
    before = _approved_as(item, frozenset())
    session.black_out(0, BOX)
    assert _approved_as(item, frozenset()) != before
    session.black_out(0, BOX, False)
    assert _approved_as(item, frozenset()) == before


def test_an_approval_needs_the_boxes_that_were_on_the_screen(scans):
    page = CleanPage(load_files(scans))
    item = page.session.items[0]
    seen = page.box(0, [*BOX], True)
    assert seen["boxes"] == [BOX] and seen["status"] == TO_REVIEW
    page.box(0, [*BOX], False)  # in another tab
    with pytest.raises(DataError, match="changed elsewhere"):
        page.approve(0, seen["corners"], [], black=[[*BOX]])
    page.box(0, [*BOX], True)
    with pytest.raises(DataError, match="changed elsewhere"):
        page.approve(0, seen["corners"], [])
    page.approve(0, seen["corners"], [], black=[[*BOX]])
    assert item.status == APPROVED
    for wrong in ([1, 2, 3], ["1", 2, 3, 4], [True, 2, 3, 4], [1, 2, 3, 1e9]):
        with pytest.raises(LookupError):
            page.box(0, wrong, True)
    with pytest.raises(LookupError):
        page.approve_all({"0": {"corners": seen["corners"], "stays": [], "black": 5}})
    assert item.status == APPROVED


def test_the_small_picture_shows_the_boxes(scans):
    page = CleanPage(load_files(scans))
    height, width = page.session.items[0].shape

    def middle():
        small = cv2.imdecode(np.frombuffer(page.small(0, 0).content, np.uint8), cv2.IMREAD_GRAYSCALE)
        rows, columns = small.shape
        return small[int(0.45 * rows) : int(0.55 * rows), int(0.45 * columns) : int(0.55 * columns)]

    before = page.facts(0)["drawn"]
    assert middle().max() > 30
    box = [0.4 * width, 0.4 * height, 0.6 * width, 0.6 * height]
    assert page.box(0, box, True)["drawn"] != before  # or the browser would show the picture that it has kept
    assert middle().max() < 12
