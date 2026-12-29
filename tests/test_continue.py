"""A folder that is opened again: going on where the review ended, or beginning anew."""

import json
import os
import shutil
from pathlib import Path

import pytest

from test_background import finished
from test_cleaning import files_in, photo
from ultrasound_deidentification import tables
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.deidentify import APPROVED, SKIPPED, TO_REVIEW, load_files
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.output_folders import new_folders, number_folders, read_numbers, write_folders
from ultrasound_deidentification.session import DECISIONS_FILE, SET_ASIDE_FILE, reviewed_before
from ultrasound_deidentification.tables import read_rows, write_table
from ultrasound_deidentification.who_is_who import KEY_COLUMNS, KEY_FILE, PRIVATE_FOLDER, read_keys


@pytest.fixture
def scans(tmp_path) -> Path:
    """Three files: a is approved, b is skipped, c is still to review. a was exported."""
    folder = tmp_path / "scans"
    for k, name in enumerate("abc"):
        photo(folder / f"{name}.png", k)
    session = load_files(folder)
    session.remember_decisions()
    session.approve(0)
    session.skip(1)
    session.export()
    session.stop()
    return folder


def opened(folder: Path, anew: bool = False) -> dict[str, str]:
    session = load_files(folder)
    session.remember_decisions(anew)
    return {item.source.relative_to(folder).as_posix(): item.status for item in session.items}


def test_new_files_join_a_review_that_goes_on(scans):
    photo(scans / "new.png", 7)
    counts = reviewed_before(scans, ["a.png", "b.png", "c.png", "new.png"])
    assert counts[False, False] == {"approved": 1, "skipped": 1, "left": 2, "elsewhere": 0}
    assert counts[False, True] == counts[True, False] == {"approved": 0, "skipped": 1, "left": 3, "elsewhere": 1}
    assert opened(scans) == {"a.png": APPROVED, "b.png": SKIPPED, "c.png": TO_REVIEW, "new.png": TO_REVIEW}


def test_a_file_that_was_renamed_or_moved_keeps_its_decision(scans):
    (scans / "inside").mkdir()
    shutil.move(scans / "a.png", scans / "inside" / "z.png")
    expected = {"b.png": SKIPPED, "c.png": TO_REVIEW, "inside/z.png": APPROVED}
    assert opened(scans) == expected == opened(scans)  # also the next time
    assert {*json.loads((scans / PRIVATE_FOLDER / DECISIONS_FILE).read_text())} == {*expected}


def test_another_setting_costs_no_decision(scans):
    """Once, a look at the review with another setting ended all approvals, and lost the corrected borders."""

    def under(**changes):
        session = load_files(scans, **changes)
        session.remember_decisions()
        return session

    first = under()
    corners = {name: (x * 0.9, y * 0.9) for name, (x, y) in first.items[2].corners.items()}
    first.set_corners(2, corners)
    first.approve(2)
    was = [(item.status, item.corners, item._was_black) for item in first.items]
    for changes in ({"remove_text": False}, {"remove_outside": False}, {"remove_text": False}):
        other = under(**changes)  # nothing is decided there
        assert [item.status for item in other.items] == [TO_REVIEW, SKIPPED, TO_REVIEW]
        assert (other.items[2].corners == corners) == ("remove_text" in changes)
    shutil.move(scans / "c.png", scans / "z.png")  # and it is known by its content after that
    again = under()
    assert [(item.status, item.corners, item._was_black) for item in again.items] == was


def test_whoever_skips_a_file_skips_it_under_every_setting(scans):
    def under(**changes):
        session = load_files(scans, **changes)
        session.remember_decisions()
        return session

    under(remove_text=False).skip(0)  # it was approved with the usual setting before
    usual = under()
    assert [item.status for item in usual.items] == [SKIPPED, SKIPPED, TO_REVIEW]
    other = under(remove_text=False)
    other.approve(0)
    other.approve(1)
    assert [item.status for item in under().items] == [TO_REVIEW] * 3  # taken back, and to be seen with this setting
    assert [item.status for item in under(remove_text=False).items] == [APPROVED, APPROVED, TO_REVIEW]


def test_beginning_anew_ends_the_decisions_under_every_setting(scans):
    other = load_files(scans, remove_text=False)
    other.remember_decisions()
    other.approve(2)
    assert {*opened(scans, anew=True).values()} == {TO_REVIEW}
    assert {*opened(scans).values()} == {TO_REVIEW}
    assert all(
        each["approved"] == each["elsewhere"] == 0 for each in reviewed_before(scans, ["a.png", "c.png"]).values()
    )


@pytest.mark.parametrize(
    "elsewhere", (5, [5], [{"status": APPROVED, "keeps": 7}], [{"status": APPROVED, "keeps": [False, True]}])
)
def test_damaged_decisions_of_another_setting_change_nothing(scans, elsewhere):
    path = scans / PRIVATE_FOLDER / DECISIONS_FILE
    saved = json.loads(path.read_text())
    saved["a.png"]["elsewhere"] = elsewhere
    path.write_text(json.dumps(saved))
    assert opened(scans)["a.png"] == APPROVED
    session = load_files(scans, remove_text=False)
    session.remember_decisions()
    assert session.items[0].status == TO_REVIEW


def test_a_second_copy_of_an_approved_file_is_reviewed_itself(scans):
    shutil.copy(scans / "a.png", scans / "copy.png")
    assert opened(scans)["copy.png"] == TO_REVIEW


def test_another_picture_at_the_place_of_an_approved_one_is_reviewed(scans):
    photo(scans / "a.png", 9)
    assert opened(scans)["a.png"] == TO_REVIEW


def test_a_file_that_is_away_for_a_while_keeps_its_decision(scans, tmp_path):
    shutil.move(scans / "a.png", tmp_path / "a.png")
    assert "a.png" not in opened(scans)
    shutil.move(tmp_path / "a.png", scans / "a.png")
    assert opened(scans)["a.png"] == APPROVED


def test_beginning_anew_keeps_the_new_names_and_a_backup(scans, tmp_path):
    private, copies = scans / PRIVATE_FOLDER, tmp_path / "clean_files"
    (copy,) = (name for name in files_in(copies) if name.endswith(".png"))
    before = (private / DECISIONS_FILE).read_text()
    other = load_files(scans)  # the same folder in another tab, which still has the earlier decisions
    other.remember_decisions()
    session = load_files(scans)
    assert session.remember_decisions(anew=True) == 0
    assert json.loads((private / SET_ASIDE_FILE).read_text()) == json.loads(before)
    other._save_decisions()
    session.skip(2)  # reads what the other tab has saved
    assert [item.status for item in session.items] == [TO_REVIEW, TO_REVIEW, SKIPPED]
    session.approve(0)
    session.export()
    assert [name for name in files_in(copies) if name.endswith(".png")] == [copy]


def test_beginning_anew_twice_does_not_lose_the_backup(scans):
    assert {*opened(scans, anew=True).values()} == {TO_REVIEW}
    before = (scans / PRIVATE_FOLDER / SET_ASIDE_FILE).read_text()
    opened(scans, anew=True)
    assert (scans / PRIVATE_FOLDER / SET_ASIDE_FILE).read_text() == before and APPROVED in before


@pytest.mark.parametrize("content", ("", "[1]", '{"a.png": 5}', '{"a.png": {"status": []}}'))
def test_damaged_decisions_offer_nothing_to_go_on_with(scans, content):
    (scans / PRIVATE_FOLDER / DECISIONS_FILE).write_text(content)
    assert [*reviewed_before(scans, ["a.png"]).values()] == [
        {"approved": 0, "skipped": 0, "left": 1, "elsewhere": 0}
    ] * 3
    assert opened(scans) == opened(scans, anew=True) == dict.fromkeys(("a.png", "b.png", "c.png"), TO_REVIEW)


@pytest.mark.parametrize("anew", (False, True))
def test_the_front_page_goes_on_or_begins_anew(scans, anew, monkeypatch):
    page, follows = StartPage(scans.parent), []
    monkeypatch.setattr(page, "hand_over", follows.append)
    before = page.usual(str(scans))["before"]
    assert before["outside text"] == {"approved": 1, "skipped": 1, "left": 1, "elsewhere": 0}
    assert before["outside"] == before["text"] == {"approved": 0, "skipped": 1, "left": 2, "elsewhere": 1}
    page.clean(str(scans), anew=anew)
    finished(follows[0].session)
    assert page.usual(str(scans))["before"]["outside text"]["approved"] == (not anew)


def test_a_table_that_another_program_holds_for_a_moment_is_written(tmp_path, monkeypatch):
    """Windows refuses to replace a file while somebody reads it."""
    really, refusals = os.replace, [PermissionError()] * 3

    def replace(*paths):
        if refusals:
            raise refusals.pop()
        really(*paths)

    with monkeypatch.context() as patch:
        patch.setattr(tables.os, "replace", replace)
        patch.setattr(tables, "IS_WINDOWS", True)
        write_table(tmp_path / "table.csv", ("a",), [{"a": 1}])
        patch.setattr(tables, "PATIENCE", 0.05)
        refusals += [PermissionError()] * 1000
        with pytest.raises(DataError, match="close the table in Excel"):
            write_table(tmp_path / "table.csv", ("a",), [{"a": 2}])
    assert [path.name for path in tmp_path.iterdir()] == ["table.csv"]
    assert (tmp_path / "table.csv").read_text(encoding="utf-8-sig").split() == ["a", "1"]


def test_folders_with_spaces_at_the_ends_of_their_names_keep_their_numbers(tmp_path):
    folders = ["Smith", "Smith ", " Smith", "Smith/ left ", "Smith /left"]
    numbers = number_folders(folders, {})
    write_folders(tmp_path, numbers, new_folders(numbers, {}))
    assert read_numbers(tmp_path) == numbers


def test_a_table_that_breaks_off_inside_a_patient_id_is_refused(scans):
    table = scans / PRIVATE_FOLDER / KEY_FILE
    rows = read_rows(table)[1]
    write_table(table, KEY_COLUMNS, [rows[0] | {"original_patient": "DICOM patient ID 1234"}])
    assert read_keys(table)
    table.write_bytes(table.read_bytes().split(b"ID 1234")[0] + b"ID 12")  # 12 is another patient
    with pytest.raises(DataError, match="was modified"):
        read_keys(table)
