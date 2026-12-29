"""Saving only what has changed: as quick with 20,000 files as with 20, and nothing gets lost on the way."""

import json
import os

import cv2
import numpy as np
import pytest

from ultrasound_deidentification.deidentify import APPROVED, SKIPPED, TO_REVIEW, load_files
from ultrasound_deidentification.labels import CHOSEN_FILE, Labels
from ultrasound_deidentification.privacy_check import find_patient_details
from ultrasound_deidentification.search import FOUND_FILE, found_before, remember_more
from ultrasound_deidentification.session import DECISIONS_FILE, SET_ASIDE_FILE, _read_decisions
from ultrasound_deidentification.tables import Ledger
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER


@pytest.fixture
def scans(tmp_path):
    (tmp_path / "scans").mkdir()
    for seed, name in enumerate("abc"):
        picture = np.random.default_rng(seed).integers(1, 200, (200, 300), np.uint8)
        cv2.imwrite(str(tmp_path / f"scans/{name}.png"), picture)
    return tmp_path / "scans"


def started(scans):
    session = load_files(scans)
    session.remember_decisions()
    return session


def statuses(scans):
    return [item.status for item in started(scans).items]


def test_changes_are_added_and_brought_together(tmp_path):
    ledger = Ledger(tmp_path / "a.json")
    assert ledger.read() == (None, []) and not ledger.is_as_left()
    ledger.write('{"a": 1}')
    ledger.add('{"b": 2}')
    ledger.add('{"b": 3}')
    assert ledger.read() == ({"a": 1}, [{"b": 2}, {"b": 3}]) and ledger.is_as_left() and ledger.has_changes()
    ledger.write('{"a": 1, "b": 3}')
    assert ledger.read() == ({"a": 1, "b": 3}, []) and not ledger.has_changes()
    assert [path.name for path in tmp_path.iterdir()] == ["a.json"]


def test_a_line_that_broke_off_costs_only_itself(tmp_path):
    """The power went out in the middle of a line. The next one must not be joined to it."""
    ledger = Ledger(tmp_path / "a.json")
    ledger.write("{}")
    ledger.add('{"a": 1}')
    with ledger.changes.open("ab") as file:
        file.write(b'\n{"b": 2, "c')
    Ledger(ledger.path).add('{"d": 4}')
    assert ledger.read() == ({}, [{"a": 1}, {"d": 4}])
    assert not ledger.is_as_left()  # another one has written


def test_a_decision_writes_its_own_line_and_nothing_else(scans):
    session = started(scans)
    private = scans / PRIVATE_FOLDER
    before = (private / DECISIONS_FILE).read_bytes(), (private / DECISIONS_FILE).stat().st_ino
    session.approve(1)
    assert ((private / DECISIONS_FILE).read_bytes(), (private / DECISIONS_FILE).stat().st_ino) == before
    whole, changes = session._decisions.read()
    assert [[*change] for change in changes] == [["b.png"]] and whole["b.png"]["status"] == TO_REVIEW
    session.skip(2)
    assert [[*change] for change in session._decisions.read()[1]] == [["b.png"], ["c.png"]]
    assert statuses(scans) == [TO_REVIEW, APPROVED, SKIPPED]


def test_the_end_brings_the_decisions_together_for_earlier_versions(scans):
    session = started(scans)
    session.approve(1)
    session.stop()
    assert not session._decisions.has_changes()
    assert json.loads((scans / PRIVATE_FOLDER / DECISIONS_FILE).read_text())["b.png"]["status"] == APPROVED


def test_changes_that_are_read_twice_after_a_crash_undo_nothing(scans):
    session = started(scans)
    session.approve(1)
    earlier = session._decisions.changes.read_bytes()
    session.skip(1)
    session.stop()
    session._decisions.changes.write_bytes(earlier)  # the power went out before they were removed
    assert statuses(scans) == [TO_REVIEW, SKIPPED, TO_REVIEW]


def test_two_tabs_lose_no_decision_of_each_other(scans):
    one, two = started(scans), started(scans)
    one.approve(0)
    two.approve(1)
    one.skip(2)
    two.approve(0)
    one.stop()
    two.stop()
    assert statuses(scans) == [APPROVED, APPROVED, SKIPPED]


def test_beginning_anew_sets_the_changes_aside_too(scans):
    started(scans).approve(1)  # and the program was ended at once
    session = load_files(scans)
    session.remember_decisions(anew=True)
    assert statuses(scans) == [TO_REVIEW] * 3
    assert json.loads((scans / PRIVATE_FOLDER / SET_ASIDE_FILE).read_text())["b.png"]["status"] == APPROVED
    assert _read_decisions(session._decisions)["b.png"]["status"] == TO_REVIEW


def test_what_was_found_is_added_for_new_files_only(scans):
    started(scans)
    found = scans / PRIVATE_FOLDER / FOUND_FILE
    before = found.read_bytes()
    cv2.imwrite(str(scans / "d.png"), np.random.default_rng(9).integers(1, 200, (200, 300), np.uint8))
    started(scans)
    whole, changes = Ledger(found).read()
    assert found.read_bytes() == before and len(whole["found"]) == 3 and [len(each["found"]) for each in changes] == [1]
    assert all(item._found_is_saved for item in started(scans).items)
    os.remove(scans / "a.png")  # what belongs to a file that is gone is of no use
    started(scans)
    whole, changes = Ledger(found).read()
    assert len(whole["found"]) == 3 and not changes


def test_what_another_version_has_added_is_not_used(scans):
    started(scans)
    found = Ledger(scans / PRIVATE_FOLDER / FOUND_FILE)
    known, digest = found_before(scans / PRIVATE_FOLDER), "0" * 64
    here = json.loads(found.path.read_text())
    one = next(iter(here["found"].values()))
    found.add(json.dumps({"search": "another version", "found": {digest: one}}))
    assert found_before(scans / PRIVATE_FOLDER) == known
    found.add(json.dumps({"search": here["search"], "found": {digest: one}}))
    assert found_before(scans / PRIVATE_FOLDER).keys() == {*known, digest}


def test_labels_are_added_one_by_one(tmp_path):
    labels = Labels({"Zone": ["R1", "R2"]})
    labels.remember(tmp_path)
    before = (tmp_path / CHOSEN_FILE).read_bytes()
    labels.choose("one", "Zone", "R1", True)
    labels.choose("two", "Zone", "R2", True)
    labels.choose("two", "Zone", "R2", False)
    assert (tmp_path / CHOSEN_FILE).read_bytes() == before
    again = Labels({"Zone": ["R1", "R2"]})
    again.remember(tmp_path)
    assert again.chosen == labels.chosen and again.declined["two"] == {("Zone", "R2")}
    assert not again._file.has_changes()


def test_the_check_knows_a_copy_of_what_was_added(scans, tmp_path):
    """Such a file holds names of originals, and could be copied into the folder to share."""
    session = started(scans)
    session.approve(1)
    remember_more(scans / PRIVATE_FOLDER, {"0" * 64: session.items[0]._found})
    labels = Labels({"Zone": ["R1"]})
    labels.remember(scans / PRIVATE_FOLDER)
    labels.choose("one", "Zone", "R1", True)
    (tmp_path / "shared").mkdir()
    added = sorted((scans / PRIVATE_FOLDER).glob("*_changes.jsonl"))
    assert len(added) == 3
    for number, path in enumerate(added):
        (tmp_path / "shared" / f"list {number}.txt").write_bytes(path.read_bytes())
    said = str(find_patient_details(tmp_path / "shared"))
    for name in ("LIST OF REVIEW DECISIONS", "LIST OF LABELS", "LIST OF DETECTION RESULTS"):
        assert f"THE PRIVATE {name}" in said


def test_labels_of_two_tabs_come_together(tmp_path):
    one, two = Labels({"Zone": ["R1", "R2"]}), Labels({"Zone": ["R1", "R2"]})
    one.remember(tmp_path)
    two.remember(tmp_path)
    one.choose("a", "Zone", "R1", True)
    two.choose("b", "Zone", "R2", True)
    one.choose("c", "Zone", "R1", True)
    one.finish()
    last = Labels({"Zone": ["R1", "R2"]})
    last.remember(tmp_path)
    assert last.chosen == {"a": {"Zone": ["R1"]}, "b": {"Zone": ["R2"]}, "c": {"Zone": ["R1"]}}
