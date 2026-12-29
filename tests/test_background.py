"""Files that are opened while somebody looks at the first ones: nothing gets lost, mixed up or approved too early."""

import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ultrasound_deidentification import deidentify, find_area
from ultrasound_deidentification import session as sessions
from ultrasound_deidentification._slicer.image_area import rectangle_corners
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.deidentify import APPROVED, SKIPPED, TO_REVIEW, load_files, load_in_background
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import FAILED, SEARCHED, SEARCHING
from ultrasound_deidentification.search import packed
from ultrasound_deidentification.session import Session, reviewed_before
from ultrasound_deidentification.text_search import Stopped
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

PATIENCE = 60  # seconds


@pytest.fixture
def scans(raw_scans, tmp_path):
    return shutil.copytree(raw_scans, tmp_path / "scans")


@pytest.fixture
def held(monkeypatch):
    """The search for text waits until `held.set()`."""
    go_on, really = threading.Event(), deidentify.text_in_frames

    def later(*asked):
        assert go_on.wait(PATIENCE)
        return really(*asked)

    monkeypatch.setattr(deidentify, "text_in_frames", later)
    yield go_on
    go_on.set()


def wait_for(session, happened):
    with session.lock:
        assert session._arrival.wait_for(happened, PATIENCE)


def finished(session):
    wait_for(session, lambda: session.is_complete)
    return session


def test_the_result_is_the_same_as_when_somebody_waits(scans):
    slowly, at_once = load_files(scans), finished(load_in_background(scans))
    for one, other in zip(slowly.items, at_once.items, strict=True):
        assert (one.source, one.corners, one.text, one.dark_text) == (
            other.source,
            other.corners,
            other.text,
            other.dark_text,
        )
        assert (one.notes, one.status, one.search) == (other.notes, other.status, SEARCHED)
        assert one._patient == other._patient
    assert slowly.notes == at_once.notes and slowly.problems == at_once.problems


def test_the_next_files_open_while_many_are_searched(raw_scans, tmp_path, held):
    (tmp_path / "scans").mkdir()
    one = next(path for path in raw_scans.rglob("*.png"))
    for n in range(9):
        shutil.copy(one, tmp_path / "scans" / f"scan_{n}.png")
    session = load_in_background(tmp_path / "scans")
    wait_for(session, lambda: len(session.items) == 9)
    assert {item.search for item in session.items} == {SEARCHING}
    session.frames(6)
    assert session.now == 7


def test_files_wait_until_there_is_memory(monkeypatch):
    monkeypatch.setattr(deidentify, "ROOM", 100)
    room, let_in = deidentify._Room(), []
    room.enter(900)  # the largest one does not count
    room.enter(60)
    waiting = threading.Thread(target=lambda: (room.enter(50), let_in.append(50)))
    waiting.start()
    waiting.join(0.1)
    assert not let_in
    room.leave(60)
    waiting.join(PATIENCE)
    assert let_in == [50] and room._sizes == [900, 50]


def test_what_is_found_after_the_approval_becomes_black(scans, held):
    session = load_in_background(scans)
    assert session.wait_for_a_file()
    item = session.items[0]
    assert item.search == SEARCHING and session.frames(0).shape[:3] == (item.n_frames, *item.shape)
    before = item.keep
    session.approve(0)
    with pytest.raises(DataError, match="still being opened"):
        session.export()
    held.set()
    finished(session)
    assert item.status == APPROVED and item.search == SEARCHED and item.text
    assert not (item.keep & ~before).any()  # nothing was added to what the person has seen
    assert session.export().exported == 1


def test_an_approval_ends_if_nothing_would_be_left(scans, held, monkeypatch):
    monkeypatch.setattr(deidentify, "places", lambda _: {(0, 0, 5000, 5000): [0]})  # text everywhere
    monkeypatch.setattr(deidentify, "packed", lambda marked: packed(np.ones_like(marked)))
    session = load_in_background(scans)
    session.wait_for_a_file()
    session.approve(0)
    held.set()
    finished(session)
    assert session.items[0].status == TO_REVIEW


@pytest.mark.parametrize("step", ["text_in_frames", "is_dark"])
def test_a_file_that_could_not_be_searched_is_never_approved(scans, monkeypatch, step):
    go_on = threading.Event()

    def broken(*_):
        go_on.wait(PATIENCE)
        raise RuntimeError("Testcase Anna")

    monkeypatch.setattr(deidentify, step, broken)
    session = load_in_background(scans)
    session.wait_for_a_file()
    session.approve(0)  # before anybody can know
    go_on.set()
    failed = [i for i, item in enumerate(finished(session).items) if item.search == FAILED]
    assert failed and session.items[0].status == (TO_REVIEW if 0 in failed else APPROVED)
    for i in failed:
        assert "Text detection failed" in " ".join(session.items[i].notes)
        assert "Testcase" not in " ".join(session.items[i].notes)
        with pytest.raises(DataError):
            session.approve(i)
    assert not list((scans / PRIVATE_FOLDER).glob("PRIVATE_found.json"))  # and the next session tries it again


def test_a_search_that_fails_during_the_approval_ends_it(scans, monkeypatch):
    """It failed after the question whether the file can be approved, and the answer came later than the failure."""
    session = load_files(scans)
    item, really, failures = session.items[0], sessions._why_not_approvable, []
    item.search = SEARCHING

    def meanwhile(asked):
        answer = really(asked)
        if not failures:
            failures.append(threading.Thread(target=session.not_searched, args=[item]))
            failures[0].start()
            failures[0].join(0.3)
        return answer

    monkeypatch.setattr(sessions, "_why_not_approvable", meanwhile)
    session.approve(0)
    failures[0].join(PATIENCE)
    assert item.search == FAILED and item.status == TO_REVIEW


@pytest.mark.parametrize("newer", [False, True])
def test_files_arrive_and_decisions_count_while_a_layout_is_searched(scans, monkeypatch, newer):
    session = load_files(scans)
    page, item, is_searching, go_on = CleanPage(session), session.items[0], threading.Event(), threading.Event()

    def slowly(*_):
        is_searching.set()
        go_on.wait(PATIENCE)

    monkeypatch.setattr(sessions, "in_layout", slowly)
    asked = threading.Thread(target=page.layout, args=[0, not item.upside_down, item.has_two])
    before = item.upside_down
    asked.start()
    assert is_searching.wait(PATIENCE)
    assert session.lock.acquire(timeout=PATIENCE / 10)
    session.lock.release()
    if newer:
        session.skip(0)
    go_on.set()
    asked.join(PATIENCE)
    assert (item.upside_down, item.status) == ((before, SKIPPED) if newer else (not before, TO_REVIEW))


def test_decisions_of_an_earlier_session_come_with_the_files(scans, held):
    held.set()
    first = load_files(scans)
    first.remember_decisions()
    for i in range(len(first.items)):
        first.approve(i)
    first.keep_text(0, first.items[0].text)
    first.approve(0)
    first.stop()
    (scans / PRIVATE_FOLDER / "PRIVATE_found.json").unlink()  # so that all files are searched again
    held.clear()
    second = load_in_background(scans)
    second.remember_decisions()
    second.wait_for_a_file()
    assert second.items[0].status == APPROVED
    second.skip(0)
    saved = sessions._read_decisions(second._decisions)
    states = {name: each["status"] for name, each in saved.items()}
    mine = first.items[0].source.name
    assert len(states) == len(first.items) and states[mine] == SKIPPED  # also those of files that are not open yet
    assert {state for name, state in states.items() if name != mine} == {APPROVED}
    held.set()
    finished(second)
    assert [item.status for item in second.items] == [SKIPPED] + [APPROVED] * (len(first.items) - 1)
    assert second.items[0].kept_text == first.items[0].kept_text


def test_a_decision_that_is_saved_while_a_file_arrives_keeps_the_one_about_that_file(scans, monkeypatch):
    first = load_files(scans)
    first.remember_decisions()
    first.approve(0, 1)
    there, coming = load_files(scans).items[:2]
    second = Session(first.folder, to_come=2)
    second.remember_decisions()
    second.arrived(there)

    is_arriving, go_on, really = threading.Event(), threading.Event(), second._announce

    def slowly(item):
        is_arriving.set()
        go_on.wait(PATIENCE)
        really(item)

    monkeypatch.setattr(second, "_announce", slowly)
    arrival = threading.Thread(target=second.arrived, args=[coming])
    arrival.start()
    assert is_arriving.wait(PATIENCE)
    threading.Timer(0.3, go_on.set).start()
    second.skip(0)
    arrival.join(PATIENCE)
    saved = sessions._read_decisions(second._decisions)
    states = [saved[item.source.relative_to(scans).as_posix()]["status"] for item in (there, coming)]
    assert states == [SKIPPED, APPROVED]


def test_ending_early_opens_no_more_files_and_loses_no_decision(scans, held, monkeypatch):
    for n in range(30):
        cv2.imwrite(str(scans / f"z_{n:02}.png"), np.random.default_rng(n).integers(0, 200, (200, 300), np.uint8))
    monkeypatch.setattr(deidentify, "FILES", 12)  # far fewer than there are, so that some are still closed at the end
    really, opened = deidentify._open, []
    monkeypatch.setattr(deidentify, "_open", lambda *asked: opened.append(asked) or really(*asked))
    session = load_in_background(scans)
    session.remember_decisions()
    session.wait_for_a_file()
    session.skip(0)
    session.stop()
    held.set()
    for thread in threading.enumerate():
        if thread.name == "ultrasound_deidentification opens files":
            thread.join(PATIENCE)
            assert not thread.is_alive()
    assert len(opened) < 20 and not session.is_complete
    assert load_files(scans).items[0].source == session.items[0].source
    again = load_files(scans)
    again.remember_decisions()
    assert again.items[0].status == SKIPPED


def test_what_was_found_before_the_end_is_not_searched_again(raw_scans, tmp_path, monkeypatch):
    """Whoever goes back to Setup before all files are there got all of them searched anew."""
    scans, go_on, really = shutil.copytree(raw_scans, tmp_path / "scans"), threading.Event(), deidentify.text_in_frames
    searched = []

    def search(*asked):
        searched.append(1)
        assert len(searched) == 1 or go_on.wait(PATIENCE)
        return really(*asked)

    monkeypatch.setattr(deidentify, "text_in_frames", search)
    session = load_in_background(scans)
    session.remember_decisions()
    until = time.monotonic() + PATIENCE
    while not any(item.search == SEARCHED for item in session.items):
        assert time.monotonic() < until
        time.sleep(0.01)
    session.stop()
    go_on.set()
    found = json.loads((scans / PRIVATE_FOLDER / "PRIVATE_found.json").read_text())["found"]
    assert {*found} == {item._digest for item in session.items if item._found_is_saved} != set()


def test_a_script_that_is_interrupted_searches_no_more(scans, monkeypatch):
    until = time.monotonic() + PATIENCE

    def interrupted(*_):  # as Ctrl+C does it, while the script waits for the next file
        raise KeyboardInterrupt

    def search(frames, due, stopped, marked):
        while not stopped() and time.monotonic() < until:
            time.sleep(0.01)
        return []

    monkeypatch.setattr(deidentify, "text_in_frames", search)
    monkeypatch.setattr(Session, "arrived", interrupted)
    with pytest.raises(KeyboardInterrupt):
        load_files(scans)
    assert time.monotonic() < until


def test_decisions_that_cannot_be_read_for_a_moment_are_not_lost(scans, monkeypatch):
    first = load_files(scans)
    first.remember_decisions()
    first.approve(0, 1)
    second = Session(first.folder, to_come=2)

    def refused(*_, **__):
        raise PermissionError

    with monkeypatch.context() as as_long_as_another_program_has_it:
        as_long_as_another_program_has_it.setattr(Path, "read_text", refused)
        second.remember_decisions()
        assert second.unsaved
        with pytest.raises(DataError, match="could not be set aside"):
            second.remember_decisions(anew=True)
        second.stop()
    assert reviewed_before(scans, [first._called(item) for item in first.items])[False, False]["approved"] == 2


def test_after_the_end_no_other_file_is_looked_at(tmp_path, monkeypatch):
    """While the first file was still being opened, the program went through all others of a large folder."""
    for n in range(20):
        cv2.imwrite(str(tmp_path / f"{n:02}.png"), np.zeros((20, 30), np.uint8))
    looked_at, third, go_on = [], threading.Event(), threading.Event()

    def size(path):
        looked_at.append(path)
        if len(looked_at) == 3:
            third.set()
            go_on.wait(PATIENCE)
        return 1

    def opens(*_):
        go_on.wait(PATIENCE)
        time.sleep(0.5)
        raise Stopped

    monkeypatch.setattr(deidentify, "_memory", size)
    monkeypatch.setattr(deidentify, "_open", opens)
    opening = deidentify._Opening(tmp_path, ())
    run = threading.Thread(target=opening.run, args=[None], daemon=True)
    run.start()
    assert third.wait(PATIENCE)
    opening.session.stop()
    go_on.set()
    run.join(PATIENCE)
    assert not run.is_alive() and len(looked_at) == 3


def test_the_end_comes_also_for_a_file_that_was_never_opened(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((20, 30), np.uint8))
    opening = deidentify._Opening(tmp_path, ())
    opening.session.stop()  # before the first one is looked at
    monkeypatch.setattr(deidentify, "_memory", lambda _: 1 / 0)
    run = threading.Thread(target=opening.run, args=[None], daemon=True)
    run.start()
    run.join(PATIENCE / 6)
    assert not run.is_alive()


def test_a_folder_without_any_scan(tmp_path):
    (tmp_path / "letter.txt").write_text("Dear colleague")
    session = load_in_background(tmp_path)
    assert not session.wait_for_a_file()
    assert len(finished(session).problems) == 1
    (tmp_path / "empty").mkdir()
    assert not load_in_background(tmp_path / "empty").wait_for_a_file()


def test_only_the_search_threads_load_networks(scans, monkeypatch):
    """Each network needs more than 100 MB, and up to 32 files are open at the same time."""
    really, threads, rules = find_area._network, set(), []
    monkeypatch.setattr(find_area, "_network", lambda: threads.add(threading.current_thread().name) or really())
    monkeypatch.setattr(find_area, "by_network", lambda picture: None)
    monkeypatch.setattr(find_area, "by_rules", lambda *_: rules.append(1) or (rectangle_corners(9, 9, 60, 60), True))
    assert len(load_files(scans).items) == len(rules)
    assert threads and all(name.startswith("text") for name in threads)


def test_files_arrive_in_the_order_of_the_folder(scans):
    (scans / "a_damaged.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(50))
    session = finished(load_in_background(scans))
    assert [item.source for item in session.items] == sorted(item.source for item in session.items)
    assert sorted({*session.news}) == list(range(len(session.items))) and len(session.problems) == 1


@pytest.fixture
def ten(raw_scans, tmp_path):
    (tmp_path / "ten").mkdir()
    one = next(path for path in raw_scans.rglob("*.png"))
    for n in range(10):
        shutil.copy(one, tmp_path / "ten" / f"scan_{n}.png")
    return tmp_path / "ten"


@pytest.mark.parametrize("little", ["files", "memory"])
def test_all_files_arrive_while_there_is_room_for_few_to_be_searched(ten, held, monkeypatch, little):
    """With videos of 500 MB, the first six took 15 s, because each waited for the search of one before it."""
    monkeypatch.setattr(deidentify, *(("FILES", 4) if little == "files" else ("ROOM", 1)))
    session = load_in_background(ten)
    wait_for(session, lambda: len(session.items) == 10)
    assert {item.search for item in session.items} == {SEARCHING}
    held.set()
    assert {item.search for item in finished(session).items} == {SEARCHED}
    at_once = load_files(ten)
    assert [(i.text, i.corners, i._found) for i in session.items] == [
        (i.text, i.corners, i._found) for i in at_once.items
    ]


def test_a_file_that_has_changed_before_its_late_search_cannot_be_approved(ten, held, monkeypatch):
    monkeypatch.setattr(deidentify, "FILES", 4)
    session = load_in_background(ten)
    wait_for(session, lambda: len(session.items) == 10)
    cv2.imwrite(str(ten / "scan_9.png"), np.random.default_rng(1).integers(0, 200, (200, 300), np.uint8))
    held.set()
    assert [item.search for item in finished(session).items] == [SEARCHED] * 9 + [FAILED]
    with pytest.raises(DataError):
        session.approve(9)
