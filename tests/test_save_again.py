"""Saving again: only the copies that would change are written, and the page says what is true of the others.

Also what becomes of the check of the copies if it is cut off, by another saving, another folder or the end of the app.
"""

import shutil
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_app import Browser, when
from test_cleaning import approved, dicom, photo, touch
from ultrasound_deidentification import clean_copies, privacy_check
from ultrasound_deidentification._slicer.dicom_header import LOSSLESS
from ultrasound_deidentification._slicer.image_area import rectangle_corners
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.last_search import CHECKED_FILE
from ultrasound_deidentification.app.server import Server
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.clean_copies import _listed_by_others
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.privacy_check import find_patient_details
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, PRIVATE_FOLDER

SERIES = {"StudyInstanceUID": "1.2.826.0.1.3680043.8.498.2", "SeriesInstanceUID": "1.2.826.0.1.3680043.8.498.1"}


@pytest.fixture
def scans(tmp_path) -> Path:
    """Two images of one series, a photo and a scan of another patient."""
    folder = tmp_path / "scans"
    for n in (2, 3):
        dicom(folder / f"{n}.dcm", n, **SERIES, InstanceNumber=n, ManufacturerModelName="Dr Testcase")
    photo(folder / "patient01_a.png", 4)
    dicom(folder / "other.dcm", 5, name="Roe^Jim", number="88123", born="19500102")
    return folder


@pytest.fixture
def written(monkeypatch) -> list[str]:
    """The originals of the copies that were written."""
    names, really = [], clean_copies._write
    monkeypatch.setattr(
        clean_copies, "_write", lambda item, *others: names.append(item.source.name) or really(item, *others)
    )
    return names


def content(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


# ---- the copies


def test_only_what_changed_is_written_again(scans, written):
    """Who corrected one region of 1,900 recordings waited until all of them were written again."""
    session = approved(scans)
    first = session.export()
    assert len(written) == first.exported == 4 and not first.kept
    before = content(first.out_dir)
    written.clear()
    assert session.export().kept == 4 and not written and content(first.out_dir) == before
    session.set_corners(1, rectangle_corners(20, 20, 90, 90))
    session.approve(1)
    again = session.export()
    assert written == [session.items[1].source.name]
    assert (again.exported, again.kept) == (4, 3) and "Of these, 3 had not changed" in str(again)
    after = content(first.out_dir)
    assert {name for name in before if before[name] != after[name]} == {
        session.items[1].new_file,
        "regions.csv",
        *({"fans.csv"} & {*before}),
    }


@pytest.mark.parametrize(
    "change", ["nothing", "a region", "an option", "without loss", "a file of the series", "a patient less"]
)
def test_what_stays_is_what_would_be_written(change, scans, written):
    """The tables, the report and the summary as well."""
    options = {"model"}
    approved(scans).export(options=options)
    if change == "a file of the series":  # so the others get other numbers
        dicom(scans / "1.dcm", 1, **SERIES, InstanceNumber=1)
    session = approved(scans)  # after a new start
    if change == "a region":
        session.set_corners(0, rectangle_corners(20, 20, 90, 90))
        session.approve(0)
    if change == "a patient less":
        session.skip(next(i for i, item in enumerate(session.items) if item.source.name == "other.dcm"))
    options |= {"an option": {"sex"}, "without loss": {LOSSLESS}}.get(change, set())
    written.clear()
    some = session.export(options=options)
    assert some.kept == some.exported - len(written)
    # An option counts for all files; the number of a file, for those of its series
    assert len(written) == {"a region": 1, "an option": 4, "without loss": 4, "a file of the series": 3}.get(change, 0)
    kept = content(some.out_dir)
    touch(session)
    every = session.export(options=options)
    assert not every.kept and every.fields == some.fields and content(every.out_dir) == kept
    if change in ("an option", "without loss"):
        return
    said = str(some).replace(f" Of these, {some.kept} had not changed since the last time and were kept.", "")
    if change != "a patient less":  # the first export after it says that a copy was removed
        assert str(every) == said


def test_another_version_of_the_program_writes_every_copy_again(scans, written, monkeypatch):
    session = approved(scans)
    session.export()
    monkeypatch.setattr(clean_copies, "__version__", "9.9.9")
    written.clear()
    assert not session.export().kept and len(written) == 4


def test_a_copy_that_somebody_changed_is_not_taken_for_ours(scans, written):
    session = approved(scans)
    out_dir = session.export().out_dir
    changed = session.items[0].new_file
    with (out_dir / changed).open("ab") as file:
        file.write(b"Testcase")
    written.clear()
    done = session.export()
    assert len(written) == 1 and done.kept == 3 and "changed after export" in str(done)
    assert session.items[0].new_file != changed


def test_the_tables_of_many_files_are_compared_at_once(tmp_path):
    """With 20,000 files, this took 8 seconds, in every saving and before the header of any file was shown."""
    rows = [{"new_file": f"patient{n:06d}_a.png", "clean_folder": "clean"} for n in range(20_000)]
    lines = [f"{row['new_file']},patient000001" for row in rows]
    (tmp_path / PATIENTS_FILE).write_text("\n".join(["file,patient", *lines]))
    begins = time.perf_counter()
    assert not _listed_by_others(tmp_path, "clean", rows)
    assert time.perf_counter() - begins < 2


# ---- what the page says


def test_a_copy_of_a_skipped_file_is_told_after_a_new_start(scans):
    """The next day, a skipped file was called "excluded from the output" while its copy was still there."""
    page = CleanPage(approved(scans))
    assert not any(page._short(i)["copied"] for i in range(4))
    page.save()
    page.close()
    page = CleanPage(approved(scans))
    assert all(page._short(i)["copied"] for i in range(4))
    page.skip(0)
    page.save()
    assert [page._short(i)["copied"] for i in range(4)] == [False, True, True, True]
    page.close()


def test_the_check_calls_a_file_as_the_review_does(tmp_path):
    """It counted the files in the output folder, so its "file 4" was another one in the review: somebody looked at a
    wrong file, saw nothing, and shared the one with the name."""
    for n in range(5):
        photo(tmp_path / "scans" / f"patient{n:02d}_a.png", n)
    page = CleanPage(approved(tmp_path / "scans"))
    page.save()
    folder = page.last_search.folder
    when(lambda: page.searched()["over"])
    screen = cv2.putText(np.zeros((200, 400), np.uint8), "DOE JANE", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 230, 2)
    for item in page.session.items:
        clean = (folder / item.new_file).read_bytes()
        cv2.imwrite(str(folder / item.new_file), screen)
        found = find_patient_details(folder, numbers=page.last_search.numbers)
        assert f"file {item.number} ({item.new_file})" in str(found) and str(found).count("(patient") == 1
        (folder / item.new_file).write_bytes(clean)
    shutil.copy(folder / page.session.items[0].new_file, folder / "Testcase_Anna.png")  # nobody has reviewed this one
    found = str(find_patient_details(folder, numbers=page.last_search.numbers))
    assert "***_***.png" in found and "file " not in found.split("(***_***")[0].split("\n")[-1]


# ---- a check that is cut off


@pytest.fixture
def held(monkeypatch) -> Iterator[Callable[[int], None]]:
    """The check looks at a file only after `held(n)` lets it look at n more."""
    may_go_on, really = threading.Semaphore(0), privacy_check._details

    def details(*asked):
        assert may_go_on.acquire(timeout=60)
        yield from really(*asked)

    monkeypatch.setattr(privacy_check, "_details", details)
    yield may_go_on.release
    may_go_on.release(1000)


def folder_of_photos(place: Path, n: int = 3) -> Path:
    for k in range(n):
        photo(place / f"patient{k:02d}_a.png", k)
    return place


def test_a_saving_that_is_refused_ends_no_check(tmp_path, held):
    """The window said "2 of 11" forever, because the check had been stopped for new copies that never came."""
    page = CleanPage(approved(folder_of_photos(tmp_path / "scans")))
    page.save()
    table = page.last_search.folder / PATIENTS_FILE
    before = table.read_bytes()
    table.write_text("file,patient,note\n")
    with pytest.raises(DataError, match="columns other than file and patient"):
        page.save()
    table.write_bytes(before)
    held(1000)
    when(lambda: page.searched()["over"])
    assert page.searched()["clean"]


def test_the_check_of_another_folder_goes_on_and_is_told(tmp_path, held):
    """After saving folder B, nobody heard of the check of folder A again."""
    first, second = (folder_of_photos(tmp_path / name / "scans") for name in "AB")
    with Server(StartPage()) as server:
        page = Browser(server)
        for folder in (first, second):
            page.send("clean", folder=str(folder))
            page.load()
            when(lambda: page.get("state")["complete"])
            for i in range(3):
                server.page.session.approve(i)
            page.send("save")
            if folder == first:
                (tmp_path / "A" / "clean_files" / "Testcase_Anna.txt").write_text("a name")
                page.send("save")  # and the check begins again, now with this file
                page.send("leave")
                page.load()
        assert not page.get("searched")["over"]
        held(1000)
        when(lambda: page.get("searched")["over"])
        said = page.get("searched")
        assert not said["clean"] and str(tmp_path / "A" / "clean_files") in said["found"]
        assert "files that are not images" in said["found"] and "no findings" in said["found"]
    assert '"open": null' in (first / PRIVATE_FOLDER / CHECKED_FILE).read_text()
    assert '"open": null' in (second / PRIVATE_FOLDER / CHECKED_FILE).read_text()


def test_a_check_that_ended_with_the_app_goes_on_the_next_time(tmp_path, held, monkeypatch):
    """Nothing said that the copies had never been checked to the end."""
    folder, looked_at, really = folder_of_photos(tmp_path / "scans", 8), [], privacy_check.text_in_frames
    monkeypatch.setattr(privacy_check, "text_in_frames", lambda each: looked_at.append(len(each)) or really(each))
    page = CleanPage(approved(folder))
    page.save()
    held(6)
    when(lambda: page.searched()["done"] == 6)
    already = len(looked_at)
    page.close()
    held(1000)
    page.last_search._thread.join()
    looked_at.clear()
    page = CleanPage(approved(folder))
    assert not page.searched()
    page.news(0)  # all files are here
    when(lambda: page.searched()["over"])
    assert page.searched()["clean"] and already >= 3 and len(looked_at) == 8 - already  # none of them twice
    page.close()
    page = CleanPage(approved(folder))
    page.news(0)
    assert not page.searched()  # it was told
    page.close()


def test_a_check_goes_on_without_the_search_for_text_if_that_is_off_now(tmp_path, held, monkeypatch):
    folder = folder_of_photos(tmp_path / "scans")
    page = CleanPage(approved(folder))
    page.save()
    page.close()
    page = CleanPage(approved(folder, remove_text=False))
    monkeypatch.setattr(privacy_check, "text_in_frames", lambda _: pytest.fail("this was switched off"))
    held(1000)
    page.news(0)
    when(lambda: page.searched()["over"])
    assert page.searched()["clean"] and not page.searched()["text"]
    page.close()


def test_the_list_of_checked_copies_is_private(tmp_path):
    page = CleanPage(approved(folder_of_photos(tmp_path / "scans")))
    page.save()
    when(lambda: page.searched()["over"])
    shutil.copy(tmp_path / "scans" / PRIVATE_FOLDER / CHECKED_FILE, page.last_search.folder / "a.json")
    assert "THE PRIVATE LIST" in str(find_patient_details(page.last_search.folder))


def test_copies_of_other_input_folders_are_searched_once(tmp_path, monkeypatch):
    """Whoever added 24 files to a study with 20,000 copies waited until all of these were searched again."""
    out, looked_at, really = tmp_path / "study", [], privacy_check.text_in_frames
    monkeypatch.setattr(privacy_check, "text_in_frames", lambda each: looked_at.append(1) or really(each))
    for name, count, seed in (("one", 5, 0), ("two", 2, 50)):
        for k in range(count):
            photo(tmp_path / name / f"{k}.png", seed + k)
        looked_at.clear()
        page = CleanPage(approved(tmp_path / name), out)
        page.save()
        when(lambda page=page: page.searched()["over"])
        assert page.searched()["total"] == {"one": 5, "two": 7}[name] + len([*out.glob("*.csv")])
        assert len(looked_at) == count
        page.close()
    known = (tmp_path / "two" / PRIVATE_FOLDER / CHECKED_FILE).read_text()
    assert known.count(" .png") == 2  # the private folder holds only what it adds


def test_saving_again_does_not_read_the_headers_of_what_stays(scans, monkeypatch):
    """With 20,000 files, that took most of a minute."""
    session = approved(scans)
    first = session.export()
    monkeypatch.setattr(clean_copies, "_as_written", lambda *_: pytest.fail("this is known"))
    monkeypatch.setattr(privacy_check, "_held", lambda *_: pytest.fail("this is known"))
    again = session.export()
    assert again.kept == 4 and again.fields == first.fields and again.notes == first.notes
