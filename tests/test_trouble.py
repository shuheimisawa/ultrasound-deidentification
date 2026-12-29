"""Trouble around the program: a full disk, folders without rights, files that change, break off or are not there."""

from __future__ import annotations

import csv
import errno
import logging
import os
import stat
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.encaps import encapsulate, generate_frames
from pydicom.uid import MPEG4HP41, ImplicitVRLittleEndian, JPEGBaseline8Bit, RLELossless

from synthetic import write_dicom
from test_cleaning import touch
from ultrasound_deidentification import clean_copies, deidentify, files, originals
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.folders import look_at
from ultrasound_deidentification.clean_copies import write_video
from ultrasound_deidentification.deidentify import Session, check_folder, load_files
from ultrasound_deidentification.files import DataError, read_dicom, read_pixels
from ultrasound_deidentification.item import APPROVED
from ultrasound_deidentification.originals import FileProblem, ordinary_files
from ultrasound_deidentification.tables import locked, write_table
from ultrasound_deidentification.who_is_who import KEY_FILE, PRIVATE_FOLDER, uid_key

needs_rights = pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0, reason="needs folders that this user may not open"
)


def grain(seed: int = 0, shape: tuple[int, int] = (120, 160)) -> np.ndarray:
    return cv2.GaussianBlur(np.random.default_rng(seed).integers(50, 200, shape, np.uint8), (0, 0), 1.5)


def photo(path: Path, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", grain(seed))[1].tofile(path)
    return path


def approved(folder: Path) -> Session:
    session = load_files(folder)
    for i in range(len(session.items)):
        session.keep_whole_image(i)
        session.approve(i)
    return session


def pictures_in(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.glob("*.png")}


# The disk


@pytest.mark.parametrize("told", [True, False], ids=["it is said", "nobody says so"])
def test_a_full_disk_costs_no_clean_file(told, monkeypatch, tmp_path):
    for seed in range(3):
        photo(tmp_path / f"scans/{seed}.png", seed)
    session = approved(tmp_path / "scans")
    out_dir = session.export().out_dir
    before, withdrawn = pictures_in(out_dir), session.items[2].new_file
    session.skip(2)
    touch(session)
    really_write, calls = clean_copies._write, count()

    def is_full(*_, **__):
        raise OSError(errno.ENOSPC if told else errno.EDQUOT, "no space", "/home/Mustermann")

    def write(*args):
        if next(calls) == 1:
            if told:
                is_full()
            raise FileProblem("it was not written completely")  # all that OpenCV lets us know
        return really_write(*args)

    monkeypatch.setattr(clean_copies, "_write", write)
    monkeypatch.setattr(tempfile, "TemporaryFile", is_full)
    with pytest.raises(DataError, match="^The disk is full, so no new file was written") as error:
        session.export()
    monkeypatch.undo()
    assert "Mustermann" not in str(error.value)
    assert before.keys() - pictures_in(out_dir).keys() == {withdrawn}  # a withdrawn one goes, whatever happens
    assert not list(out_dir.glob(".*"))
    assert session.export().exported == 2 and pictures_in(out_dir).items() <= before.items()


def test_a_full_disk_while_the_tables_are_written(monkeypatch, tmp_path):
    photo(tmp_path / "scans/a.png")
    session = approved(tmp_path / "scans")
    out_dir = session.export().out_dir
    before = pictures_in(out_dir)

    def is_full(*_):
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(clean_copies, "write_table", is_full)
    with pytest.raises(DataError, match="^The disk is full"):
        session.export()
    assert pictures_in(out_dir) == before


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "no space"), DataError("Close it in Excel.")])
def test_tables_that_fail_after_the_copies_are_there(error, monkeypatch, tmp_path):
    """Once, it was said that no file had been written, and nobody searched the copies for names."""
    photo(tmp_path / "scans/a.png")
    page = CleanPage(approved(tmp_path / "scans"))
    out_dir, really_write, calls = tmp_path / "clean_files", clean_copies.write_patients, count()

    def write(*args):
        if next(calls) == 2:
            raise error
        really_write(*args)

    monkeypatch.setattr(clean_copies, "write_patients", write)
    said = page.save()
    assert said["written"] == len(pictures_in(out_dir)) == 1 and page.last_search
    assert "CAUTION: the files were written, but not patients.csv." in said["summary"]
    assert "CAUTION" not in page.save()["summary"] and "patient" in (out_dir / "patients.csv").read_text()


def test_copies_that_the_private_table_does_not_know_are_told(tmp_path):
    photo(tmp_path / "scans/a.png")
    session = approved(tmp_path / "scans")
    assert "removed" not in str(session.export())
    (tmp_path / "scans" / PRIVATE_FOLDER / KEY_FILE).unlink()
    summary = str(approved(tmp_path / "scans").export(tmp_path / "clean_files"))
    assert "also holds 1 copy of 1 patient from other input folders, or from before PRIVATE_do_not_share was" in summary


def test_a_private_table_of_an_earlier_version(tmp_path):
    for seed in range(2):
        photo(tmp_path / f"scans/{seed}.png", seed)
    session = approved(tmp_path / "scans")
    done = session.export()
    with done.key_file.open(newline="", encoding="utf-8-sig") as file:
        rows = [row[:-2] for row in csv.reader(file)]  # without the fingerprints of the approval and of the copy
    with done.key_file.open("w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerows(rows)
    names = [item.new_file for item in session.items]
    session.skip(0)
    assert session.export().exported == 1 and set(pictures_in(done.out_dir)) == {names[1]}


def test_an_original_that_cannot_be_read_costs_no_clean_file(tmp_path):
    for seed in range(2):
        photo(tmp_path / f"scans/{seed}.png", seed)
    session = approved(tmp_path / "scans")
    before = pictures_in(session.export().out_dir)
    (tmp_path / "scans/0.png").unlink()  # such as when a network drive is gone for a moment
    done = session.export()
    assert done.exported == 1 and pictures_in(done.out_dir) == before
    assert "file 1 (0.png): it no longer exists" in str(
        done
    ) and "1 de-identified file of an earlier export was retained" in str(done)


def test_the_warnings_of_a_library_stay_silent_until_the_last_thread_is_done():
    end = time.monotonic() + 60
    while originals.quiet._users and time.monotonic() < end:  # a thread of the test before can still be at work
        time.sleep(0.01)
    log = logging.getLogger("pydicom")
    before, first, second = log.level, originals.quiet, originals.quiet
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        first.__enter__()
        second.__enter__()
        first.__exit__(None, None, None)
        warnings.warn("Invalid value: Testcase", stacklevel=1)  # the second one is still at work
        assert not heard and not log.isEnabledFor(logging.CRITICAL)
        second.__exit__(None, None, None)
        warnings.warn("something else", stacklevel=1)
        assert len(heard) == 1 and log.level == before


def test_a_power_cut_leaves_the_old_or_the_new_table(monkeypatch, tmp_path):
    # What was written has to be on the disk before the new table takes the place of the old one
    steps = []
    really_sync, really_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda file: steps.append("on the disk") or really_sync(file))
    monkeypatch.setattr(os, "replace", lambda *paths: steps.append("replaced") or really_replace(*paths))
    write_table(tmp_path / "a.csv", ("file",), [{"file": "x"}])
    photo(tmp_path / "scans/a.png")
    load_files(tmp_path / "scans").remember_decisions()  # what was decided, and what was found
    uid_key(tmp_path)
    assert steps == ["on the disk", "replaced"] * 4
    assert not [*tmp_path.rglob("*.tmp")]


# Rights


@needs_rights
def test_whatever_cannot_be_opened_is_told(tmp_path):
    folder = tmp_path / "scans"
    for name in (
        "a.png",
        "Mustermann_ward/b.png",
        "Muster_ward/c.png",
        "locked.png",
        ".hidden.png",
        "._a.png",
        ".git/config",
    ):
        photo(folder / name)
    (folder / "gone.png").symlink_to(tmp_path / "nowhere.png")
    os.mkfifo(folder / "pipe.png")  # opening it would wait forever
    shut = {folder / "Mustermann_ward": 0o000, folder / "Muster_ward": 0o444, folder / "locked.png": 0o000}
    for path, rights in shut.items():
        path.chmod(rights)
    try:
        session = load_files(folder)
    finally:
        for path in shut:
            path.chmod(0o755)
    assert [item.source.name for item in session.items] == ["a.png"]
    closed = "access denied, so its contents are missing here"
    assert [str(problem) for problem in session.problems] == [
        "file 2 (***.png): it is a link to a missing file",
        "file 3 (***.png): access denied",
        "file 4 (***.png): it is not a regular file",
        f"folder ***_***: {closed}",
        f"folder ***_***: {closed}",
    ]
    assert any(note.startswith("1 hidden scan was excluded") for note in session.notes)


@needs_rights
def test_the_list_of_a_folder_tells_the_same_files_as_the_files_themselves(tmp_path):
    """Links are followed to a file, wherever it is, and nothing is taken for a file that is none."""
    folder, elsewhere = tmp_path / "scans", photo(tmp_path / "elsewhere/a.png")
    photo(folder / "inside/b.png")
    for name, target in {
        "file.png": elsewhere,
        "folder": elsewhere.parent,
        "gone": tmp_path / "nowhere",
        "circle": folder / "circle",
    }.items():
        (folder / name).symlink_to(target)
    os.mkfifo(folder / "pipe")
    photo(folder / "c.png")
    names = {path.name for path in folder.iterdir()}
    assert ordinary_files(folder) == {name for name in names if os.path.isfile(folder / name)} == {"file.png", "c.png"}
    assert ordinary_files(tmp_path / "nowhere") == set()
    assert [path.name for path in originals.look_into(folder).others] == ["circle", "gone", "pipe"]
    assert look_at(folder).in_words == "3 images" and look_at(folder).files is not None


def test_the_summary_lists_what_nobody_could_review(tmp_path):
    """It said that nothing was left out, although files of the folder were missing among the copies."""
    folder = photo(tmp_path / "scans/a.png").parent
    (folder / "mustermann.dcm").write_bytes(b"no DICOM")
    (folder / "smithson.txt").write_text("a note")
    said = str(approved(folder).export()).split("\n")
    assert said[1:4] == [
        "NOT written: 0 skipped files, 0 files not yet reviewed, and 2 files that cannot be processed:",
        "  file 2 (***.dcm): it has the name of a DICOM file but no DICOM header",
        "  file 3 (***.txt): this file format is not supported. Export the examination as DICOM, PNG or MP4",
    ]


def test_a_file_that_needs_more_memory_than_there_is_says_so(monkeypatch, tmp_path):
    """It was listed as a file that may be damaged, which sends people looking for a fault that is not there."""

    def too_large(*_: object, **__: object) -> None:
        raise MemoryError

    photo(tmp_path / "scans/a.png")
    write_dicom(tmp_path / "scans/b.dcm", np.stack([grain(0)]), "Testcase^Anna", "4711", "19500201", "F")
    monkeypatch.setattr(files, "_read_photo", too_large)
    monkeypatch.setattr(files, "_gather", too_large)  # the frames of a DICOM file
    session = load_files(tmp_path / "scans")
    assert [problem.what for problem in session.problems] == [
        "this computer has too little free memory for it. Close other programs, and load the folder again"
    ] * 2


def test_a_recording_that_would_fill_the_memory_is_refused_before_it_is_read(monkeypatch, tmp_path):
    """The system ended the program in the middle of a folder: ten minutes in color take 17 GB when they are open."""
    (tmp_path / "scans").mkdir()
    for name, n_frames in (("long", 5), ("short", 4)):
        frames = np.stack([grain(n) for n in range(n_frames)])
        write_dicom(tmp_path / f"scans/{name}.dcm", frames, "Testcase^Anna", "4711", "19500201", "F")
    monkeypatch.setattr(originals, "LONGEST", 4 * 120 * 160)
    monkeypatch.setattr(
        originals, "read_dicom", lambda path, **how: read_dicom(path, **how) if "short" in path.name else 1 / 0
    )
    session = load_files(tmp_path / "scans")
    assert [item.source.name for item in session.items] == ["short.dcm"]
    (problem,) = session.problems
    assert problem.what.startswith("it is too long for the memory of this computer")


def test_a_video_without_its_length_cannot_fill_the_memory(monkeypatch, tmp_path):
    """Browsers record videos that do not say how long they are. The limit did not hold for them."""
    path = tmp_path / "scans/a.webm"
    path.parent.mkdir()
    video = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"VP80"), 25, (160, 120))
    for seed in range(20):
        video.write(cv2.cvtColor(grain(seed), cv2.COLOR_GRAY2BGR))
    video.release()
    content = path.read_bytes()
    assert content.count(b"\x44\x89\x88") == 1  # the field with the length. 0xEC is the one for "nothing"
    path.write_bytes(content.replace(b"\x44\x89\x88", b"\xec\x89\x88"))
    assert originals.size_when_open(path, "video") == 0
    (item,) = load_files(path.parent).items
    assert item.n_frames == 20
    monkeypatch.setattr(originals, "LONGEST", 10 * 120 * 160 * 3)
    (problem,) = load_files(path.parent).problems
    assert problem.what.startswith("it is too long for the memory of this computer: its images take more than")


def test_a_video_in_a_dicom_file_that_is_longer_than_it_says_cannot_fill_the_memory(monkeypatch, tmp_path):
    video = tmp_path / "a.mp4"
    write = cv2.VideoWriter(str(video), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), 25, (160, 120))
    for seed in range(20):
        write.write(cv2.cvtColor(grain(seed), cv2.COLOR_GRAY2BGR))
    write.release()
    path = tmp_path / "scans/a.dcm"
    path.parent.mkdir()
    write_dicom(path, np.stack([grain(0)]), "Testcase^Anna", "4711", "19500201", "F")
    file = pydicom.dcmread(path)
    file.file_meta.TransferSyntaxUID = MPEG4HP41
    file.SamplesPerPixel, file.PhotometricInterpretation, file.PlanarConfiguration = 3, "YBR_PARTIAL_420", 0
    file.PixelData = encapsulate([video.read_bytes()])
    file["PixelData"].is_undefined_length = True
    file.save_as(path)
    (item,) = load_files(path.parent).items
    assert item.n_frames == 20
    monkeypatch.setattr(originals, "LONGEST", 10 * 120 * 160 * 3)
    (problem,) = load_files(path.parent).problems
    assert problem.what.startswith("it is too long for the memory of this computer: its images take more than")


def test_a_list_in_the_field_of_a_number_does_not_fill_the_memory(tmp_path):
    """Python repeats a list that is multiplied: 13 numbers instead of one took more than 4 GB."""
    path = tmp_path / "scans/a.dcm"
    path.parent.mkdir()
    write_dicom(path, np.stack([grain(0)]), "Testcase^Anna", "4711", "19500201", "F")
    header = pydicom.dcmread(path)
    header.SamplesPerPixel = [1, 2, 3]
    header.save_as(path)
    with pytest.raises(TypeError):
        originals.size_when_open(path, "DICOM")
    (problem,) = load_files(path.parent).problems
    assert "Anna" not in problem.what


@pytest.mark.parametrize("said", [(640, 480, -9e18), (-1, -1, 30), (640, 480, np.nan), (640, 480, np.inf), (0, 0, 0)])
def test_a_video_that_does_not_say_how_long_it_is_takes_the_usual_room(said, monkeypatch, tmp_path):
    """A negative size made room for files that did not fit, and the next file waited forever after one that is NaN."""

    class Video:
        def __init__(self, *_: object):
            self.left = list(said)

        def get(self, _: int) -> float:
            return self.left.pop(0)

        def release(self) -> None:
            pass

    path = tmp_path / "a.mp4"
    path.write_bytes(b"")
    monkeypatch.setattr(originals.cv2, "VideoCapture", Video)
    assert originals.size_when_open(path, "video") == 0 and deidentify._memory(path) == deidentify.A_PHOTO


@needs_rights
def test_a_folder_that_nobody_may_open(tmp_path):
    folder = photo(tmp_path / "scans/a.png").parent
    folder.chmod(0o300)
    try:
        with pytest.raises(DataError, match="^Access to this folder is denied"):
            load_files(folder)
    finally:
        folder.chmod(0o755)


@needs_rights
def test_a_folder_inside_one_that_nobody_may_open(tmp_path):
    """Before Python 3.14, it was an unexpected error."""
    folder = photo(tmp_path / "ward/scans/a.png").parent
    folder.parent.chmod(0o600)
    try:
        with pytest.raises(DataError, match="^Access to this folder is denied"):
            load_files(folder)
    finally:
        folder.parent.chmod(0o755)
    with pytest.raises(DataError, match="^This is a file"):
        load_files(folder / "a.png")
    with pytest.raises(DataError, match="^The folder does not exist"):
        load_files(folder / "b")


@needs_rights
def test_a_place_where_nothing_can_be_saved_is_refused_before_the_work_begins(tmp_path):
    folder = photo(tmp_path / "ward/scans/a.png").parent
    assert check_folder(folder) == ""
    (folder / PRIVATE_FOLDER).mkdir()
    for shut, said in (
        (folder, "This folder is read-only"),
        (folder.parent, "The new files are saved next to this folder"),
        (folder / PRIVATE_FOLDER, "Another user has de-identified this folder"),
    ):
        shut.chmod(0o555)
        try:
            with pytest.raises(DataError, match=f"^{said}"):
                check_folder(folder)
        finally:
            shut.chmod(0o755)


@pytest.mark.skipif(os.name == "nt", reason="Windows has other rights")
@pytest.mark.parametrize(
    "of_the_scans, of_the_folder, of_the_table",
    [
        ((0o600, 0o644), 0o755, 0o700),  # one of them is only for its owner
        ((0o644, 0o644), 0o755, 0o750),
        ((0o664, 0o664), 0o2775, 0o2770),  # the folder of a group that works together
    ],
)
def test_the_private_table_is_only_for_those_who_can_read_the_scans(
    of_the_scans, of_the_folder, of_the_table, tmp_path
):
    folder = tmp_path / "scans"
    for seed, rights in enumerate(of_the_scans):
        photo(folder / f"{seed}.png", seed).chmod(rights)
    folder.chmod(of_the_folder)
    session = approved(folder)
    session.remember_decisions()
    assert stat.S_IMODE((folder / PRIVATE_FOLDER).stat().st_mode) == of_the_table
    assert session.export().key_file == folder / PRIVATE_FOLDER / KEY_FILE


def rights_of(folder: Path) -> int:
    return stat.S_IMODE(folder.stat().st_mode)


@pytest.mark.skipif(os.name == "nt", reason="Windows has other rights")
@pytest.mark.parametrize(
    "closed, at_the_end",
    [("", 0o750), ("ward/b.png", 0o700), ("ward", 0o700), ("broken.png", 0o700), (".hidden.png", 0o750)],
)
def test_a_private_table_is_only_for_the_user_until_all_scans_are_there(closed, at_the_end, tmp_path):
    """The app makes this folder before the first file is open. It was open to a group that could not read the scans."""
    folder = photo(tmp_path / "scans/a.png").parent
    photo(folder / "ward/b.png", 1)
    photo(folder / ".hidden.png", 2)
    (folder / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    for path in (folder, folder / "ward"):
        path.chmod(0o750)
    for path in folder.rglob("*.png"):
        path.chmod(0o640)
    if closed:
        (folder / closed).chmod(0o700)
    files = load_files(folder).items
    session = Session(folder, to_come=len(files))
    session.remember_decisions()
    for item in files:
        assert rights_of(folder / PRIVATE_FOLDER) == 0o700
        session.arrived(item)
        session.skip(0)
    assert rights_of(folder / PRIVATE_FOLDER) == 0o700
    session.complete([], [])
    assert rights_of(folder / PRIVATE_FOLDER) == at_the_end


@pytest.mark.skipif(os.name == "nt", reason="Windows has other rights")
def test_the_rights_that_a_person_gave_the_private_folder_stay(tmp_path):
    folder = photo(tmp_path / "scans/a.png").parent
    folder.chmod(0o750)
    private = folder / PRIVATE_FOLDER
    private.mkdir()
    private.chmod(0o700)  # in an earlier session
    approved(folder).remember_decisions()
    assert rights_of(private) == 0o700
    private.rename(tmp_path / "away")
    session = Session(folder, to_come=0)
    session.remember_decisions()
    private.chmod(0o710)  # while the files arrive
    session.arrived(load_files(folder).items[0])
    session.complete([], [])
    assert rights_of(private) == 0o710


@needs_rights
def test_a_private_folder_elsewhere_is_not_open_to_a_group_that_cannot_reach_the_scans(tmp_path):
    folder = photo(tmp_path / "home/scans/a.png").parent
    folder.chmod(0o755)
    folder.parent.chmod(0o700)
    approved(folder).export(keys_dir=tmp_path / "keys")
    assert rights_of(tmp_path / "keys") == 0o700
    folder.parent.chmod(0o755)
    approved(folder).export(keys_dir=tmp_path / "other_keys")
    assert rights_of(tmp_path / "other_keys") == 0o750


# Files


def test_a_file_that_is_exchanged_while_it_is_read(monkeypatch, tmp_path):
    original = photo(tmp_path / "scans/a.png")
    session, digest_of = approved(tmp_path / "scans"), originals.digest_of

    def and_then_it_changes(path: Path) -> str:
        found = digest_of(path)
        if path == original:
            photo(original, 5)
        return found

    for module in (originals, deidentify):
        monkeypatch.setattr(module, "digest_of", and_then_it_changes)
    done = session.export()
    assert done.exported == 0 and "it changed while being read" in str(done)
    assert "it changed while being read" in str(load_files(tmp_path / "scans").problems)


def test_two_programs_that_decide_at_the_same_moment(tmp_path):
    for seed in range(20):
        photo(tmp_path / f"scans/{seed:02d}.png", seed)
    both = [load_files(tmp_path / "scans") for _ in range(2)]
    for session in both:
        session.remember_decisions()

    def decide(session: Session, first: int) -> None:
        for i in range(first, 20, 2):
            session.keep_whole_image(i)
            session.approve(i)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(decide, both, (0, 1)))
    later = load_files(tmp_path / "scans")
    assert later.remember_decisions() == 20


@pytest.mark.parametrize("then", ["another decision", "the export", "the end"])
def test_decisions_wait_while_another_program_writes_its_own(then, monkeypatch, tmp_path):
    """After two seconds, they were written although the other program had the lock, over what it was writing."""
    monkeypatch.setattr("ultrasound_deidentification.session.locked", lambda path, patience: locked(path))
    folder = photo(tmp_path / "scans/a.png").parent
    photo(folder / "b.png", 1)
    session = load_files(folder)
    session.remember_decisions()
    session.keep_whole_image(0)
    before = session._decisions.read()
    with locked(session._decisions.path.with_name("PRIVATE_review_decisions.lock")) as is_theirs:
        assert is_theirs
        session.approve(0)
        assert session.unsaved and session._decisions.read() == before
        assert "could not be saved" in str(session.export())
    if then == "another decision":
        session.skip(1)
    elif then == "the export":
        assert "could not be saved" not in str(session.export())
    else:
        session.stop()
    assert not session.unsaved
    later = load_files(folder)
    later.remember_decisions()
    assert later.items[0].status == APPROVED


def test_one_file_has_one_number_everywhere(tmp_path):
    folder = tmp_path / "scans"
    for seed, name in enumerate(("Mustermann_a.png", "Mustermann_b.png", "Mustermann_c.png", "Mustermann_d.png")):
        photo(folder / name, seed)
    (folder / "Mustermann_b.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    session = approved(folder)
    page = CleanPage(session)
    assert [each["old"][:6] for each in page.state()["files"].values()] == ["file 1", "file 3", "file 4"]
    assert "file 2" in page.state()["problems"][0]
    photo(folder / "Mustermann_d.png", 9)
    assert [finding.file[:6] for finding in session.export().failed] == ["file 4"]
    (folder / "Mustermann_c.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    with pytest.raises(DataError, match="cannot be displayed: it was changed after loading") as error:
        page.open(1)
    assert "Mustermann" not in str(error.value)


def test_a_recording_that_was_cut_off_is_told(tmp_path):
    path = tmp_path / "scans/video.avi"
    path.parent.mkdir()
    write_video(path, np.stack([np.stack([grain(seed)] * 3, -1) for seed in range(30)]), 25)
    assert not read_pixels(path).warning
    content = path.read_bytes()
    path.write_bytes(content[: len(content) * 6 // 10])
    item = load_files(path.parent).items[0]
    assert 10 < item.n_frames < 20 and f"should contain 30 frames, but only {item.n_frames} could be read" in str(
        item.notes
    )
    assert "1 file with fewer frames than specified" in str(approved(path.parent).export())


@pytest.mark.parametrize("compressed", [False, True])
def test_a_dicom_file_that_was_cut_off_says_so(compressed, tmp_path):
    path = tmp_path / "scans/video.dcm"
    path.parent.mkdir()
    write_dicom(path, np.stack([grain(seed) for seed in range(3)]), "Doe^Jane", "1", "19700102", "F")
    if compressed:
        file = pydicom.dcmread(path)
        file.compress(RLELossless)
        file.save_as(path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size * 6 // 10])
    assert "The file was probably truncated during copying" in str(load_files(path.parent).problems)


@pytest.mark.parametrize("coding", ["none", "implicit", "run lengths", "JPEG", "JPEG in parts"])
def test_a_dicom_file_with_more_frames_than_it_says(coding, tmp_path):
    path, frames = tmp_path / "scans/video.dcm", np.stack([grain(seed) for seed in range(3)])
    path.parent.mkdir()
    write_dicom(path, frames, "Doe^Jane", "1", "19700102", "F")
    file = pydicom.dcmread(path)
    if coding == "implicit":
        file.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        file.save_as(path, implicit_vr=True)
        file = pydicom.dcmread(path)
    elif coding == "run lengths":
        file.compress(RLELossless)
        file.PixelData = encapsulate(list(generate_frames(file.PixelData, number_of_frames=3)), has_bot=False)
    elif coding.startswith("JPEG"):
        file.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
        pictures = [cv2.imencode(".jpg", frame)[1].tobytes() for frame in frames]
        file.PixelData = encapsulate(pictures, fragments_per_frame=1 + (coding == "JPEG in parts"), has_bot=False)
        file["PixelData"].is_undefined_length = True
    file.save_as(path)
    if coding != "JPEG in parts":  # without the table of where they start, pydicom cannot tell these frames apart
        assert len(read_pixels(path).frames) == 3 and not read_pixels(path).warning
    file.NumberOfFrames = 1
    file.save_as(path)
    item = load_files(path.parent).items[0]
    assert item.n_frames == 1 and "contains 3 frames, but its header specifies 1" in str(item.notes)


def test_a_picture_that_moves_is_refused(tmp_path):
    frames = [Image.fromarray(grain(seed)) for seed in range(3)]
    (tmp_path / "scans").mkdir()
    frames[0].save(tmp_path / "scans/moves.png", save_all=True, append_images=frames[1:], duration=40)
    session = load_files(tmp_path / "scans")
    assert not session.items and "it contains several images" in str(session.problems)
