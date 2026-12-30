"""The way from the originals to the clean folder: who is who, what a person decided, what may be left behind."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
import shutil
import sys
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pydicom.data
import pytest
from pydicom.encaps import encapsulate
from pydicom.uid import MPEG2MPML

import synthetic
from synthetic import write_dicom
from ultrasound_deidentification import clean_copies, deidentify, find_area, search, tables
from ultrasound_deidentification._slicer.dicom_header import Copy, write_clean_dicom
from ultrasound_deidentification.clean_copies import (
    OUTPUT_LOCK,
    UNFINISHED,
    _alone_in,
    _only_export,
    _verify,
    usual_folder,
    withdrawn_copies,
    write_video,
)
from ultrasound_deidentification.config import Fan
from ultrasound_deidentification.deidentify import (
    APPROVED,
    FAN,
    POINTED,
    RECTANGLE,
    SKIPPED,
    TO_REVIEW,
    WHOLE,
    Session,
    load_files,
)
from ultrasound_deidentification.files import DataError, read_pixels
from ultrasound_deidentification.geometry import read_fans, render_fan
from ultrasound_deidentification.item import FAILED
from ultrasound_deidentification.originals import FileProblem
from ultrasound_deidentification.output_folders import FOLDERS_FILE
from ultrasound_deidentification.privacy_check import field_report, find_patient_details
from ultrasound_deidentification.search import FOUND_FILE
from ultrasound_deidentification.session import _read_decisions
from ultrasound_deidentification.tables import listed_as, read_rows, write_table
from ultrasound_deidentification.text_search import text_in_frames
from ultrasound_deidentification.who_is_who import (
    KEY_COLUMNS,
    KEY_FILE,
    NOT_OURS,
    PRIVATE_FOLDER,
    REMOVED,
    UID_KEY_FILE,
    WRITTEN,
    claim_copies,
    copies_in,
    patient_table,
    read_keys,
    table_notes,
)

FAN_THERE = Fan(160, 10, -0.6, 0.6, 5, 200)


def picture(seed: int = 0, brightness: int = 90) -> np.ndarray:
    """A small screen with a fan and nothing written on it."""
    grain = np.random.default_rng(seed).integers(brightness - 40, brightness + 40, (240, 320), np.uint8)
    return (cv2.GaussianBlur(grain, (0, 0), 1.2) * render_fan(FAN_THERE, grain.shape)).astype(np.uint8)


def photo(path: Path, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", picture(seed))[1].tofile(path)
    return path


def dicom(
    path: Path, seed: int = 0, name: str = "Doe^Jane", number: str = "77123", born: str = "19700102", **changes
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_dicom(path, picture(seed)[None], name, number, born, "F")
    if changes:
        file = pydicom.dcmread(path)
        for keyword, value in changes.items():
            setattr(file, keyword, value)
        file.save_as(path)
    return path


def test_text_is_searched_once(tmp_path, monkeypatch):
    folder = tmp_path / "scans"
    (tmp_path / "copies").mkdir()
    screen = cv2.putText(picture(), "DOE JANE", (4, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 200, 1, cv2.LINE_AA)
    cv2.imwrite(str(photo(folder / "one.png")), screen)
    cv2.imwrite(str(photo(folder / "two.png")), screen // 12)
    first = load_files(folder)
    first.remember_decisions()
    assert [bool(item.text) for item in first.items] == [True, False] and first.items[1].dark_text
    searched = []
    monkeypatch.setattr(deidentify, "text_in_frames", lambda *asked: searched.append(1) or text_in_frames(*asked))

    def the_same() -> int:
        searched.clear()
        again = load_files(folder)
        what = [[(item.text, item.dark_text, item.corners) for item in session.items] for session in (first, again)]
        assert what[0] == what[1]
        again.remember_decisions()
        return len(searched)

    assert the_same() == 0
    photo(folder / "three.png", seed=1)
    first = load_files(folder)
    assert the_same() == 1 and the_same() == 0  # only the new file
    saved = folder / PRIVATE_FOLDER / FOUND_FILE
    assert "two" not in saved.read_text()  # places and check sums only, no name of a file
    shutil.copy(saved, tmp_path / "copies" / "list.json")
    assert "THE PRIVATE LIST OF DETECTION RESULTS" in str(find_patient_details(tmp_path / "copies"))
    for damage in ("", "[]", '{"search": 1}', saved.read_text()[:200], saved.read_text().replace("search", "other")):
        saved.write_text(damage)
        assert the_same() == len(first.items)
    monkeypatch.setattr(search, "fingerprint", lambda: "a newer search")
    assert the_same() == len(first.items) and the_same() == 0


def test_the_newest_decision_counts_also_after_the_clock_was_set_back(tmp_path, monkeypatch):
    photo(tmp_path / "scans/a.png")
    session = load_files(tmp_path / "scans")
    session.remember_decisions()
    session.keep_whole_image(0)
    session.approve(0)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now - 3600)
    session.skip(0)
    assert session.items[0].status == SKIPPED
    again = load_files(tmp_path / "scans")
    assert again.remember_decisions() == 1 and again.items[0].status == SKIPPED


def table(folder: Path, *rows: tuple[str, ...], header: tuple[str, ...] = ("file", "patient")) -> None:
    with (folder / "patients.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([header, *rows])


def touch(session: Session) -> None:
    """Every original looks as if it had been written to since the review, so the next export writes every copy."""
    for item in session.items:
        os.utime(item.source, (1e9, 1e9))


def approved(folder: Path, **options) -> Session:
    session = load_files(folder, **options)
    for i, item in enumerate(session.items):
        if item.undecided:
            session.keep_whole_image(i)
        session.approve(i)
    return session


def patients_of(session: Session) -> dict[str, str]:
    """Old file name -> new patient."""
    return {item.source.name: item.patient for item in session.items}


def files_in(folder: Path) -> set[str]:
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}


# Who is who


def test_patients_come_from_the_header_then_the_name(tmp_path):
    folder = tmp_path / "scans"
    for name, number in (("a", "77123"), ("b", "77123"), ("c", "88456")):
        dicom(folder / f"{name}.dcm", number=number)
    for name in ("patient07_left", "patient07_right", "patient08_left"):
        photo(folder / f"{name}.png")
    who = patients_of(load_files(folder))
    assert who["a.dcm"] == who["b.dcm"] != who["c.dcm"]
    assert who["patient07_left.png"] == who["patient07_right.png"] != who["patient08_left.png"]
    assert len(set(who.values())) == 4 and all(name.startswith("patient") and len(name) == 13 for name in who.values())


def test_a_table_of_patients_wins_over_header_and_name(tmp_path):
    folder = tmp_path / "scans"
    dicom(folder / "a.dcm")
    dicom(folder / "b.dcm")
    photo(folder / "patient07_left.png")
    table(folder, ("a.dcm", "Anna"), ("b.dcm", "Berta"), ("patient07_left.png", " anna "))
    session = load_files(folder)
    who = patients_of(session)
    assert who["a.dcm"] == who["patient07_left.png"] != who["b.dcm"]
    assert "patients.csv" not in who and not session.problems and not session.notes


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([("clip_01", "Anna")], "Anna"),  # as for images, the ending can be left out
        ([("ward/clip_01", "Anna"), ("clip_01.MP4", "Berta")], "Anna"),  # with the folder, it is closer to this file
        ([("clip_01.mp4", "Anna")], "Anna"),
        ([("clip_01.png", "Anna"), ("clip_01.mp4", "Berta")], "Berta"),  # a picture and a video of different people
        ([("clip_01.avi", "Anna")], None),
        ([("clip", "Anna")], None),
    ],
)
def test_a_video_in_the_table_of_patients(rows, expected, tmp_path):
    table(tmp_path, *rows)
    listed = patient_table(tmp_path)
    key = listed_as(listed, Path("ward/clip_01.mp4"))
    assert listed.get(key) == (expected and f"listed {expected}")
    assert bool(table_notes(listed, [Path("ward/clip_01.mp4")])) == (expected is None or len(rows) > 1)


@pytest.mark.parametrize(
    "rows, header, said",
    [
        ([("a.png", "Anna")], ("name", "patient"), "requires a header row"),
        ([], ("file", "patient"), "requires a header row"),
        ([("a.png", "Anna"), ("a.png", "Berta")], ("file", "patient"), "to several patients"),
    ],
)
def test_a_table_that_cannot_be_used_is_refused(rows, header, said, tmp_path):
    photo(tmp_path / "scans" / "a.png")
    table(tmp_path / "scans", *rows, header=header)
    with pytest.raises(DataError, match=said) as error:
        load_files(tmp_path / "scans")
    assert "Anna" not in str(error.value)


@pytest.mark.parametrize(
    "files, said",
    [
        (
            [dict(name="ANON", number="ANONYMOUS"), dict(name="ANON", number="ANONYMOUS")],
            "placeholder patient ID or name",
        ),
        (
            [dict(name="A^B", number="5512"), dict(name="C^D", number="5512")],
            "different names, birth dates or institutions",
        ),
        (
            [dict(name="Doe^Jane", number="5512"), dict(name="Doe^Jane", number="6613")],
            "different or missing patient IDs",
        ),
        ([dict(name="A^B", number="0815"), dict(name="C^D", number="815")], "different spellings"),
    ],
)
def test_doubts_about_who_is_who_are_told(files, said, tmp_path):
    for k, each in enumerate(files):
        dicom(tmp_path / "scans" / f"{k}.dcm", k, **each)
    shown = " ".join(load_files(tmp_path / "scans").notes)
    assert said in shown and "Doe" not in shown and "5512" not in shown


def test_unknown_patients_and_wrong_rows_are_told(tmp_path):
    folder = tmp_path / "scans"
    photo(folder / "one" / "scan.png")
    photo(folder / "two" / "scan.png", 1)
    photo(folder / "other.png", 2)
    table(folder, ("scan.png", "Anna"), ("missing.png", "Berta"))
    session = load_files(folder)
    shown = " ".join(session.notes)
    assert "1 row of patients.csv matches no file" in shown and "occurs in several folders" in shown
    assert "1 file without a patient name or number" in shown
    assert [item.name[:7] for item in session.items].count("unknown") == 1


def test_some_patients_known_from_headers_and_some_from_names(tmp_path):
    dicom(tmp_path / "scans" / "a.dcm")
    photo(tmp_path / "scans" / "patient07.png")
    assert "without a link between the two" in " ".join(load_files(tmp_path / "scans").notes)


# What can be opened


def test_other_kinds_of_pictures_are_refused(tmp_path):
    folder = tmp_path / "scans"
    dicom(folder / "ct.dcm", Modality="CT")
    dicom(folder / "odd.dcm", Modality="JANE DOE")
    dicom(folder / "report.dcm")
    report = pydicom.dcmread(folder / "report.dcm")
    del report.Rows, report.PixelData
    report.save_as(folder / "report.dcm")
    (folder / "broken.dcm").write_bytes(b"not a scan of Jane Doe")
    dicom(folder / "bare.dcm")
    (folder / "bare.dcm").write_bytes((folder / "bare.dcm").read_bytes()[132:])  # without the header of the file
    (folder / "letter.txt").write_text("Jane Doe")
    photo(folder / "a_mask.png")
    photo(folder / "masks" / "a.png")
    photo(folder / "good.png")
    session = load_files(folder)
    assert [item.source.name for item in session.items] == ["good.png"]
    said = {
        Path(problem.path).name if problem.path.parent == folder else "in masks": problem
        for problem in session.problems
    }
    assert "another modality (CT)" in str(said["ct.dcm"]) and "JANE" not in str(said["odd.dcm"])
    assert "no image" in str(said["report.dcm"]) and "no DICOM header" in str(said["broken.dcm"])
    assert "without the file header" in str(said["bare.dcm"])
    assert "this file format is not supported" in str(said["letter.txt"])
    assert "a_mask.png" not in said and "in masks" not in said  # outlines are no scans, and no trouble either
    assert any(note.startswith("2 files are named as segmentation masks") for note in session.notes)


def test_a_video_inside_a_dicom_file(tmp_path):
    folder = tmp_path / "scans"
    frames = np.stack([picture(k // 4) for k in range(12)])
    video = cv2.VideoWriter(str(tmp_path / "v.mpg"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MPG2"), 25, (320, 240))
    if not video.isOpened():
        pytest.skip("this OpenCV writes no MPEG-2")
    for frame in frames:
        video.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    video.release()
    dicom(folder / "a.dcm")
    file = pydicom.dcmread(folder / "a.dcm")
    file.file_meta.TransferSyntaxUID = MPEG2MPML
    file.NumberOfFrames, file.CineRate, file.SamplesPerPixel = 12, 25, 3
    file.PhotometricInterpretation, file.PlanarConfiguration = "YBR_PARTIAL_420", 0
    file.PixelData = encapsulate([(tmp_path / "v.mpg").read_bytes()])
    file["PixelData"].is_undefined_length = True
    file.save_as(folder / "a.dcm")
    pixels = read_pixels(folder / "a.dcm")
    assert pixels.frames.shape == (12, 240, 320) and pixels.fps == 25
    assert np.abs(pixels.frames.astype(int) - frames).mean() < 6
    session = approved(folder)
    done = session.export()
    assert done.exported == 1 and not done.failed
    (clean,) = done.out_dir.glob("*.dcm")
    assert (
        not pydicom.dcmread(clean).file_meta.TransferSyntaxUID.is_compressed or read_pixels(clean).frames.shape[0] == 12
    )
    found = {finding.what for finding in find_patient_details(done.out_dir)}
    assert found <= {"burned-in text"}  # the grain of this made-up picture can look like letters


def test_file_names_that_are_no_text(tmp_path):
    folder = tmp_path / "scans"
    names = ["=1+1.png", "it's; one, two.png"]
    if os.name == "posix":  # Windows allows none of these
        names = ["line\nbreak.png", 'quote",comma.png', *names]
    odd = [folder / name for name in names]
    for k, path in enumerate(odd):
        photo(path, k)
    if os.name == "posix":
        try:
            shutil.copy(odd[0], os.fsencode(folder) + b"/old_\xe9_name.png")
        except OSError:
            pass  # macOS allows no such names
    n = len(list(folder.iterdir()))
    first = approved(folder).export()
    second = approved(folder).export()  # the private table was read again
    assert first.exported == second.exported == n and not second.failed
    assert len(list(second.out_dir.glob("*.png"))) == n


def test_class_folders(tmp_path):
    folder = tmp_path / "scans"
    photo(folder / "Healthy" / "a.png")
    photo(folder / "Jane Doe" / "b.png", 1)
    session = approved(folder, keep_folders=["healthy", "disease"])
    assert "No folder is named disease" in " ".join(session.notes)
    done = session.export()
    pictures = [name for name in files_in(done.out_dir) if name.endswith(".png")]
    assert all("/" in name and "Jane" not in name for name in pictures)
    assert any(name.startswith("healthy/") for name in pictures)


@pytest.mark.skipif(os.name == "nt", reason="links need special rights there")
def test_linked_folders_are_told_and_not_opened(tmp_path):
    photo(tmp_path / "elsewhere" / "b.png")
    photo(tmp_path / "scans" / "a.png")
    (tmp_path / "scans" / "more").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    session = load_files(tmp_path / "scans")
    assert len(session.items) == 1 and "1 linked folder was not opened" in " ".join(session.notes)


@pytest.mark.parametrize("bar", [None, "Sector   MB Off   Page 1/3"])
def test_a_menu_below_the_picture_is_left_out(bar, tmp_path):
    fan = Fan(320, 20, -0.75, 0.75, 20, 400)
    screen = cv2.GaussianBlur(
        np.random.default_rng(3).integers(50, 160, (480, 640), np.uint8), (0, 0), 1.5
    ) * render_fan(fan, (480, 640))
    screen = screen.astype(np.uint8)
    if bar:
        screen[445:] = 40
        cv2.putText(screen, bar, (60, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 210, 2)
    (tmp_path / "scans").mkdir()
    cv2.imwrite(str(tmp_path / "scans" / "a.png"), screen)
    (item,) = load_files(tmp_path / "scans").items
    assert item.area_shape == FAN and not item.text_inside()
    assert 0.97 < (item.keep & render_fan(fan, (480, 640))).sum() / render_fan(fan, (480, 640)).sum()
    assert not item.keep[446:].any()


@pytest.mark.parametrize("network", ["with the network", "by the rules"])
@pytest.mark.parametrize("name", [None, "DOE JANE"])
def test_a_picture_cut_in_two_by_fluid_stays_whole_and_a_name_in_it_goes(name, network, tmp_path, monkeypatch):
    # An eye: tissue above, black fluid, tissue below
    screen = cv2.GaussianBlur(np.random.default_rng(3).integers(60, 170, (480, 640), np.uint8), (0, 0), 1.5)
    keep = np.zeros(screen.shape, bool)
    keep[60:130, 160:480] = keep[260:420, 160:480] = True
    screen = (screen * keep).astype(np.uint8)
    if name:
        cv2.putText(screen, name, (200, 90 + 80), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    (tmp_path / "scans").mkdir()
    cv2.imwrite(str(tmp_path / "scans" / "a.png"), screen)
    if network == "by the rules":  # alone, because `by_both` adds the half that they leave out
        monkeypatch.setattr(find_area, "MODEL", tmp_path / "missing.onnx")
    (item,) = load_files(tmp_path / "scans").items
    assert item.keep[340, 320] and not (item.keep & (screen > 240)).any()
    if network == "by the rules":  # they cannot tell a name in the picture from one above it
        assert item.keep[90, 320] == (name is None)


def test_the_menu_in_a_real_file_of_a_scanner_is_left_out(tmp_path):
    path = pydicom.data.get_testdata_file("examples_ybr_color.dcm", download=False)
    if path is None:
        pytest.skip("this version of pydicom does not bring the file")
    (tmp_path / "scans").mkdir()
    shutil.copy(path, tmp_path / "scans")
    (item,) = load_files(tmp_path / "scans").items
    assert item.area_shape == FAN and item.text and not item.keep[226:].any()
    assert (item.area & ~item.keep).sum() < 0.002 * item.area.sum()  # the margin of the menu touches the tip of the fan


# What a person decides


def test_the_end_of_a_name_does_not_stay_at_the_edge(tmp_path):
    session = load_files(photo(tmp_path / "scans" / "a.png").parent)
    corners = {"upper_left": (100, 100), "upper_right": (200, 100), "lower_left": (100, 200), "lower_right": (200, 200)}
    session.set_corners(0, corners)
    item, everything = session.items[0], (slice(100, 201), slice(100, 201))
    whole = item.keep.sum()

    beside, middle, outside = (20, 110, 106, 130), (120, 110, 126, 130), (20, 110, 60, 130)
    item.text = dict.fromkeys((beside, middle, outside), [0])
    assert item.text_inside() == [beside, middle] and not item.text_that_stays()
    assert not item.keep[110:130, 100:106].any() and item.keep.sum() == whole - 2 * 6 * 20

    session.approve(0)
    session.keep_text(0, [middle])  # one of them, by a person
    assert item.status == TO_REVIEW and item.text_that_stays() == [middle] and item.keep.sum() == whole - 6 * 20
    session.keep_text(0, item.text)
    assert item.keep[everything].all() and item.text_that_stays() == [beside, middle]
    session.keep_text(0, item.text, keep=False)
    assert item.keep.sum() == whole - 2 * 6 * 20
    with pytest.raises(DataError, match="No text was detected"):
        session.keep_text(0, [(1, 2, 3, 4)])


def test_text_that_nobody_can_see_becomes_black(tmp_path):
    (tmp_path / "scans").mkdir()
    shown = np.pad(picture(), ((90, 90), (120, 120)))
    cv2.putText(shown, "MUSTERMANN 0312", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 5, 2, cv2.LINE_AA)  # 5 of 255
    cv2.imencode(".png", shown)[1].tofile(tmp_path / "scans" / "a.png")
    session = load_files(tmp_path / "scans")
    session.keep_whole_image(0)
    item = session.items[0]
    assert item.dark_text and not item.text_inside() and "almost no contrast to its background" in str(item.notes)
    session.approve(0)
    copy = read_pixels(session.export().out_dir / item.new_file).frames[0]
    assert not copy[30:75, 10:330].any() and np.array_equal(copy[90:], shown[90:])


def test_a_picture_that_is_almost_black_is_told(tmp_path):
    (tmp_path / "scans").mkdir()
    cv2.imencode(".png", picture() // 6)[1].tofile(tmp_path / "scans" / "a.png")
    assert "almost black" in str(load_files(tmp_path / "scans").items[0].notes)


def test_a_copy_with_anything_left_outside_the_area_is_refused(tmp_path):
    keep = np.zeros((240, 320), bool)
    keep[100:150, 100:200] = True
    good = np.repeat(np.where(keep, 200, 0).astype(np.uint8)[None, ..., None], 3, -1)
    left, blue, blot = good.copy(), good.copy(), good.copy()
    left[0, 99, 100] = 1  # a PNG file holds every pixel as it was, so the darkest gray right beside the area counts
    blue[0, 99, 100] = 0, 0, 4  # rounded to a gray level, this is black
    cv2.circle(blot[0], (240, 120), 6, (90, 90, 90), -1)
    for name, frames, passes in (
        ("good.png", good, True),
        ("left.png", left, False),
        ("blue.png", blue, False),
        ("good.avi", np.concatenate([good, good]), True),
        ("left.avi", np.concatenate([good, blot]), False),
    ):
        path = tmp_path / name
        write_video(path, frames, 20) if path.suffix == ".avi" else cv2.imwrite(str(path), frames[0][..., ::-1])
        with contextlib.nullcontext() if passes else pytest.raises(FileProblem, match="not completely black"):
            _verify(path, frames.shape, keep)


def _saved(path: Path, frames: np.ndarray, keep: np.ndarray) -> Path:
    if path.suffix == ".avi":
        write_video(path, frames, 25)
    else:
        write_clean_dicom(path, frames, pydicom.Dataset(), keep, 25.0, Copy("patient000001", "0" * 64, b"secret"))
    return path


@pytest.mark.parametrize("name", ["grey.dcm", "colour.dcm", "colour.avi"])
def test_a_copy_with_text_left_in_a_black_box_is_refused(name, tmp_path):
    """The boxes of removed text lie inside the region, and most are less than 32 pixels high."""
    colour = name.startswith("colour")
    for down, across in ((0, 0), (3, 5), (7, 9), (11, 2), (13, 15)):  # wherever the blocks of the JPEG begin
        keep = np.ones((242, 323), bool)
        box = slice(90 + down, 118 + down), slice(100 + across, 220 + across)
        keep[box] = False
        shown = np.full((*keep.shape, 3) if colour else keep.shape, 90, np.uint8)
        shown[~keep] = 0
        _verify(_saved(tmp_path / name, np.stack([shown] * 2), keep), (2, *shown.shape), keep)
        left = shown.copy()
        cv2.putText(left, "DOE J", (box[1].start + 4, box[0].stop - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,) * 3, 2)
        with pytest.raises(FileProblem, match="not completely black"):
            _verify(_saved(tmp_path / name, np.stack([shown, left]), keep), (2, *shown.shape), keep)


@pytest.mark.parametrize("name", ["grey.dcm", "colour.dcm", "colour.avi"])
@pytest.mark.parametrize("level", [30, 60])
def test_a_copy_with_dim_text_left_outside_the_region_is_refused(name, level, tmp_path):
    """Dimmer than what the JPEG images of a good copy have right beside the region, so only the distance tells."""
    keep = np.zeros((242, 323), bool)
    keep[80:200, 90:240] = True
    shown = np.full((*keep.shape, 3) if name.startswith("colour") else keep.shape, 90, np.uint8)
    shown[~keep] = 0
    _verify(_saved(tmp_path / name, np.stack([shown] * 2), keep), (2, *shown.shape), keep)
    left = shown.copy()
    cv2.putText(left, "DOE JANE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (level,) * 3, 2)
    with pytest.raises(FileProblem, match="not completely black"):
        _verify(_saved(tmp_path / name, np.stack([shown, left]), keep), (2, *shown.shape), keep)


def test_a_name_in_the_last_frame_of_a_long_video_is_not_in_the_copy(tmp_path):
    frames = np.repeat(synthetic.gallbladder().frames[:1], 41, axis=0)
    rows, columns = np.nonzero(frames[0] > 60)
    x, y = int(columns.mean()) - 60, int(rows.mean())
    cv2.putText(frames[-1], "DOE JANE", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    (tmp_path / "scans").mkdir()
    synthetic.write_dicom(tmp_path / "scans" / "a.dcm", frames, "A", "1", "19500101", "F")
    session = load_files(tmp_path / "scans")
    assert any(40 in shown_in for shown_in in session.items[0].text.values())
    session.approve(0)
    copy = read_pixels(session.export().out_dir / session.items[0].new_file).frames
    assert len(copy) == 41 and copy[:, y - 16 : y, x + 4 : x + 100].max() < 40


def test_the_copies_are_written_in_random_order(tmp_path, monkeypatch):
    """The times of the new files would show the order of the old names."""
    (tmp_path / "scans").mkdir()
    for n in range(10):
        cv2.imwrite(str(tmp_path / "scans" / f"{n}.png"), synthetic.gallbladder().frames[0] - np.uint8(n))
    session = load_files(tmp_path / "scans")
    for i in range(10):
        session.approve(i)
    turn, write = {}, clean_copies._write

    def noted(item, copy, *more):
        turn[int(copy.stem)] = item.number
        return write(item, copy, *more)

    monkeypatch.setattr(clean_copies, "_write", noted)
    session.export()
    in_turn = [turn[n] for n in sorted(turn)]
    assert sorted(in_turn) == [*range(1, 11)] and in_turn != sorted(in_turn)  # by chance once in 3.6 million times


@pytest.mark.parametrize("name", ["grey.dcm", "colour.dcm", "colour.avi"])
def test_a_good_copy_is_never_refused_for_what_jpeg_does(name, tmp_path):
    """The hardest content: every pixel black or as bright as possible, and full colors, around small black areas."""
    rng, colour = np.random.default_rng(0), name.startswith("colour")
    size = (482, 643)
    written_on = np.zeros(size, np.uint8)
    for line in range(1, 12):
        cv2.putText(written_on, "DOE JANE 0312", (line, 40 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.4 + 0.2 * line, 1, 9)
    grid = np.ones(size, bool)
    grid[::17], grid[:, ::19] = False, False
    ways = [[red, green, blue] for red in (0, 255) for green in (0, 255) for blue in (0, 255)]
    if colour:
        shown = np.stack(
            [*(np.broadcast_to(np.uint8(way), (*size, 3)) for way in ways), 255 * rng.integers(0, 2, (*size, 3))]
        )
    else:
        shown = np.stack([np.full(size, 255), 255 * rng.integers(0, 2, size), rng.integers(0, 256, size)])
    shown = shown.astype(np.uint8)
    for keep in (written_on == 0, written_on > 0, ~grid, grid, rng.random(size) < 0.001):
        frames = shown.copy()
        frames[:, ~keep] = 0
        _verify(_saved(tmp_path / name, frames, keep), frames.shape, keep)


def test_nothing_outside_the_region_and_in_the_header_makes_a_difference_in_the_copy(tmp_path):
    """Two sets of originals with the same picture in the region, and other patients, letters and noise around it."""
    region = {"upper_left": (100, 60), "upper_right": (220, 60), "lower_left": (100, 180), "lower_right": (220, 180)}
    noise, copies = np.random.default_rng(0), []
    grey = np.stack([picture(seed) for seed in range(12)])
    for name, number in (("Doe^Jane", "77123"), ("Roe^Richard", "4711")):
        around = noise.integers(0, 256, grey.shape, np.uint8)
        around[:, 55:186, 95:226] = grey[:, 55:186, 95:226]
        colour = np.stack([around, around // 2, 255 - around], axis=-1)
        folder = tmp_path / name
        folder.mkdir()
        for kind, frames in (("still", around[:1]), ("loop", around)):
            write_dicom(folder / f"{kind}.dcm", frames, name, number, "19700102", "F")
        cv2.imencode(".png", colour[0])[1].tofile(folder / "photo.png")
        lossless = cv2.VideoWriter(
            str(folder / "film.avi"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"FFV1"), 20, (320, 240)
        )
        for frame in colour:
            lossless.write(frame)
        lossless.release()
        session = load_files(folder, remove_text=False)
        for i in range(len(session.items)):
            session.set_shape(i, RECTANGLE)
            session.set_corners(i, region)
            session.approve(i)
        out = session.export(tmp_path / f"clean {number}").out_dir
        copies.append({item.source.name: out / item.new_file for item in session.items})
    new = ("PatientName", "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")
    assert len(copies[0]) == 4
    for one, other in ((copies[0][name], copies[1][name]) for name in copies[0]):
        if one.suffix != ".dcm":
            assert one.read_bytes() == other.read_bytes()
            continue
        one, other = pydicom.dcmread(one), pydicom.dcmread(other)
        for keyword in new:
            assert one[keyword].value != other[keyword].value
            del one[keyword], other[keyword]
        assert one == other


def test_every_change_withdraws_the_approval(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    changes = (
        lambda: session.set_shape(0, RECTANGLE),
        lambda: session.set_shape(0, FAN),
        lambda: session.keep_text(0, []),
        lambda: session.black_out(0, (20, 20, 40, 30)),
        lambda: session.black_out(0, (20, 20, 40, 30), False),
        lambda: session.set_layout(0, False, True),
        lambda: session.set_shape(0, WHOLE),
        lambda: session.keep_whole_image(0),
        lambda: session.set_corners(
            0, dict(upper_left=(9, 9), upper_right=(90, 9), lower_left=(9, 80), lower_right=(90, 80))
        ),
    )
    for change in changes:
        session.approve(0)
        assert session.items[0].status == APPROVED
        change()
        assert session.items[0].status == TO_REVIEW


def test_the_newest_decision_is_taken_back_first(tmp_path):
    for name in "abc":
        photo(tmp_path / "scans" / f"{name}.png", ord(name))
    session = load_files(tmp_path / "scans")
    assert session.take_back() == []
    for i in (2, 0, 1):
        session.approve(i) if i else session.skip(i)
    assert [session.take_back() for _ in range(4)] == [[1], [0], [2], []]
    assert {item.status for item in session.items} == {TO_REVIEW}


def test_several_files_are_approved_at_once_and_taken_back_at_once(tmp_path):
    for name in "abcd":
        photo(tmp_path / "scans" / f"{name}.png", ord(name))
    (tmp_path / "scans" / "e.png").write_bytes(cv2.imencode(".png", np.zeros((200, 300), np.uint8))[1])
    session = load_files(tmp_path / "scans")
    session.remember_decisions()
    session.approve(3)
    with pytest.raises(DataError, match="Choose the retained region"):
        session.approve(0, 1, 4)  # one of them shows no scan, so none is approved
    assert [item.status for item in session.items] == [TO_REVIEW] * 3 + [APPROVED, TO_REVIEW]
    session.approve(0, 2)
    again = load_files(tmp_path / "scans")
    again.remember_decisions()  # it is still known what was decided together
    assert [again.take_back() for _ in range(3)] == [[0, 2], [3], []]


def test_nothing_is_approved_without_an_area(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (240, 320), np.uint8))[1].tofile(
        tmp_path / "scans" / "b.png"
    )
    session = load_files(tmp_path / "scans")
    session.items[1].undecided = True
    with pytest.raises(DataError, match="Choose the retained region"):
        session.approve(1)
    with pytest.raises(DataError, match="The retained region is empty"):
        session.set_corners(
            0, {name: (500, 500) for name in ("upper_left", "upper_right", "lower_left", "lower_right")}
        )
        session.approve(0)
    with pytest.raises(DataError, match="two numbers"):
        session.set_corners(
            0, {name: (float("nan"), 1) for name in ("upper_left", "upper_right", "lower_left", "lower_right")}
        )
    with pytest.raises(DataError, match="No file is approved"):
        session.export()


def test_decisions_are_remembered_for_unchanged_files(tmp_path):
    folder = tmp_path / "scans"
    for k, name in enumerate("abc"):
        photo(folder / f"{name}.png", k)
    first = load_files(folder)
    assert first.remember_decisions() == 0
    first.set_shape(0, RECTANGLE)
    first.approve(0)
    first.approve(1)
    first.skip(2)
    photo(folder / "b.png", 9)  # another picture under the same name
    second = load_files(folder)
    assert second.remember_decisions() == 2
    assert [item.status for item in second.items] == [APPROVED, TO_REVIEW, SKIPPED]
    assert second.items[0].area_shape == RECTANGLE and second.items[0].corners == first.items[0].corners


def test_a_damaged_list_of_decisions_changes_nothing(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    first = load_files(tmp_path / "scans")
    first.remember_decisions()
    first.approve(0)
    first.stop()
    saved = first._decisions.path
    for content in ("", "[1]", '{"a.png": 5}', saved.read_text().replace('"approved"', '"sent to everybody"')):
        saved.write_text(content)
        again = load_files(tmp_path / "scans")
        assert again.remember_decisions() == 0 and again.items[0].status == TO_REVIEW


@pytest.mark.parametrize("corner", [[1, 2, 3], [1], [math.nan, 5], [5, math.inf]])
def test_a_damaged_corner_is_no_decision(corner, tmp_path):
    photo(tmp_path / "scans" / "a.png")
    first = load_files(tmp_path / "scans")
    first.remember_decisions()
    first.approve(0)
    first.stop()
    saved = json.loads(first._decisions.path.read_text())
    saved["a.png"]["corners"]["upper_left"] = corner
    first._decisions.path.write_text(json.dumps(saved))
    again = load_files(tmp_path / "scans")
    assert again.remember_decisions() == 0 and again.items[0].corners == first.items[0].corners


def test_every_change_is_saved_and_only_the_changes_of_others_are_read(tmp_path, monkeypatch):
    """With 10,000 files, every approval took half a second, because all decisions were read and written anew."""
    folder = tmp_path / "scans"
    for k, name in enumerate(("a", "b '2'" if os.name == "nt" else 'b "2"', "c")):
        dicom(folder / f"{name}.dcm", k, number=str(k))
    screen = cv2.putText(picture(), "DOE JANE", (4, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 200, 1, cv2.LINE_AA)
    write_dicom(folder / "a.dcm", screen[None], "Doe^Jane", "77123", "19700102", "F")
    one, two = load_files(folder), load_files(folder)
    for session in (one, two):
        session.remember_decisions()

    def as_saved(session):
        saved = _read_decisions(session._decisions)
        assert list(saved) == [item.source.name for item in session.items]
        for item, entry in zip(session.items, saved.values()):
            corners = item.corners and {name: list(point) for name, point in item.corners.items()}
            assert entry["corners"] == corners and entry["undecided"] == item.undecided
            assert (entry["status"], entry["decided"], entry["sha256"]) == (item.status, item._decided, item._digest)
            assert entry["kept_text"] == sorted(map(list, item.kept_text))
            assert entry["was_black"] == item._was_black

    read = []
    monkeypatch.setattr(
        Session, "read_decisions", lambda self, real=Session.read_decisions: (read.append(self), real(self))
    )
    for change in (
        lambda: one.approve(0, 1),
        lambda: one.set_shape(1, RECTANGLE),
        lambda: one.set_corners(1, {**one.items[1].corners, "upper_left": (3.5, 4)}),
        lambda: one.keep_text(0, list(one.items[0].text)[:1]),
        lambda: one.approve(0),
        lambda: one.skip(2),
        lambda: one.take_back(),
    ):
        change()
        as_saved(one)
    assert one.items[0].text and read == [one]  # once, because the other one has saved last
    two.skip(1)
    one.approve(2)
    as_saved(one)
    assert read == [one, two, one] and [item.status for item in one.items] == [APPROVED, SKIPPED, APPROVED]


# What an export leaves in the clean folder


def test_a_withdrawn_approval_takes_the_clean_file_away(tmp_path):
    folder = tmp_path / "scans"
    dicom(folder / "a.dcm")
    dicom(folder / "b.dcm", 1, number="88456")
    session = approved(folder)
    done = session.export()
    names = {item.source.name: item.new_file for item in session.items}
    session.skip(0)
    again = session.export()
    assert names["a.dcm"] not in files_in(done.out_dir) and names["b.dcm"] in files_in(done.out_dir)
    assert names["a.dcm"] not in (done.out_dir / "patients.csv").read_text()
    assert "1 file of an earlier export was removed" in str(again) and again.skipped == 1
    session.skip(1)
    assert session.export().exported == 0 and not list(done.out_dir.glob("*.dcm"))


def test_a_withdrawn_copy_in_another_output_folder_is_pointed_out(tmp_path):
    """The next export only takes copies out of the folder that it writes to."""
    dicom(tmp_path / "scans" / "a.dcm")
    dicom(tmp_path / "scans" / "b.dcm", 1, number="88456")
    session = approved(tmp_path / "scans")
    assert "another output folder" not in str(session.export(tmp_path / "first"))
    assert "another output folder" not in str(session.export(tmp_path / "second"))
    session.skip(0)
    again = session.export(tmp_path / "second")
    assert "another output folder, used earlier, received 1 copy of files" in str(again)
    assert (tmp_path / "first" / session.items[0].new_file).exists()


def test_a_skipped_duplicate_does_not_make_the_copy_of_the_approved_file_a_withdrawn_one(tmp_path):
    shutil.copy(dicom(tmp_path / "scans" / "a.dcm"), tmp_path / "scans" / "b.dcm")
    session = approved(tmp_path / "scans")
    session.skip(1)
    session.export(tmp_path / "first")
    assert "another output folder" not in str(session.export(tmp_path / "second"))


def test_a_withdrawal_in_another_tab_counts(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    photo(tmp_path / "scans" / "b.png", 1)
    one, two = (load_files(tmp_path / "scans") for _ in range(2))
    for session in (one, two):
        session.remember_decisions()
    one.approve(0)
    one.approve(1)
    two.read_decisions()
    two.skip(0)
    assert one.export().exported == 1 and one.items[0].status == SKIPPED


def test_two_exports_at_once_are_refused(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    session.remember_decisions()  # which makes the private folder
    with _only_export(session.folder / PRIVATE_FOLDER), pytest.raises(DataError, match="already in progress"):
        session.export()
    assert session.export().exported == 1


def test_two_exports_into_one_output_folder_are_refused(tmp_path):
    """They have different private folders, but would delete each other's unfinished files."""
    photo(tmp_path / "one" / "a.png")
    photo(tmp_path / "two" / "b.png", 1)
    one, two = approved(tmp_path / "one"), approved(tmp_path / "two")
    out_dir, tried = tmp_path / "shared", []

    def meanwhile(done: int, total: int) -> None:
        unfinished = list(out_dir.glob(f"{UNFINISHED}_*/*"))
        with pytest.raises(DataError, match="Another export into this output folder"):
            two.export(out_dir)
        tried.append(unfinished and unfinished == list(out_dir.glob(f"{UNFINISHED}_*/*")))

    assert one.export(out_dir, progress=meanwhile).exported == 1 and tried == [True]
    (out_dir / OUTPUT_LOCK).touch()  # as after a crash
    (out_dir / "patients.csv.1a2b3c4d.tmp").touch()
    done = two.export(out_dir)
    assert done.exported == 1 and "other file" not in str(done)
    listed = {row["file"] for row in read_rows(out_dir / "patients.csv")[1]}
    assert listed == {one.items[0].new_file, two.items[0].new_file}
    assert set(files_in(out_dir)) == {*listed, "patients.csv", "fans.csv", "regions.csv", "fields_report.csv"}


def test_the_next_export_goes_where_the_first_one_was_cut_off(tmp_path, monkeypatch):
    """Otherwise its unfinished copies, which nobody has checked, stay for good in a folder that looks finished."""
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    out_dir, really_write = usual_folder(session.folder), clean_copies._write_all

    def power_cut(*args):
        really_write(*args)
        shutil.copytree(out_dir, tmp_path / "as_it_was")
        raise KeyboardInterrupt

    monkeypatch.setattr(clean_copies, "_write_all", power_cut)
    with pytest.raises(KeyboardInterrupt):
        session.export()
    monkeypatch.undo()
    shutil.rmtree(out_dir)  # the program had no time to tidy up
    (tmp_path / "as_it_was").rename(out_dir)
    private = session.folder / PRIVATE_FOLDER
    for table in (out_dir / "patients.csv", private / KEY_FILE, private / FOLDERS_FILE):
        table.with_name(f"{table.name}.1a2b3c4d.tmp").touch()
    assert list(out_dir.glob(f"{UNFINISHED}_*/*.png")) and (out_dir / OUTPUT_LOCK).exists()
    assert usual_folder(session.folder) == out_dir
    assert session.export().out_dir == out_dir
    assert files_in(out_dir) == {
        session.items[0].new_file,
        "patients.csv",
        "fans.csv",
        "regions.csv",
        "fields_report.csv",
    }
    assert not list(private.glob("*.tmp"))
    photo(tmp_path / "others" / "b.png", 1)
    assert usual_folder(tmp_path / "others") == tmp_path / "clean_files_2"  # never to the copies of other scans


def test_nothing_in_an_output_folder_is_read_while_another_export_writes_there(tmp_path, monkeypatch):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    out_dir = session.export(tmp_path / "shared").out_dir
    monkeypatch.setattr(clean_copies, "claim_copies", lambda *_: pytest.fail("too early"))
    monkeypatch.setattr(clean_copies, "read_rows", lambda *_: pytest.fail("too early"))
    with _alone_in(out_dir), pytest.raises(DataError, match="Another export into this output folder"):
        session.export(out_dir)


def test_nothing_is_made_if_nothing_is_approved(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    with pytest.raises(DataError, match="No file is approved yet"):
        load_files(tmp_path / "scans").export(tmp_path / "shared")
    assert not (tmp_path / "shared").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such rights")
@pytest.mark.parametrize("rights", [0o700, 0o770, 0o755])
def test_the_lock_file_is_no_more_open_than_its_folder(rights, tmp_path):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared").chmod(rights)
    with _alone_in(tmp_path / "shared"):
        assert (tmp_path / "shared" / OUTPUT_LOCK).stat().st_mode & 0o777 == rights & 0o666


def test_the_lock_file_stays_writable_in_a_folder_that_is_marked_read_only(tmp_path, monkeypatch):
    """Windows marks folders such as Documents so, and files can be made in them all the same. With the rights of such
    a folder, the lock file could not be removed there, nor opened by any later export."""
    out_dir, really = tmp_path / "shared", Path.stat
    out_dir.mkdir()

    def stat(path, **how):
        facts = really(path, **how)
        return os.stat_result((facts.st_mode & ~0o222, *facts[1:10])) if path == out_dir else facts

    monkeypatch.setattr(Path, "stat", stat)
    with _alone_in(out_dir):
        assert (out_dir / OUTPUT_LOCK).stat().st_mode & 0o600 == 0o600


def test_the_lock_on_an_output_folder_holds_although_its_file_goes(tmp_path, monkeypatch):
    """One export opens the lock file, and the one before removes it in this moment. The lock on it is worth nothing."""
    before, asked = _alone_in(tmp_path), []
    before.__enter__()

    def late(file, real=tables.take_lock):
        if not asked:
            before.__exit__(None, None, None)
        asked.append(file)
        return real(file)

    monkeypatch.setattr(clean_copies, "take_lock", late)
    with _alone_in(tmp_path):
        with pytest.raises(DataError, match="Another export"), _alone_in(tmp_path):
            pass
        assert (tmp_path / OUTPUT_LOCK).exists()
    assert not list(tmp_path.iterdir())


def test_an_approval_that_is_not_valid_is_never_exported(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    photo(tmp_path / "scans" / "b.png", 1)
    session = approved(tmp_path / "scans")
    out_dir = session.export().out_dir
    copies = [item.new_file for item in session.items]
    session.items[0].search = FAILED  # past the session, which would withdraw the approval
    done = session.export()
    assert done.exported == done.not_reviewed == 1 and session.items[0].status == TO_REVIEW
    assert "the approval of 1 file was withdrawn" in str(done)
    assert copies[0] not in files_in(out_dir) and copies[1] in files_in(out_dir)


@pytest.mark.skipif(os.name == "nt", reason="links need special rights there")
def test_an_output_folder_is_known_however_its_path_is_written(tmp_path):
    """For macOS, Out and out are one folder. As another one, its earlier copies stayed beside the new ones."""
    (tmp_path / "out").mkdir()
    (tmp_path / "far").mkdir()
    (tmp_path / "far" / "OUT").symlink_to(tmp_path / "out", target_is_directory=True)
    rows = [{"clean_folder": str(tmp_path / "out"), "new_file": "patient000001_0a1b2c3d.png", "state": WRITTEN}]
    here = claim_copies(rows, tmp_path / "far" / "OUT", tmp_path / "in" / "scans")
    assert here == str(tmp_path / "far" / "OUT") and copies_in(here, rows) == rows


def test_output_folders_of_the_same_name_are_kept_apart(tmp_path):
    photo(tmp_path / "in" / "scans" / "a.png")
    photo(tmp_path / "in" / "scans" / "b.png", 1)
    session = approved(tmp_path / "in" / "scans")
    first, second = tmp_path / "x" / "shared", tmp_path / "y" / "shared"
    session.export(first)
    assert usual_folder(session.folder) == first
    assert "not found" not in str(session.export(second))
    session.skip(0)
    assert "another output folder, used earlier, received 1 copy" in str(session.export(second))
    assert withdrawn_copies(session, first) == 1
    session.export(first)
    assert len(list(first.glob("*.png"))) == len(list(second.glob("*.png"))) == 1


def test_an_output_folder_next_to_the_originals_can_be_moved_with_them(tmp_path):
    photo(tmp_path / "in" / "scans" / "a.png")
    session = approved(tmp_path / "in" / "scans")
    session.export(tmp_path / "in" / "clean")
    (tmp_path / "in").rename(tmp_path / "moved")
    again = load_files(tmp_path / "moved" / "scans")
    assert usual_folder(again.folder) == tmp_path / "moved" / "clean" and withdrawn_copies(again, None) == 1
    again.export()
    assert not list((tmp_path / "moved" / "clean").glob("*.png"))


@pytest.mark.parametrize("state", [WRITTEN, REMOVED])
def test_withdrawn_copies_of_an_earlier_version_or_in_a_moved_folder_are_found(state, tmp_path):
    """Earlier versions wrote only the name of an output folder, wherever it was, and called the copies removed when
    another folder of that name was used."""
    photo(tmp_path / "in" / "scans" / "a.png")
    session = approved(tmp_path / "in" / "scans")
    done = session.export(tmp_path / "x" / "shared")
    rows = [row | {"clean_folder": "shared", "state": state} for row in read_keys(done.key_file)]
    write_table(done.key_file, KEY_COLUMNS, rows)
    session.skip(0)
    assert withdrawn_copies(session, done.out_dir) == 1
    session.export(done.out_dir)
    assert not list(done.out_dir.glob("*.png"))

    session.approve(0)
    session.export(done.out_dir)
    (tmp_path / "x").rename(tmp_path / "y")
    (tmp_path / "x").mkdir()
    session.skip(0)
    said = str(session.export(tmp_path / "y" / "shared"))
    # x/shared may only be away for now, so its copy is not forgotten
    assert not list((tmp_path / "y" / "shared").glob("*.png")) and "another output folder" in said


def test_withdrawn_copies_in_a_folder_that_was_away_are_not_forgotten(tmp_path):
    photo(tmp_path / "in" / "scans" / "a.png")
    photo(tmp_path / "in" / "scans" / "b.png", 1)
    session = approved(tmp_path / "in" / "scans")
    first, second = tmp_path / "x" / "clean", tmp_path / "y" / "clean"
    session.export(first)
    shutil.copytree(first, second)
    first.rename(tmp_path / "x" / "away")
    session.skip(0)
    session.export(second)
    (tmp_path / "x" / "away").rename(first)
    assert withdrawn_copies(session, first) == 1
    assert "another output folder, used earlier, received 1 copy" in str(session.export(second))
    session.export(first)
    assert len(list(first.glob("*.png"))) == 1


def test_a_row_for_a_picture_says_nothing_about_a_video_of_that_name(tmp_path):
    table(tmp_path, ("clip_01.png", "Anna"), ("clip_02", "Berta"))
    listed = patient_table(tmp_path)
    assert listed_as(listed, Path("clip_01.png")) and not listed_as(listed, Path("clip_01.mp4"))
    assert listed[listed_as(listed, Path("clip_02.mp4"))] == listed[listed_as(listed, Path("clip_02.png"))]
    assert not table_notes(listed, [Path("clip_01.png"), Path("clip_02.mp4")])


def test_the_private_table_can_name_a_folder_of_another_system(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    done = approved(tmp_path / "scans").export()
    rows = read_keys(done.key_file)
    for name in ("E:\\", "E:\\studies\\clean", "\\\\server\\share\\clean", "/no/such/drive/clean"):
        write_table(done.key_file, KEY_COLUMNS, [rows[0] | {"clean_folder": name}])
        assert usual_folder(tmp_path / "scans") == tmp_path / "clean_files_2"  # not on a drive that is not there
    for name in ("", "a/b", "../clean"):
        write_table(done.key_file, KEY_COLUMNS, [rows[0] | {"clean_folder": name}])
        with pytest.raises(DataError, match="was modified"):
            read_keys(done.key_file)


def test_a_file_that_changed_after_approval_is_not_written(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    photo(tmp_path / "scans" / "a.png", 5)
    done = session.export()
    assert done.exported == 0 and "changed after loading" in str(done) and not list(done.out_dir.glob("*.png"))


def test_later_exports_keep_the_names_of_patients_and_files(tmp_path):
    folder = tmp_path / "scans"
    dicom(folder / "a.dcm")
    first = approved(folder)
    first.export()
    dicom(folder / "b.dcm", 1)
    second = approved(folder)
    done = second.export()
    assert second.items[0].new_file == first.items[0].new_file and second.items[1].patient == first.items[0].patient
    assert done.patients == 1 and len(list(done.out_dir.glob("*.dcm"))) == 2
    uids = [pydicom.dcmread(path).SOPInstanceUID for path in done.out_dir.glob("*.dcm")]
    assert len(set(uids)) == 2


def test_two_equal_files_never_share_a_new_name(tmp_path):
    dicom(tmp_path / "scans" / "a.dcm")
    shutil.copy(tmp_path / "scans" / "a.dcm", tmp_path / "scans" / "b.dcm")
    session = load_files(tmp_path / "scans")
    session.approve(1)
    session.export()
    first = session.items[1].new_file
    session.approve(0)
    done = session.export()
    assert len({item.new_file for item in session.items}) == done.exported == 2
    assert {first, *(item.new_file for item in session.items)} <= set(files_in(done.out_dir))


def test_a_picture_keeps_its_identity_in_every_export(tmp_path):
    folder, exam = tmp_path / "scans", {"StudyInstanceUID": "1.2.3", "SeriesInstanceUID": "1.2.3.4"}
    dicom(folder / "a.dcm", 0, InstanceNumber=256, **exam)
    dicom(folder / "c.dcm", 1, InstanceNumber=20131001, **exam)
    first = approved(folder).export()
    before = {path.name: path.read_bytes() for path in first.out_dir.glob("*.dcm")}
    dicom(folder / "d.dcm", 2, InstanceNumber=20131002, **exam)
    again = approved(folder).export()  # the next day: another session
    after = {path.name: path.read_bytes() for path in again.out_dir.glob("*.dcm")}
    assert len(before) == 2 and before.items() <= after.items()  # the same files, bit by bit
    clean = [pydicom.dcmread(path) for path in again.out_dir.glob("*.dcm")]
    assert len({ds.StudyInstanceUID for ds in clean}) == len({ds.SeriesInstanceUID for ds in clean}) == 1
    assert sorted(ds.InstanceNumber for ds in clean) == [1, 2, 3] and len({ds.SOPInstanceUID for ds in clean}) == 3

    key = folder / PRIVATE_FOLDER / UID_KEY_FILE
    secret = key.read_text().split()[-1]
    assert not any(secret.encode() in path.read_bytes() for path in again.out_dir.iterdir())
    (tmp_path / "shared").mkdir()
    shutil.copy(key, tmp_path / "shared" / "key (1).txt")
    assert "THE PRIVATE KEY" in str(find_patient_details(tmp_path / "shared"))
    key.write_text("something else")
    with pytest.raises(DataError, match="is damaged"):
        approved(folder).export()
    assert {path.name: path.read_bytes() for path in again.out_dir.glob("*.dcm")} == after  # nothing was lost
    key.unlink()
    approved(folder).export()
    assert not {ds.StudyInstanceUID for ds in clean} & {
        pydicom.dcmread(path).StudyInstanceUID for path in again.out_dir.glob("*.dcm")
    }


def test_text_in_one_picture_is_told_in_all_files_of_the_patient(tmp_path):
    folder, written_on = tmp_path / "scans", picture()
    cv2.putText(written_on, "RT KIDNEY 3", (100, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    dicom(folder / "plain.dcm")
    dicom(folder / "text.dcm", PixelData=written_on.tobytes())
    dicom(folder / "other.dcm", 1, name="Roe^John", number="88456")
    session = approved(folder)
    assert [bool(item.text_inside()) for item in session.items] == [False, False, True]
    session.keep_text(2, session.items[2].text)
    session.approve(2)
    out_dir = session.export().out_dir
    codes, burned_in = {}, {}
    for item in session.items:
        clean = pydicom.dcmread(out_dir / item.new_file)
        codes[item.source.name] = [code.CodeValue for code in clean.DeidentificationMethodCodeSequence]
        burned_in[item.source.name] = clean.get("BurnedInAnnotation")
    assert "113101" in codes["other.dcm"] and "113101" not in codes["plain.dcm"] == codes["text.dcm"]
    assert burned_in == {"other.dcm": "NO", "plain.dcm": "NO", "text.dcm": None}


def test_what_the_header_says_about_the_kind_of_picture_is_told(tmp_path):
    dicom(tmp_path / "scans/a_photo.dcm", Modality="SC")
    dicom(tmp_path / "scans/b_baby.dcm", ImageType=["DERIVED", "PRIMARY", "OBSTETRICAL", "0040"])
    dicom(tmp_path / "scans/c_scan.dcm", ImageType=["ORIGINAL", "PRIMARY", "OBSTETRICAL", "0001"])
    write_dicom(
        tmp_path / "scans/d_video.dcm", np.stack([picture(k) for k in range(4)]), "Doe^Jane", "1", "19700102", "F"
    )
    file = pydicom.dcmread(tmp_path / "scans/d_video.dcm")
    file.FrameTimeVector, file.FrameIncrementPointer = [0, 20, 20, 200], 0x00181065
    file.save_as(tmp_path / "scans/d_video.dcm")
    photo_, baby, scan, video = (" ".join(item.notes) for item in load_files(tmp_path / "scans").items)
    assert "screenshot" in photo_ and "a face is visible" in baby and "varies" in video
    assert not [word for word in ("screenshot", "face", "varies") if word in scan]


def test_two_folders_of_originals_never_share_a_clean_folder(tmp_path):
    photo(tmp_path / "one" / "patient01.png")
    photo(tmp_path / "two" / "patient01.png", 1)
    first, second = (approved(tmp_path / name).export() for name in ("one", "two"))
    assert first.out_dir != second.out_dir and first.exported == second.exported == 1
    # Chosen on purpose, it works, and nobody takes the name of somebody else
    third = approved(tmp_path / "two").export(first.out_dir)
    listed = list(csv.DictReader(io.StringIO((first.out_dir / "patients.csv").read_text())))
    assert third.exported == 1 and len(listed) == 2 and len({row["patient"] for row in listed}) == 2


def test_the_work_of_others_in_the_clean_folder_stays(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    done = session.export()
    (done.out_dir / "Jane_Doe.txt").write_text("mine")
    (done.out_dir / "broken.dcm").write_bytes(b"\0" * 128 + b"DICM" + b"damaged")
    clean = next(done.out_dir.glob("*.png"))
    cv2.imwrite(str(clean), read_pixels(clean).frames[0] // 2)
    session.skip(0)
    said = str(session.export())
    assert clean.exists() and (done.out_dir / "Jane_Doe.txt").read_text() == "mine"
    assert "1 file in the output folder changed after export" in said and "3 other files" in said and "Jane" not in said


def test_the_tables_know_what_became_of_a_copy_whose_original_is_gone(tmp_path):
    for k, name in enumerate(("gone", "changed", "kept", "still_there")):
        photo(tmp_path / "scans" / f"{name}.png", k)
    session = approved(tmp_path / "scans")
    out_dir = session.export().out_dir
    gone, changed, kept, _ = (out_dir / item.new_file for item in sorted(session.items, key=lambda item: item.number))
    for item in session.items[:3]:
        item.source.unlink()
    gone.unlink()
    changed.write_bytes(b"something else")
    said = str(approved(tmp_path / "scans").export())
    assert "1 file of an earlier export belongs to an original that is no longer in the input folder" in said
    assert "1 file in the output folder changed after export" in said and "1 earlier copy was not found" in said
    listed = {row["file"] for row in read_rows(out_dir / "patients.csv")[1]}
    assert listed == {path.name for path in out_dir.glob("*.png")} - {changed.name} and kept.name in listed
    states = {row["new_file"]: row["state"] for row in read_keys(tmp_path / "scans" / PRIVATE_FOLDER / KEY_FILE)}
    assert [states[path.name] for path in (gone, changed, kept)] == [REMOVED, NOT_OURS, WRITTEN]


def test_fields_that_this_tool_did_not_write_are_reported_without_their_values(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    folder = approved(tmp_path / "scans").export().out_dir
    path = dicom(folder / "other.dcm", PatientComments="Jane, with fever")
    file = pydicom.dcmread(path)
    file.private_block(0x0011, "ACME", create=True).add_new(1, "LO", "Jane")
    file.add_new(0x60003000, "OW", b"Jane")
    file.add_new(0x00100009, "LO", "Jane")  # no field of the standard
    file.save_as(path)
    said = field_report(folder)
    for field in ("Patient Comments", "Private fields", "Overlays and curves", "Unknown field"):
        assert field in said
    assert "Jane" not in said and "fever" not in said and "Jane" not in (folder / "fields_report.csv").read_text()


def test_own_columns_in_the_table_of_patients_are_not_lost(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    done = session.export()
    own = (done.out_dir / "patients.csv").read_text().replace("file,patient", "file,patient,age", 1)
    (done.out_dir / "patients.csv").write_text(own)
    with pytest.raises(DataError, match="columns other than"):
        session.export()
    assert (done.out_dir / "patients.csv").read_text() == own


@pytest.mark.parametrize(
    "out, keys, said",
    [
        ("scans/clean", None, "must be kept apart"),
        (".", None, "must be kept apart"),
        ("clean", "clean/private", "separate folders"),
    ],
)
def test_folders_that_would_mix_private_and_clean(out, keys, said, tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    with pytest.raises(DataError, match=said):
        session.export(tmp_path / out, keys and tmp_path / keys)


def test_a_folder_in_other_letters_is_the_same_folder(tmp_path, monkeypatch):
    """As on a Mac, where the path that a person typed keeps its capitals."""
    session = approved(photo(tmp_path / "scans/a.png").parent)
    monkeypatch.setattr(os.path, "samefile", lambda one, other: str(one).lower() == str(other).lower())
    for out in (tmp_path / "SCANS/clean", tmp_path / "Scans", Path(str(tmp_path).upper())):
        with pytest.raises(DataError, match="kept apart from the originals"):
            session.export(out)
    assert session.export(tmp_path / "scans_clean").exported == 1


@pytest.mark.skipif(sys.platform != "linux", reason="other systems have no such names")
def test_an_output_folder_that_would_end_the_program_is_refused(tmp_path):
    session = approved(photo(tmp_path / "scans/a.png").parent)
    out = tmp_path / os.fsdecode(b"M\xfcller")
    with pytest.raises(DataError, match="old encoding"):
        session.export(out)
    assert not out.exists()


def test_a_changed_private_table_is_refused(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    key_file = session.export().key_file
    key_file.write_text(key_file.read_text().replace(session.items[0].patient, "Jane Doe"))
    with pytest.raises(DataError, match="was modified and cannot be used"):
        session.export()


def test_the_area_a_person_set_becomes_the_fan(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = approved(tmp_path / "scans")
    assert session.items[0].area_shape == POINTED
    done = session.export()
    (fan,) = read_fans(done.out_dir / "fans.csv").values()
    assert abs(fan.apex_x - FAN_THERE.apex_x) < 5 and abs(fan.angle_max - FAN_THERE.angle_max) < 0.05
    assert fan.r_min == 0
    session.set_shape(0, WHOLE)
    session.approve(0)
    session.export()
    assert not read_fans(done.out_dir / "fans.csv")


def _away(corners: dict, name: str) -> float:
    """From the upper corner on the same side."""
    side = name.split("_")[1]
    return float(np.hypot(*np.subtract(corners[name], corners[f"upper_{side}"])))


def test_the_tip_of_a_fan_is_one_corner(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = load_files(tmp_path / "scans")
    item = session.items[0]
    assert item.area_shape == POINTED and item.corners["upper_left"] == item.corners["upper_right"]
    assert np.hypot(*np.subtract(item.corners["upper_left"], (FAN_THERE.apex_x, FAN_THERE.apex_y))) < 4
    for name in ("upper_left", "upper_right"):
        moved = item.moved(name, 150, 20)
        assert moved["upper_left"] == moved["upper_right"] == (150, 20)
        assert _away(moved, "lower_left") == pytest.approx(_away(moved, "lower_right"))  # one arc runs through both
        assert (
            max(
                np.abs(np.subtract(moved[f"lower_{side}"], item.corners[f"lower_{side}"])).max()
                for side in ("left", "right")
            )
            < 10
        )
    lower = item.moved("lower_left", *np.add(item.corners["lower_left"], (12, -5)))
    assert lower["upper_left"] == lower["upper_right"] == item.corners["upper_left"]
    session.set_corners(0, moved)
    assert item.area_shape == POINTED and item.keep[20, 150] and not item.keep[18, 150]


def test_upper_corners_that_are_pushed_together_become_the_tip(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = load_files(tmp_path / "scans")
    item = session.items[0]
    session.set_corners(
        0, dict(upper_left=(130, 40), upper_right=(190, 40), lower_left=(60, 180), lower_right=(260, 180))
    )
    assert item.area_shape == FAN
    apart = item.moved("upper_left", 150, 38)
    assert apart["upper_left"] == (150, 38) and apart["upper_right"][0] - 150 > 10
    for x in (184, 230):  # next to the other one, and past it
        together = item.moved("upper_left", x, 40)
        assert together["upper_left"] == together["upper_right"] and 30 < together["upper_left"][1] < 120
        assert _away(together, "lower_left") == pytest.approx(_away(together, "lower_right"))


def test_the_last_fan_comes_back_after_another_shape(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = load_files(tmp_path / "scans")
    item = session.items[0]
    found = dict(item.corners)
    for other in (RECTANGLE, WHOLE):
        session.set_shape(0, other)
        assert item.area_shape == other
        session.set_shape(0, POINTED)
        assert item.corners == found
    session.set_shape(0, FAN)  # the same sides, but without the upper end
    assert item.area_shape == FAN and item.corners["upper_right"][0] - item.corners["upper_left"][0] > 30
    assert {name: item.corners[name] for name in ("lower_left", "lower_right")} == {
        name: found[name] for name in ("lower_left", "lower_right")
    }
    session.set_shape(0, POINTED)
    assert np.allclose(list(item.corners.values()), list(found.values()))
    session.approve(0)
    session.set_shape(0, POINTED)  # it has this shape already, so nobody has to look again
    assert item.status == APPROVED
    # Also as a person has corrected it
    session.set_corners(0, item.moved("lower_left", item.corners["lower_left"][0] + 9, item.corners["lower_left"][1]))
    corrected = dict(item.corners)
    session.set_shape(0, WHOLE)
    session.set_shape(0, POINTED)
    assert item.corners == corrected != found

    for shape in (FAN, POINTED):
        session.set_shape(0, WHOLE)
        item._fan = None  # as in a picture in which none was found
        session.set_shape(0, shape)
        assert item.area_shape == shape and item.keep.mean() > 0.4


def test_a_fan_that_the_scanner_has_cut_off_stays_cut_off_until_a_person_wants_all_of_it(tmp_path):
    photo(tmp_path / "scans" / "a.png")
    session = load_files(tmp_path / "scans")
    item = session.items[0]
    window = {"window_upper_left": (100, 0), "window_lower_right": (219, 239)}
    session.set_corners(0, item.corners | window)
    assert item.area_shape == POINTED and item.keep[:, 100:220].any(0).all()
    assert not item.keep[:, :100].any() and not item.keep[:, 220:].any()
    session.approve(0)
    session.remember_decisions()
    session.export(tmp_path / "clean")
    kept = read_pixels(next((tmp_path / "clean").rglob("*.png"))).frames[0]
    assert not kept[:, :100].any() and not kept[:, 220:].any() and kept[150, 110:210].all()

    again = load_files(tmp_path / "scans")
    again.remember_decisions()
    assert again.items[0].status == APPROVED and again.items[0].corners == item.corners
    # It stays so while the corners are moved, and after another shape
    moved = item.moved("lower_left", item.corners["lower_left"][0] - 6, item.corners["lower_left"][1])
    assert {name: moved[name] for name in window} == window
    session.set_corners(0, moved)
    for other, back in ((RECTANGLE, POINTED), (WHOLE, POINTED), (FAN, POINTED)):
        session.set_shape(0, other)
        session.set_shape(0, back)
        assert not item.keep[:, :100].any() and item.corners.keys() > window.keys()
    session.approve(0)
    session.set_shape(0, POINTED)
    assert item.status == TO_REVIEW and not window.keys() & item.corners.keys() and item.keep[:, 60:100].any(0).all()
    session.approve(0)
    session.set_shape(0, POINTED)  # nothing more to change
    assert item.status == APPROVED


def _damaged(content: bytes, rng: np.random.Generator) -> Iterator[bytes]:
    """18 ways to damage a file: cut off, or partly overwritten, mostly near the start, where the header is."""
    for share in (0, 0.0005, 0.005, 0.05, 0.5, 0.95):
        yield content[: int(len(content) * share)]
    for k in range(12):
        size, room = int(rng.integers(1, 400)), min(len(content), 3000 if k < 9 else len(content))
        at = int(rng.integers(0, max(1, room - size)))
        yield content[:at] + (bytes(size) if k % 3 == 0 else rng.bytes(size)) + content[at + size :]


def test_damaged_files_stop_nothing_and_name_nobody(tmp_path, capfd, caplog):
    good, folder, rng, n = tmp_path / "good", tmp_path / "scans", np.random.default_rng(0), 0
    frames = np.stack([picture(seed) for seed in range(5)])
    photo(good / "maria_example.png")
    write_video(good / "testcase_anna.avi", np.stack([frames] * 3, axis=-1), 25)
    for name, shown in (("testcase_1.dcm", frames), ("testcase_2.dcm", frames[:1])):
        write_dicom(good / name, shown, "Testcase^Anna", "4711", "19500101", "F")
    for path in sorted(good.iterdir()):
        for content in _damaged(path.read_bytes(), rng):
            copy = folder / f"{n}" / path.name
            copy.parent.mkdir(parents=True)
            copy.write_bytes(content)
            n += 1
    assert n == 72
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        session = load_files(folder)
        assert len(session.items) + len(session.problems) == n and len(session.problems) > 20
        for i, item in enumerate(session.items):
            if not item.undecided:
                session.approve(i)
        summary = session.export()
        found = find_patient_details(folder)
    assert summary.exported and found
    said = [session, *session.problems, *session.notes, summary, summary.fields, found, *(one.message for one in heard)]
    text = " ".join(map(str, [*said, *capfd.readouterr(), caplog.text])).lower()
    for name in ("testcase", "anna", "maria", "example", "miller", "jones", "19500101"):
        assert name not in text
    for path in summary.out_dir.glob("*.*"):
        content = path.read_bytes().lower()
        assert not any(name in content for name in (b"testcase", b"maria", b"miller", b"jones"))
