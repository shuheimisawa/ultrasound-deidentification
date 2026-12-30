"""The rules of docs/how_it_works.md that no other test states in one place: what is written, and what never changes."""

import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest

from ultrasound_deidentification.clean_copies import CLEAN_FOLDER
from ultrasound_deidentification.deidentify import load_files
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import APPROVED, SKIPPED, TO_REVIEW
from ultrasound_deidentification.privacy_check import find_patient_details
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, PRIVATE_FOLDER, REPORT_FILE

TABLES = {PATIENTS_FILE, REPORT_FILE, "fans.csv", "regions.csv"}


@pytest.fixture
def scans(raw_scans: Path, tmp_path: Path) -> Path:
    """A copy of the four made-up scans, because the private folder is written into the folder of the originals."""
    return shutil.copytree(raw_scans, tmp_path / "scans")


def originals(folder: Path) -> dict[str, tuple[str, int]]:
    """Content and time of the last change of every file that was in the folder before the program came."""
    return {
        path.relative_to(folder).as_posix(): (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and PRIVATE_FOLDER not in path.parts
    }


def test_no_original_is_changed_by_opening_approving_and_writing(scans):
    before = originals(scans)
    session = load_files(scans)
    session.remember_decisions()
    session.approve(*range(len(session.items)))
    done = session.export()
    assert done.exported == len(before) == 4
    assert originals(scans) == before  # the same files with the same bytes, and no other file beside them


def test_nothing_is_written_outside_the_private_folder_before_an_approval(scans):
    session = load_files(scans)
    session.remember_decisions()
    assert {item.status for item in session.items} == {TO_REVIEW}
    with pytest.raises(DataError, match="No file is approved"):
        session.export()
    assert not (scans.parent / CLEAN_FOLDER).exists()
    assert [path.name for path in scans.parent.iterdir()] == [scans.name]


def test_only_approved_files_are_written(scans):
    session = load_files(scans)
    session.approve(0)
    session.skip(1)
    assert [item.status for item in session.items] == [APPROVED, SKIPPED, TO_REVIEW, TO_REVIEW]
    done = session.export()
    copies = {path.name for path in done.out_dir.iterdir()} - TABLES
    assert copies == {session.items[0].new_file} and (done.exported, done.skipped, done.not_reviewed) == (1, 1, 2)


def test_every_pixel_outside_the_approved_region_is_black_in_the_copy(scans):
    session = load_files(scans)
    stills = [i for i, item in enumerate(session.items) if item.kind == "photo"]
    assert stills
    session.approve(*stills)
    done = session.export()
    for item in (session.items[i] for i in stills):
        copy = cv2.imdecode(np.fromfile(done.out_dir / item.new_file, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert not item.keep.all() and item.keep.any()
        assert not copy[~item.keep].any() and copy[item.keep].any()


def test_the_check_reports_every_file_that_this_program_did_not_write(clean_scans, tmp_path):
    folder = shutil.copytree(clean_scans, tmp_path / "clean")
    assert not find_patient_details(folder)
    added = [folder / name for name in ("labels.csv", "classes.txt", "annotations.json", "pixels.csv", "notes.txt")]
    for path in added:
        path.write_text("file,label\n", encoding="utf-8")
    (folder / "outlines_of_4711").mkdir()
    labelled = next(folder.glob("*.dcm"))
    header = pydicom.dcmread(labelled)
    header.ImageComments = "healthy"
    header.save_as(labelled)
    found = find_patient_details(folder)
    assert {finding.path for finding in found} == {*added, folder / "outlines_of_4711", labelled}
    assert "Image Comments" in next(finding.where for finding in found if finding.path == labelled)
