"""A recording has one fan. The one that a person approved must reach the training, for every frame."""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ultrasound_deidentification._slicer.image_area import CORNERS
from ultrasound_deidentification.config import Fan
from ultrasound_deidentification.deidentify import RECTANGLE, load_files
from ultrasound_deidentification.geometry import (
    FANS_FILE,
    read_fans,
    render_fan,
)
from ultrasound_deidentification.item import FAN, FANS
from ultrasound_deidentification.privacy_check import field_report, find_patient_details
from ultrasound_deidentification.who_is_who import REPORT_FILE

PROBE = Fan(160, -20, np.radians(-32), np.radians(32), 45, 250)


def overlap(a: Fan | None, b: Fan, shape: tuple[int, int]) -> float:
    if a is None:
        return 0
    one, other = render_fan(a, shape), render_fan(b, shape)
    return (one & other).sum() / (one | other).sum()


def heart_with_dark_sides() -> np.ndarray:
    """Eight frames (T, H, W) in which a rib covers another part of the fan each time."""
    shape, rng = (256, 320), np.random.default_rng(0)
    frames = np.where(render_fan(PROBE, shape), rng.integers(60, 200, (8, *shape)), 0).astype(np.uint8)
    for t, frame in enumerate(frames):
        side = -32 if t % 2 else 32
        frame[render_fan(Fan(160, -20, *np.radians(sorted((side, side / 4))), 45, 250), shape)] = 0
    return frames


@pytest.fixture(scope="module")
def cleaned(raw_scans: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, tuple]]:
    """The clean folder, and the approved area of every clean file."""
    session = load_files(shutil.copytree(raw_scans, tmp_path_factory.mktemp("fans") / "scans"))
    for i, item in enumerate(session.items):
        if item.area_shape in FANS:  # a person moves a corner, so the approved fan is not the one that was found
            x, y = item.corners["lower_left"]
            session.set_corners(i, item.moved("lower_left", x + 6, y - 4))
        session.approve(i)
    done = session.export()
    return done.out_dir, {item.new_file: (item.area_shape, item.keep) for item in session.items}


def test_the_clean_folder_holds_the_approved_fans(cleaned):
    folder, areas = cleaned
    fans = read_fans(folder / FANS_FILE)
    assert fans and set(fans) == {name for name, (shape, _) in areas.items() if shape in FANS}
    for name, fan in fans.items():
        assert np.mean(render_fan(fan, areas[name][1].shape) != areas[name][1]) < 1e-3
    assert not [
        finding for finding in find_patient_details(folder) if finding.where == FANS_FILE or "fans" in str(finding)
    ]


def test_words_in_the_table_of_fans_are_reported(cleaned, tmp_path):
    folder = shutil.copytree(cleaned[0], tmp_path / "clean")
    text = (folder / FANS_FILE).read_text(encoding="utf-8-sig")
    (folder / FANS_FILE).write_text(text.replace("bottom_radius", "bottom_radius,comment", 1), encoding="utf-8")
    assert any("more than the shape" in str(finding) for finding in find_patient_details(folder))
    (folder / FANS_FILE).write_text(text + "Anna Testcase,1,2,3,4,5,6 cm\n", encoding="utf-8")
    assert any("more than the shape" in str(finding) for finding in find_patient_details(folder))


@pytest.mark.parametrize(
    "row",
    [
        "Anna Testcase,,,,",
        "other,OperatorsName,removed,Anna Testcase,1",
        "other,AnnaTestcase,removed,,1",
        "Image,PixelData,Anna Testcase,,1",
        "Image,PixelData,kept,,Anna",
        "other,OperatorsName,removed,,1,Anna Testcase",
        "Patient age and sex,PatientSex,retained on request,Anna Testcase,1",
        "Patient age and sex,PatientAge,retained on request,19500201,1",
        "Position in examination,SeriesNumber,counted anew,series 19500201,1",
        "Position in examination,PatientName,kept,Anna Testcase,1",
        "Pixel size,PixelSpacing,kept,Anna Testcase,1",
        "Frame time (cine loops),FrameTime,kept,19500201 ms,1",
        "Examination type,BodyPartExamined,kept,HEART or ANNA,1",
        "Image,PixelData,kept,Anna Testcase,1",
        "Patient name and ID,PatientName,replaced,Anna Testcase,1",
        "Scanner maker and model,Manufacturer,retained on request,Anna Testcase,1",
        "other,OperatorsName,removed,,19500201",
        '"Dates, shifted",StudyDate,retained on request,1950-02-01,1',
        "Patient age and sex,PatientAge,retained on request,095Y,1",
        "Patient age and sex,PatientAge,removed on request,095Y,1",
    ],
)
def test_words_in_the_field_report_are_reported(cleaned, tmp_path, row):
    folder = shutil.copytree(cleaned[0], tmp_path / "clean")
    field_report(folder, Counter({"OperatorsName": 2, "AcquisitionDate": 1, "(private)": 3}))
    assert not find_patient_details(folder)
    with (folder / REPORT_FILE).open("a", encoding="utf-8") as file:
        file.write(row + "\n")
    assert any("was modified" in str(finding) for finding in find_patient_details(folder))


def test_a_field_report_without_its_files_is_reported(cleaned, tmp_path):
    folder = shutil.copytree(cleaned[0], tmp_path / "clean")
    field_report(folder)
    (tmp_path / "other" / "healthy").mkdir(parents=True)
    shutil.copy(folder / REPORT_FILE, tmp_path / "other" / "healthy")
    assert "does not match" in str(find_patient_details(tmp_path / "other"))


def test_a_fan_that_is_kept_as_a_rectangle_is_not_in_the_table(raw_scans, tmp_path):
    """Its sides lean by less than a tenth of their height. The table said fan, and the copy held the rectangle."""
    (tmp_path / "scans").mkdir()
    shutil.copy(raw_scans / "maria_example_breast.png", tmp_path / "scans")
    session = load_files(tmp_path / "scans")
    item = session.items[0]
    for lean, is_fan in ((40, False), (90, True)):
        ends = ((400, 100), (600, 100), (400 - lean, 700), (600 + lean, 700))
        session.set_corners(0, dict(zip(CORNERS, ends)))
        assert item.area_shape == FAN and (item.fan is not None) == is_fan
        session.approve(0)
        fans = read_fans(session.export().out_dir / FANS_FILE)
        assert len(fans) == is_fan
        for fan in fans.values():
            assert np.mean(render_fan(fan, item.shape) != item.area) < 1e-3
        session.set_corners(0, {name: (x, y - 1) for name, (x, y) in item.corners.items()})


def test_a_new_export_keeps_the_fans_of_files_that_stay_and_drops_the_others(raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    for i in range(len(session.items)):
        session.approve(i)
    first = session.export()
    before = read_fans(first.out_dir / FANS_FILE)
    with_fan = [i for i, item in enumerate(session.items) if item.area_shape in FANS]
    session.set_shape(with_fan[0], RECTANGLE)
    session.approve(with_fan[0])
    session.skip(with_fan[1])
    session.export()
    after = read_fans(first.out_dir / FANS_FILE)
    assert len(after) == len(before) - 2 and set(after) <= set(before)
