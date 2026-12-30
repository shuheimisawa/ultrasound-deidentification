"""`regions.csv` has to say of every copy which of its pixels are ultrasound image, whatever the shape of the region."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from ultrasound_deidentification._slicer.image_area import CORNERS, SECOND, STRETCH, WINDOW, rectangle_corners
from ultrasound_deidentification.deidentify import load_files
from ultrasound_deidentification.privacy_check import find_patient_details
from ultrasound_deidentification.regions import REGION_COLUMNS, REGIONS_FILE, read_regions

CURVED = dict(zip(CORNERS, ((330, 120), (470, 120), (150, 520), (650, 520))))
SMALL = dict(zip(CORNERS, ((150, 120), (250, 120), (60, 420), (340, 420))))
AREAS = {
    "curved": ("fan", CURVED),
    "pointed": ("pointed fan", dict(zip(CORNERS, ((400, 60), (400, 60), (150, 520), (650, 520))))),
    "upside_down": ("fan", dict(zip(CORNERS, ((470, 520), (330, 520), (650, 120), (150, 120))))),
    "cut_off": ("fan", CURVED | dict(zip(WINDOW, ((220, 120), (580, 560))))),
    "stretched": ("fan", CURVED | {STRETCH: (0.8123456, 1.0)}),
    "linear": ("rectangle", rectangle_corners(200, 80, 600, 500)),
    "nearly_upright": ("rectangle", dict(zip(CORNERS, ((210, 80), (590, 80), (200, 500), (600, 500))))),
    "two_fans": ("fan", SMALL | {SECOND: (400, 0)}),
    "two_linear": ("rectangle", rectangle_corners(50, 80, 350, 500) | {SECOND: (400, 0)}),
    "whole": ("whole image", None),
}


@pytest.fixture(scope="module")
def cleaned(tmp_path_factory: pytest.TempPathFactory):
    """The clean folder, and the new file of each of AREAS. No pixel of the originals is black."""
    scans, rng = tmp_path_factory.mktemp("regions") / "scans", np.random.default_rng(1)
    scans.mkdir()
    for name in AREAS:
        cv2.imwrite(str(scans / f"{name}.png"), rng.integers(60, 200, (600, 800), np.uint8))
    session = load_files(scans, remove_text=False)
    for i, item in enumerate(session.items):
        _, corners = AREAS[item.source.stem]
        if corners is None:
            session.set_shape(i, "Whole image")
        else:
            session.set_corners(i, corners)
        session.approve(i)
    return session.export().out_dir, {item.source.stem: item.new_file for item in session.items}


@pytest.mark.parametrize("name", AREAS)
def test_the_mask_is_what_the_copy_shows(cleaned, name):
    folder, files = cleaned
    region = read_regions(folder / REGIONS_FILE)[files[name]]
    shown = cv2.imread(str(folder / files[name]), cv2.IMREAD_GRAYSCALE) > 0
    assert region.shape == AREAS[name][0]
    assert region.mask().shape == shown.shape and np.mean(region.mask() != shown) < 1e-4


def test_every_copy_has_a_line_and_the_check_accepts_the_table(cleaned):
    folder, files = cleaned
    assert set(read_regions(folder / REGIONS_FILE)) == set(files.values())
    assert REGIONS_FILE not in str(find_patient_details(folder, search_text=False))


@pytest.mark.parametrize("change", ["a column", "a name", "a word", "one end of a window", "no size"])
def test_anything_else_in_the_table_is_reported(cleaned, tmp_path, change):
    folder = shutil.copytree(cleaned[0], tmp_path / "clean")
    table = folder / REGIONS_FILE
    header, *lines = table.read_text(encoding="utf-8-sig").splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith(cleaned[1]["linear"]))
    cells = lines[at].split(",")
    if change == "a column":
        header, lines = f"{header},comment", [f"{line},Anna" for line in lines]
    elif change == "a name":
        cells[REGION_COLUMNS.index("shape")] = "Anna Testcase"
    elif change == "a word":
        cells[REGION_COLUMNS.index("upper_left_x")] = "Anna"
    elif change == "one end of a window":
        cells[REGION_COLUMNS.index(f"{WINDOW[0]}_x")] = cells[REGION_COLUMNS.index(f"{WINDOW[0]}_y")] = "5"
    else:
        cells[REGION_COLUMNS.index("width")] = "0"
    if change != "a column":
        lines[at] = ",".join(cells)
    table.write_text("\n".join([header, *lines]), encoding="utf-8")
    assert "more than the region" in str(find_patient_details(folder, search_text=False))


def test_a_new_export_keeps_the_lines_of_copies_that_stay(raw_scans: Path, tmp_path: Path):
    """Also those of another input folder in the same output folder."""
    out, sessions = tmp_path / "clean", []
    for name in ("one", "two"):
        sessions.append(session := load_files(shutil.copytree(raw_scans, tmp_path / name)))
        for i in range(len(session.items)):
            session.approve(i)
        session.export(out)
    first, second = sessions
    first.skip(0)
    first.export(out)
    left = {item.new_file for item in [*first.items[1:], *second.items]}
    assert set(read_regions(out / REGIONS_FILE)) == left
