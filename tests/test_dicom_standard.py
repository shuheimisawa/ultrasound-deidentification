"""The clean files follow the DICOM standard, as dicom-validator checks it. Downloads the standard once (41 MB)."""

import argparse
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.datadict import keyword_for_tag

from ultrasound_deidentification._slicer.dicom_header import LOSSLESS, PRESETS, Copy, write_clean_dicom

pytest.importorskip("dicom_validator")
STANDARD = Path(os.environ.get("DICOM_STANDARD", Path.home() / ".cache/ultrasound_deidentification/dicom_standard"))


# Ultrasound files keep the size of a pixel somewhere else, but programs such as SimpleITK look only here. The standard
# allows such an addition (PS3.2, "Standard Extended SOP Class")
ADDED = ["PixelSpacing"]


@pytest.fixture(scope="module")
def wrong() -> Callable[[Path], list[str]]:
    """The fields of a file that do not follow the standard."""
    from dicom_validator.command_line_utils import dicom_info_from_args
    from dicom_validator.validator.dicom_file_validator import DicomFileValidator

    edition = "local" if STANDARD.is_dir() else "current"
    standard = dicom_info_from_args(
        argparse.Namespace(standard_path=str(STANDARD), edition=edition, revision=None, recreate_json=False)
    )
    if standard is None:
        pytest.skip("The DICOM standard could not be downloaded.")

    def look(path: Path) -> list[str]:
        (result,) = DicomFileValidator(standard).validate(str(path)).values()
        fields = [keyword_for_tag(field.tag) for part in result.module_errors.values() for field in part]
        assert result.errors == len(fields)
        return fields

    return look


@pytest.mark.parametrize(
    "shape",
    [(1, 48, 64), (5, 48, 64), (1, 48, 64, 3), (5, 48, 64, 3)],
    ids=["photo", "video", "colour photo", "colour video"],
)
@pytest.mark.parametrize("lossless", [False, True], ids=["jpeg", "lossless"])
@pytest.mark.parametrize("options", [(), *PRESETS.values()], ids=["none", "standard", "all"])
def test_clean_files_follow_the_standard(shape, options, lossless, raw_scans, tmp_path, wrong, caplog):
    source = pydicom.dcmread(next(raw_scans.rglob("*.dcm")), stop_before_pixels=True)
    path, keep = tmp_path / "clean.dcm", np.zeros(shape[1:3], bool)
    keep[5:40, 10:60] = True
    source.StageNumber, source.BodyPartExamined, source.ImageType = 1, "HEART", ["ORIGINAL", "PRIMARY", "TTE", "0001"]
    kept = frozenset([*options, LOSSLESS] if lossless else options)
    about = Copy("patient000001", "0" * 64, b"secret", (1, 2), options=kept, shift=-100)
    write_clean_dicom(path, np.full(shape, 90, np.uint8), source, keep, 30.0, about)
    assert wrong(path) == (ADDED if options else []), caplog.text


def test_the_made_up_originals_follow_the_standard_too(raw_scans, tmp_path, wrong, caplog):
    path = next(raw_scans.rglob("*.dcm"))
    assert wrong(path) == [], caplog.text
    ds = pydicom.dcmread(path)
    del ds.Modality
    ds.save_as(tmp_path / "wrong.dcm")
    assert wrong(tmp_path / "wrong.dcm") == ["Modality"]  # the validator is awake
