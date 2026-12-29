"""What may be in the header of a clean DICOM file, and what may stay in a file name."""

from __future__ import annotations

import hashlib
import io
import re
import time
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.datadict import DicomDictionary
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from ultrasound_deidentification import __version__
from ultrasound_deidentification._slicer.dicom_header import (
    AGE,
    ASSUMED_RATE,
    DATES,
    EXAM,
    LOSS_BEFORE,
    MAKER,
    MEAN_STEPS,
    MODEL,
    OPTION_OF,
    OPTIONS,
    PIXEL_SIZE,
    PRESETS,
    SEX,
    STANDARD,
    WHOLE_PICTURE,
    Copy,
    Place,
    _jpeg,
    checked_age,
    count_anew,
    how_made,
    kind_of_picture,
    pixel_spacing,
    region_spacing,
    scanner_names,
    shifted,
    write_clean_dicom,
)
from ultrasound_deidentification.files import scales_on_screen
from ultrasound_deidentification.names import is_harmless, may_name_someone, shown_name
from ultrasound_deidentification.privacy_check import (
    HARMLESS_VALUES,
    OUR_UID,
    field_names,
    field_report,
    find_patient_details,
    what_happens,
)
from ultrasound_deidentification.tables import read_rows
from ultrasound_deidentification.who_is_who import REPORT_FILE

ALL = np.ones((32, 32), bool)
COPY = Copy("patient000001", original="0" * 64, secret=b"k" * 32)
EVERY = replace(COPY, options=frozenset(OPTIONS), shift=-400)


def _make_phi_source() -> Dataset:
    ds = Dataset()
    ds.SOPInstanceUID = "1.2.840.10008.1.2.3.4.5"
    ds.SeriesInstanceUID = "1.2.840.10008.1.2.3.4"
    ds.StudyInstanceUID = "1.2.840.10008.1.2.3"
    ds.PatientName = "Doe^Jane"
    ds.PatientID = "MRN987654"
    ds.PatientBirthDate = "19300514"
    ds.PatientAge = "095Y"
    ds.PatientSex = "F"
    ds.StudyDate = "20250615"
    ds.AcquisitionDate = "20250615"
    ds.StudyTime = "142359"
    ds.InstitutionName = "General Hospital Indianapolis"
    ds.ReferringPhysicianName = "Smith^John"
    ds.Manufacturer = "GE Healthcare"
    ds.ManufacturerModelName = "Vivid E95"
    ds.StudyDescription = "Echo for Jane Doe"
    ds.StationName = "ECHO-ROOM-3"
    # Private tag carrying PHI that a denylist could easily miss
    ds.add_new((0x0011, 0x1010), "LO", "SECRET_PRIVATE_PHI_JANE_DOE")
    return ds


def test_write_clean_dicom_strips_all_phi_and_private_tags(tmp_path: Path) -> None:
    src = _make_phi_source()
    frames = np.full((2, 64, 64), 120, dtype=np.uint8)
    keep = np.ones((64, 64), dtype=bool)
    out_path = tmp_path / "clean.dcm"

    is_clear, refused = write_clean_dicom(out_path, frames, src, keep, 30.0, COPY)

    assert is_clear is True
    assert refused == []

    clean = pydicom.dcmread(out_path)
    assert str(clean.PatientName) == "patient000001"
    assert str(clean.PatientID) == "patient000001"
    assert str(clean.PatientBirthDate) == ""
    assert str(clean.StudyDate) == ""
    assert str(clean.StudyTime) == ""
    assert str(clean.ReferringPhysicianName) == ""
    assert str(clean.Manufacturer) == ""
    assert "ManufacturerModelName" not in clean
    assert "InstitutionName" not in clean
    assert "StudyDescription" not in clean
    assert "StationName" not in clean
    assert (0x0011, 0x1010) not in clean

    # Nothing about the patient stays unless a person chooses it
    assert "PatientAge" not in clean and clean.PatientSex == ""
    assert clean.PatientIdentityRemoved == "YES"
    assert clean.BurnedInAnnotation == "NO"
    assert clean.LongitudinalTemporalInformationModified == "REMOVED"
    assert int(clean.NumberOfFrames) == 2

    # UIDs must be remapped and never equal original values
    assert clean.SOPInstanceUID != src.SOPInstanceUID
    assert clean.SeriesInstanceUID != src.SeriesInstanceUID
    assert clean.StudyInstanceUID != src.StudyInstanceUID

    # Age >= 90 must be clamped to 090Y per HIPAA Safe Harbor
    write_clean_dicom(out_path, frames, src, keep, 30.0, replace(COPY, options=frozenset([AGE, SEX])))
    clean = pydicom.dcmread(out_path)
    assert (clean.PatientAge, clean.PatientSex) == ("090Y", "F")


SECRET = "Mustermann"  # stands for a name, in every field that can hold text


def _planted(vr: str) -> object:
    # The most telling value that a field of this kind can hold
    values = {
        "PN": f"{SECRET}^Erika",
        "DA": "19770309",
        "TM": "071533.918273",
        "DT": "19770309071533",
        "UI": "1.2.840.19770309.71533",
        "AS": "077Y",
        "CS": SECRET.upper(),
        "UR": f"https://{SECRET}.example",
    }
    if vr in values:
        return values[vr]
    if vr in ("DS", "IS"):
        return "19770309"
    if vr in ("FL", "FD", "SL", "UL", "SV", "UV"):
        return 19770309
    if vr in ("SS", "US"):
        return 7715
    if vr == "AT":
        return 0x19770309
    if vr.startswith("O") or vr == "UN":
        return SECRET.encode() * 4
    return SECRET


def _everything() -> Dataset:
    """A header with every field that the DICOM standard knows, each with a planted value, once more inside a
    sequence, and with private fields."""
    ds, inner = Dataset(), Dataset()
    for tag, (vr, *_, keyword) in DicomDictionary.items():
        kind = vr.split(" or ")[0]
        if not keyword or kind in ("SQ", "NONE") or tag >> 16 in (0x0000, 0x0002, 0x7FE0) or tag >> 16 == 0xFFFE:
            continue
        for part in (ds, inner):
            part.add_new(tag, kind, _planted(kind))
    sequences = [tag for tag, (vr, *_) in DicomDictionary.items() if vr == "SQ"]
    for tag in sequences:
        ds.add_new(tag, "SQ", Sequence([inner]))
    for group in (0x0009, 0x0011, 0x0019, 0x200D, 0x7FE1):  # odd numbers: private, every maker has some
        ds.add_new((group, 0x0010), "LO", f"{SECRET} MEDICAL")
        ds.add_new((group, 0x1001), "LO", SECRET)
        ds.add_new((group, 0x1002), "UN", SECRET.encode())
        ds.add_new((group, 0x1003), "SQ", Sequence([inner]))
    return ds


@pytest.mark.parametrize("options", [(), STANDARD, tuple(OPTIONS)], ids=["none", "standard", "all"])
def test_no_field_of_the_whole_standard_gets_through(options, tmp_path: Path) -> None:
    source, path = _everything(), tmp_path / "clean.dcm"
    assert len(source) > 5000
    about = replace(COPY, options=frozenset(options), shift=-400)
    write_clean_dicom(path, np.full((2, 32, 32), 9, np.uint8), source, ALL, 25.0, about)
    content = path.read_bytes()
    allowed = {"PatientAge"} if AGE in options else set()
    for trace in (SECRET, SECRET.upper(), "Erika", "19770309", "071533.918273"):
        assert trace.encode() not in content, trace
    clean = pydicom.dcmread(path)
    same = {
        each.keyword
        for each in clean.iterall()
        if each.VR != "SQ" and each.keyword in source and each.value and each.value == source[each.keyword].value
    }
    assert same == allowed


def _detailed_source() -> Dataset:
    """A header in which every field that can be kept holds something that may be kept."""
    src = _make_phi_source()
    src.BodyPartExamined, src.ImageLaterality, src.Laterality, src.TransducerType = "KIDNEY", "L", "L", "LINEAR"
    src.ImageType, src.PixelSpacing = ["ORIGINAL", "PRIMARY", "ABDOMINAL", "0011"], [0.29, 0.31]
    src.StageNumber = src.NumberOfStages = src.ViewNumber = src.NumberOfViewsInStage = 2
    src.ContentDate = "20250615"
    return src


@pytest.mark.parametrize("name", OPTIONS)
def test_each_choice_keeps_its_own_fields_and_no_other(name: str, tmp_path: Path) -> None:
    src = _detailed_source()
    none = field_names(_clean(tmp_path, src, about=replace(EVERY, options=frozenset())))
    # ImageType is always there, but without the kind of exam
    assert not none & OPTION_OF.keys() - {"ImageType"}
    clean = _clean(tmp_path, src, about=replace(EVERY, options=frozenset([name])))
    added = field_names(clean) - none
    assert added <= {*OPTIONS[name].fields} and (added or name == EXAM)
    assert ("ABDOMINAL" in clean.ImageType) == (name == EXAM) and "0011" in clean.ImageType
    assert not [each for each in find_patient_details(tmp_path) if "fields" in each.what]
    rest = field_names(_clean(tmp_path, src, about=replace(EVERY, options=frozenset({*OPTIONS} - {name}))))
    assert not rest & {*OPTIONS[name].fields} - {"ImageType"}


@pytest.mark.parametrize("options", PRESETS.values(), ids=PRESETS)
def test_what_the_page_says_about_a_field_is_what_happens_to_it(options, tmp_path: Path) -> None:
    """The front page lists the fields of the originals as kept, replaced or removed, before anything is written."""
    for source in (_everything(), _detailed_source()):
        clean = _clean(tmp_path, source, frames=2, about=replace(EVERY, options=frozenset(options)))
        present = field_names(clean)
        for name in field_names(source):
            says = "kept" if OPTION_OF.get(name) in options else what_happens(name)
            if says == "removed" and name != "ImageType":
                assert name not in present, name
            elif says == "replaced" and name in present:
                assert clean[name].value != source[name].value, name
    assert {"PatientName", "PatientID", "StudyInstanceUID"} <= {n for n in present if what_happens(n) == "replaced"}
    assert what_happens("PatientBirthDate") == what_happens("InstitutionName") == what_happens("(private)") == "removed"


def test_the_check_finds_a_private_field_that_was_added_to_a_copy(tmp_path: Path) -> None:
    clean = _clean(tmp_path, _make_phi_source())
    assert not find_patient_details(tmp_path)
    clean.private_block(0x0011, "A SCANNER", create=True).add_new(0x01, "LO", "something")
    clean.save_as(next(tmp_path.glob("*.dcm")))
    (found,) = find_patient_details(tmp_path)
    assert "private DICOM fields" in found.what and "something" not in str(found)


def test_without_its_size_a_pixel_keeps_its_proportions(tmp_path: Path) -> None:
    src = _make_phi_source()
    src.PixelSpacing = [0.2, 0.4]
    clean = _clean(tmp_path, src, about=replace(COPY, options=frozenset({*STANDARD} - {PIXEL_SIZE})))
    assert "PixelSpacing" not in clean and "SequenceOfUltrasoundRegions" not in clean
    assert list(clean.PixelAspectRatio) == [500, 1000] and not find_patient_details(tmp_path)


def test_a_study_belongs_to_one_patient_and_an_image_uid_to_one_file(tmp_path: Path) -> None:
    src, clean = _make_phi_source(), []
    for number, patient in enumerate(("patient000001", "patient000001", "patient000002")):
        # The originals mix the patients up: all three have the same UIDs
        about = replace(COPY, patient=patient, original=hashlib.sha256(bytes([number])).hexdigest())
        path = tmp_path / f"{number}.dcm"
        write_clean_dicom(path, np.full((1, 32, 32), 9, np.uint8), src, ALL, 1.0, about)
        clean.append(pydicom.dcmread(path))
    assert len({ds.SOPInstanceUID for ds in clean}) == 3
    assert clean[0].StudyInstanceUID == clean[1].StudyInstanceUID != clean[2].StudyInstanceUID
    assert clean[0].SeriesInstanceUID == clean[1].SeriesInstanceUID != clean[2].SeriesInstanceUID


def test_the_same_picture_gets_the_same_uids_in_every_export(tmp_path: Path) -> None:
    src, one, part = _make_phi_source(), np.full((1, 32, 32), 9, np.uint8), ALL.copy()
    part[:4] = False

    def uids(about: Copy = COPY, keep: np.ndarray = ALL) -> list[str]:
        write_clean_dicom(tmp_path / "clean.dcm", one, src, keep, 1.0, about)
        clean = pydicom.dcmread(tmp_path / "clean.dcm")
        return [clean.StudyInstanceUID, clean.SeriesInstanceUID, clean.SOPInstanceUID]

    first = uids()
    # Its place in the exam and what is known about the text there may change without making it another picture
    assert uids() == uids(replace(COPY, numbers=(2, 7))) == uids(replace(COPY, text_stays=True)) == first
    for other in (uids(keep=part), uids(replace(COPY, options=frozenset(DATES)))):
        assert other[:2] == first[:2] and other[2] != first[2]  # another picture of the same series
    assert not set(first) & set(uids(replace(COPY, secret=b"z" * 32)))
    del (
        src.StudyInstanceUID,
        src.SeriesInstanceUID,
    )  # without a study in the original, the new one is no accident either
    assert uids() == uids() != first


def test_what_the_file_says_about_itself_is_true(tmp_path: Path) -> None:
    src, one = _make_phi_source(), np.full((1, 32, 32), 9, np.uint8)
    src.ContentDate = src.StudyDate
    path = tmp_path / "patient000001_0123abcd.dcm"
    for options in ((), STANDARD, (MAKER, MODEL), (*STANDARD, *DATES), (AGE,), (SEX,), tuple(OPTIONS)):
        write_clean_dicom(path, one, src, ALL, 1.0, replace(COPY, options=frozenset(options), shift=-400))
        clean = pydicom.dcmread(path)
        assert how_made(clean) == [name for name in OPTIONS if name in options]
        method = clean.DeidentificationMethod
        method = [method] if isinstance(method, str) else list(method)
        assert __version__ in method[0] and max(map(len, method)) <= 64  # the longest text that DICOM allows here
        assert any("age (90 and more as 90)" in text for text in method) == (AGE in options)
        codes = {code.CodeValue for code in clean.DeidentificationMethodCodeSequence}
        assert "113109" not in codes  # it would promise the serial number of the scanner as well
        assert len(codes) == len(clean.DeidentificationMethodCodeSequence)
        assert ("113107" in codes) == (DATES[0] in options) and ("113108" in codes) == bool({AGE, SEX} & {*options})
        found = find_patient_details(tmp_path)
        assert not [each for each in found if "fields" in each.what] and len(found.chosen) == len(
            {*options} - {*STANDARD}
        )
    assert clean.file_meta.ImplementationVersionName == f"US_DEID {__version__}"
    assert WHOLE_PICTURE in clean.DerivationDescription


def test_all_files_of_a_patient_say_the_same_about_the_patient(tmp_path: Path) -> None:
    """The method and its codes are about the patient. Where they differ, a program that compares files complains."""
    src, some, methods = _make_phi_source(), ALL.copy(), set()
    some[:9] = False
    for keep, text in ((ALL, False), (some, False), (ALL, True)):
        write_clean_dicom(
            tmp_path / "clean.dcm",
            np.full((1, 32, 32), 9, np.uint8),
            src,
            keep,
            1.0,
            replace(COPY, text_stays=text, some_text_stays=True),
        )
        clean = pydicom.dcmread(tmp_path / "clean.dcm")
        methods.add(str([clean.DeidentificationMethod, clean.DeidentificationMethodCodeSequence]))
        assert (clean.get("BurnedInAnnotation") == "NO") == (not text)
        del src.PatientAge  # one file does not know the age
        src.PatientAge = None
    assert len(methods) == 1 and "113101" not in methods.pop()  # clean pixels are promised for all files or for none


def test_only_words_of_the_standard_get_through(tmp_path: Path) -> None:
    src = _make_phi_source()
    known = {
        "BodyPartExamined": "HEART",
        "ImageLaterality": "L",
        "TransducerType": "CURVED_LINEAR",  # as some scanners write it
        "ImageType": ["ORIGINAL", "PRIMARY", "TTE", "0011", "JANE DOE"],
        "StageNumber": 2,
        "NumberOfStages": 4,
        "ViewNumber": 1,
        "ContrastBolusAgent": "Sonovue for Jane",
    }
    for keyword, value in known.items():
        setattr(src, keyword, value)
    clean = _clean(tmp_path, src)
    assert [clean.BodyPartExamined, clean.ImageLaterality, clean.TransducerType] == ["HEART", "L", "CURVED LINEAR"]
    assert list(clean.ImageType) == ["DERIVED", "PRIMARY", "TTE", "0011"] and "Laterality" not in clean
    assert [clean.StageNumber, clean.NumberOfStages, clean.ViewNumber] == [2, 4, 1]
    assert clean.NumberOfViewsInStage is None and clean.ContrastBolusAgent == ""  # asked for by the standard, not known
    assert not find_patient_details(tmp_path)
    report = field_report(tmp_path)
    for text in ("HEART, TTE", "CURVED LINEAR", "stage 2, of 4, view 1", "full image, approved"):
        assert text in report, text

    for keyword, value in {
        "BodyPartExamined": "JANE",
        "ImageLaterality": "LEFT OF JANE",
        "TransducerType": "C5-1 19300514",
        "ImageType": ["DERIVED", "PRIMARY", "JANE", "1977"],
        "StageNumber": 19300514,
    }.items():
        setattr(src, keyword, value)
    clean = _clean(tmp_path, src)
    assert not {"BodyPartExamined", "ImageLaterality", "TransducerType", "StageNumber", "NumberOfStages"} & {
        each.keyword for each in clean
    }
    assert list(clean.ImageType) == ["DERIVED", "PRIMARY"] and b"JANE" not in Path(clean.filename).read_bytes()
    assert "Examination type" not in field_report(tmp_path)
    src.Modality, src.ImageType = "IVUS", None
    assert kind_of_picture(src) == ["INTRAVASCULAR"]


@pytest.mark.parametrize(
    "part, side, image_side, written",
    [
        ("KIDNEY", "L", None, "L"),
        ("KIDNEY", None, None, ""),  # the standard asks for the side, or for an empty field where nobody knows it
        ("KIDNEY", "L", "L", None),  # once is enough
        ("HEART", "L", None, None),  # there is only one
        ("LEFT KIDNEY", "LEFT", None, ""),
        (None, "R", None, "R"),
    ],
)
def test_the_side_of_the_body(part, side, image_side, written, tmp_path: Path) -> None:
    src = _make_phi_source()
    src.BodyPartExamined, src.Laterality, src.ImageLaterality = part, side, image_side
    clean = _clean(tmp_path, src)
    assert clean.get("Laterality") == written and clean.get("ImageLaterality") == image_side


def test_the_name_of_a_scanner_holds_no_other_name() -> None:
    src = _make_phi_source()
    nested = Dataset()
    nested.PersonName = "Li^Bo"
    src.PersonIdentificationCodeSequence = Sequence([nested])
    for model, passes in (
        ("Vivid E95", True),
        ("E95 Li", False),
        ("Clinic scanner", True),
        ("ECHO-ROOM-3", False),
        ("E95 General Hospital", False),
        ("Vivid 19300514", False),
        ("E" * 64, True),
        ("E" * 65, False),  # more than the standard allows, as is each of the next ones
        ("Vivid\\E95", False),
        ("Vivid \x1b E95", False),
    ):
        src.ManufacturerModelName = model
        assert (scanner_names(src)[0].get("ManufacturerModelName") == model) is passes, model


@pytest.mark.parametrize(
    "name, model",
    [
        ("M\u00fcller^Eva", "E95 Mu\u0308ller"),  # the accent as a character of its own, as macOS writes it
        ("M\u00fcller^Eva", "E95 MULLER"),
        ("Yamada^Taro=\u5c71\u7530^\u592a\u90ce", "E95 \uff39\uff21\uff2d\uff21\uff24\uff21"),  # wide letters
        ("Yamada^Taro=\u5c71\u7530^\u592a\u90ce", "E95 \u5c71\u7530\u592a\u90ce"),  # no gap between two names
        ("Li^Ming=\u674e^\u660e", "E95 \u674e"),
        ("Doe^Jane", "E95 \uff11\uff19\uff18\uff17\uff10\uff11\uff10\uff12"),  # wide digits
        ("Doe^Jane", "E95 \u0661\u0662/\u0660\u0663/\u0668\u0667"),  # Arabic digits
        ("Doe^Jane", "E95 02JAN1987"),
        ("Doe^Jane", "E95 2 March 87"),
        ("Doe^Jane", "E95 Jan. 2, 87"),
    ],
    ids=ascii,
)
def test_a_name_or_date_is_known_however_it_is_written(name: str, model: str) -> None:
    src = Dataset()
    src.SpecificCharacterSet = "ISO_IR 192"
    src.PatientName, src.ManufacturerModelName = name, model
    assert scanner_names(src) == ({}, ["ManufacturerModelName"])
    src.ManufacturerModelName = "Aplio i800 TUS-AI800 Rev. 2.1"
    assert scanner_names(src)[1] == []


def test_a_series_never_spans_two_studies(tmp_path: Path) -> None:
    """Some files name their series and no study."""
    src, uids = _make_phi_source(), {}
    for study in ("1.2.3", "1.2.4", ""):
        for series in ("1.2.3.1", "1.2.3.2", ""):
            for original in "12":
                src.StudyInstanceUID, src.SeriesInstanceUID = study, series
                clean = _clean(tmp_path, src, about=replace(COPY, original=f"{study} {series} {original}"))
                uids[study, series, original] = clean.StudyInstanceUID, clean.SeriesInstanceUID
    assert uids["", "1.2.3.1", "1"] == uids["", "1.2.3.1", "2"] != uids["", "1.2.3.2", "1"]
    assert uids["", "", "1"] != uids["", "", "2"]
    of_files_without_study = {uid for key, pair in uids.items() if not key[0] for uid in pair}
    assert not of_files_without_study & {uid for key, pair in uids.items() if key[0] for uid in pair}
    studies = {}
    for key, (study, series) in uids.items():
        if not key[0]:
            assert studies.setdefault(series, study) == study
    # As in every version so far, or later files of an exam would not belong to the earlier ones
    assert uids["1.2.3", "1.2.3.1", "1"] == (
        "2.25.80865713352719731499166020320604840902",
        "2.25.222923171270419714983227962203356158671",
    )
    counted = count_anew({series: ("Jane", Place("", series, 7, 5)) for series in ("1.2.3.1", "1.2.3.2")})
    assert counted == {"1.2.3.1": (1, 1), "1.2.3.2": (1, 1)}  # two studies, so each has a first series


def test_write_clean_dicom_scanner_refuses_embedded_phi(tmp_path: Path) -> None:
    src = _make_phi_source()
    src.ManufacturerModelName = "Dr Smith Echo 20250615"
    frames = np.zeros((1, 32, 32), dtype=np.uint8)
    keep = np.ones((32, 32), dtype=bool)
    out_path = tmp_path / "scanner.dcm"

    about = Copy(
        "patient000002",
        original="0" * 64,
        secret=b"k",
        text_stays=True,
        some_text_stays=True,
        options=frozenset([MAKER, MODEL, *DATES]),
        shift=-400,
    )
    _, refused = write_clean_dicom(out_path, frames, src, keep, 1.0, about)

    assert refused == ["ManufacturerModelName"]
    clean = pydicom.dcmread(out_path)
    assert clean.Manufacturer == "GE Healthcare"
    assert "ManufacturerModelName" not in clean
    assert "PatientAge" not in clean
    assert clean.PatientSex == ""
    assert "BurnedInAnnotation" not in clean
    assert clean.StudyDate == shifted("20250615", -400)
    assert clean.LongitudinalTemporalInformationModified == "MODIFIED"


def _clean(folder: Path, source: Dataset, frames: int = 1, fps: float | None = 25.0, about: Copy = COPY) -> Dataset:
    path = folder / "patient000001_0123abcd.dcm"
    write_clean_dicom(path, np.full((frames, 32, 32), 9, np.uint8), source, ALL, fps, about)
    return pydicom.dcmread(path)


def test_only_the_jfif_part_is_taken_out_of_a_jpeg(monkeypatch) -> None:
    frame = np.full((16, 16), 90, np.uint8)
    without = _jpeg(frame)
    assert without[:4] == b"\xff\xd8\xff\xdb" and Image.open(io.BytesIO(without)).getpixel((0, 0)) == 90
    # A version of Pillow that writes no JFIF part: what comes first there is needed to open the picture
    monkeypatch.setattr(Image.Image, "save", lambda self, file, *_, **__: file.write(without))
    assert _jpeg(frame) == without


def test_series_and_pictures_are_counted_anew(tmp_path: Path) -> None:
    exam = {  # file -> patient, study, series, series number, picture number
        "b": ("Jane", Place("1", "1.1", 20131001, 256)),
        "a": ("Jane", Place("1", "1.1", 20131001, 0)),
        "c": ("Jane", Place("1", "1.1", 20131001, 1024)),
        "same": ("Jane", Place("1", "1.1", 20131001, 1024)),
        "none": ("Jane", Place("1", "1.1", None, None)),  # one number for all pictures of a series
        "other series": ("Jane", Place("1", "1.2", 77, 9)),
        "other study": ("Jane", Place("2", "2.1", 77, 9)),
        "John": ("John", Place("1", "1.1", 20131001, 512)),  # the originals mix two patients up
    }
    assert count_anew(exam) == {
        "a": (2, 1),
        "b": (2, 2),
        "c": (2, 3),
        "same": (2, 3),
        "none": (2, None),
        "other series": (1, 1),
        "other study": (1, 1),
        "John": (1, 1),
    }
    clean = _clean(tmp_path, _make_phi_source(), about=replace(COPY, numbers=(2, 1234)))
    assert (clean.SeriesNumber, clean.InstanceNumber) == (2, 1234)
    assert not find_patient_details(tmp_path)
    assert "series 2, image 1234" in field_report(tmp_path)
    clean.DeidentificationMethod = "by another program"
    clean.save_as(clean.filename)
    assert "Instance Number" in str(find_patient_details(tmp_path))  # there, it could be a patient's number
    clean = _clean(tmp_path, _make_phi_source())
    assert clean.SeriesNumber is None and clean.InstanceNumber is None


def test_a_speed_that_nobody_knows_is_called_assumed(tmp_path: Path) -> None:
    clean = _clean(tmp_path, _make_phi_source(), frames=3, fps=None)
    assert clean.FrameTime == 50 and ASSUMED_RATE in clean.DerivationDescription
    assert not find_patient_details(tmp_path)
    report = field_report(tmp_path)
    assert "50 ms, assumed" in report and "Frame time (cine loops)" not in report

    clean.DerivationDescription = "Copied for Jane Doe"  # only our own sentence is harmless in this field
    clean.save_as(clean.filename)
    assert any("Derivation Description" in str(each) for each in find_patient_details(tmp_path))

    clean = _clean(tmp_path, _make_phi_source(), frames=3, fps=1000 / 1987.0203)
    assert clean.FrameTime == 1987  # and not the date of birth of somebody

    clean = _clean(tmp_path, _make_phi_source(), frames=3, fps=40.0)
    assert clean.FrameTime == 25 and ASSUMED_RATE not in clean.DerivationDescription
    report = field_report(tmp_path)
    assert "25 ms" in report and "assumed" not in report


def test_the_file_tells_what_was_done_to_the_picture(tmp_path: Path) -> None:
    src = _make_phi_source()
    clean = _clean(tmp_path, src, frames=3)
    ratio = float(clean.LossyImageCompressionRatio)
    assert ratio > 1 and f"about {ratio:.0f}:1" in clean.DerivationDescription.replace(
        f"{round(ratio)}", f"{ratio:.0f}"
    )
    assert MEAN_STEPS not in clean.DerivationDescription and LOSS_BEFORE not in clean.DerivationDescription
    assert b"JFIF" not in Path(clean.filename).read_bytes()
    src.FrameTimeVector, src.FrameIncrementPointer, src.LossyImageCompression = [0, 20, 200], 0x00181065, "01"
    says = _clean(tmp_path, src, frames=3).DerivationDescription
    assert MEAN_STEPS in says and LOSS_BEFORE in says and not find_patient_details(tmp_path)


def test_new_uids_are_uuids_as_the_standard_wants_them(tmp_path: Path) -> None:
    clean = _clean(tmp_path, _make_phi_source())
    for uid in (clean.SOPInstanceUID, clean.SeriesInstanceUID, clean.StudyInstanceUID):
        number = uuid.UUID(int=int(uid.removeprefix("2.25.")))
        assert OUR_UID.fullmatch(uid) and (number.version, number.variant) == (4, uuid.RFC_4122)


def test_checked_age_and_shifted_dates() -> None:
    assert checked_age("045Y") == "045Y"
    assert checked_age("090Y") == "090Y"
    assert checked_age("103Y") == "090Y"
    assert checked_age("45 years") == ""
    assert shifted("20250615", -365) == "20240615"
    assert shifted("not-a-date", -365) == ""


def test_pixel_spacing_from_ultrasound_regions() -> None:
    src = Dataset()
    r1 = Dataset()
    r1.PhysicalUnitsXDirection = 3
    r1.PhysicalUnitsYDirection = 3
    r1.RegionSpatialFormat = 1
    r1.PhysicalDeltaX = 0.025  # cm -> 0.25 mm
    r1.PhysicalDeltaY = 0.025
    r1.RegionLocationMinX0, r1.RegionLocationMaxX1 = 0, 63
    r1.RegionLocationMinY0, r1.RegionLocationMaxY1 = 0, 63
    src.SequenceOfUltrasoundRegions = Sequence([r1])

    spacing, is_clear = pixel_spacing(src, np.ones((64, 64), dtype=bool))
    assert is_clear is True
    assert spacing == (0.25, 0.25)


def test_the_pixel_size_is_a_new_region_of_numbers_only(tmp_path: Path) -> None:
    src = _make_phi_source()
    region = Dataset()
    region.PhysicalUnitsXDirection = region.PhysicalUnitsYDirection = 3
    region.RegionSpatialFormat, region.PhysicalDeltaX, region.PhysicalDeltaY = 1, 0.031, 0.029
    region.RegionLocationMinX0 = region.RegionLocationMinY0 = 0
    region.RegionLocationMaxX1 = region.RegionLocationMaxY1 = 63
    region.add_new((0x0011, 0x1010), "LO", "HIDDEN_JANE_DOE")
    src.SequenceOfUltrasoundRegions = Sequence([region])
    keep = np.zeros((64, 64), dtype=bool)
    keep[10:50, 5:60] = True
    path = tmp_path / "patient000001_0123abcd.dcm"
    write_clean_dicom(path, np.full((3, 64, 64), 90, np.uint8), src, keep, 30.0, COPY)

    clean = pydicom.dcmread(path)
    assert list(clean.PixelSpacing) == [0.29, 0.31]  # some programs look nowhere else
    (kept,) = clean.SequenceOfUltrasoundRegions
    assert b"JANE" not in path.read_bytes()
    assert (kept.RegionLocationMinX0, kept.RegionLocationMinY0, kept.RegionLocationMaxX1, kept.RegionLocationMaxY1) == (
        5,
        10,
        59,
        49,
    )
    assert region_spacing(clean) == pytest.approx((0.29, 0.31))
    assert list(scales_on_screen(clean, (clean.Rows, clean.Columns))) == [pytest.approx((0.29, 0.31))]
    assert not [what for what in find_patient_details(tmp_path) if "fields" in what.what]

    # The final search knows this region exactly: anything more in it, or another one, is reported
    for tamper in (
        lambda one: one.add_new((0x0011, 0x1010), "LO", "JANE"),
        lambda one: setattr(one, "RegionLocationMaxX1", 4711),
        lambda one: setattr(one, "TransducerFrequency", 19300514),
    ):
        changed = pydicom.dcmread(path)
        tamper(changed.SequenceOfUltrasoundRegions[0])
        changed.save_as(tmp_path / "patient000001_0123abce.dcm")
        assert "Sequence of Ultrasound Regions" in str(find_patient_details(tmp_path))


@pytest.mark.parametrize("number", [19770309.0, 8812345678.0, 1977.0309, 0.00019770309])
def test_a_number_in_the_field_of_a_size_is_no_size(number: float, tmp_path: Path) -> None:
    """A valid region with an impossible size: it can be the date or the number of a patient."""
    region = Dataset()
    region.PhysicalUnitsXDirection = region.PhysicalUnitsYDirection = 3
    region.RegionSpatialFormat, region.PhysicalDeltaX, region.PhysicalDeltaY = 1, number / 10, number / 10
    region.RegionLocationMinX0 = region.RegionLocationMinY0 = 0
    region.RegionLocationMaxX1 = region.RegionLocationMaxY1 = 31
    by_region, by_spacing, by_shape = _make_phi_source(), _make_phi_source(), _make_phi_source()
    by_region.SequenceOfUltrasoundRegions = Sequence([region])
    by_spacing.PixelSpacing = [str(number)[:16]] * 2
    by_shape.PixelAspectRatio = [int(number) or 1, 1]
    for source in (by_region, by_spacing, by_shape):
        clean = _clean(tmp_path, source)
        assert not {"SequenceOfUltrasoundRegions", "PixelSpacing", "PixelAspectRatio"} & {
            each.keyword for each in clean
        }
    # In a file of another program, the search reports such a number
    by_spacing.save_as(tmp_path / "patient000001_0123abce.dcm", implicit_vr=False, little_endian=True)
    clean.PixelSpacing = by_spacing.PixelSpacing
    clean.save_as(clean.filename)
    assert "Pixel Spacing" in str(find_patient_details(tmp_path))


def test_a_size_has_four_digits_and_unequal_sides_stay_unequal(tmp_path: Path) -> None:
    src = _make_phi_source()
    src.PixelSpacing = ["0.123456789", "0.3000000001"]
    assert list(_clean(tmp_path, src).PixelSpacing) == [0.1235, 0.3]
    del src.PixelSpacing
    src.PixelAspectRatio = [4, 3]
    assert list(_clean(tmp_path, src).PixelAspectRatio) == [1333, 1000]
    src.PixelAspectRatio = [10001, 10000]
    assert "PixelAspectRatio" not in _clean(tmp_path, src)  # the standard forbids it for 1:1
    assert not find_patient_details(tmp_path)


def test_filename_and_text_phi_scrubbing() -> None:
    assert is_harmless("scan_01") is True
    assert is_harmless("jane_doe_20240501") is False
    assert may_name_someone("GE Vivid E95", known=["Doe^Jane"]) is False
    assert may_name_someone("Scanner for Jane", known=["Doe^Jane"]) is True
    assert may_name_someone("Dr. House") is True
    assert "jane" not in shown_name(Path("jane_doe_20250101.png")).lower()
    assert shown_name(Path("patient000012_abcd1234.dcm")) == "patient000012_abcd1234.dcm"


def test_the_report_on_files_with_every_option_is_clean(tmp_path: Path) -> None:
    src = _make_phi_source()
    src.PixelSpacing, src.BodyPartExamined, src.ImageType = (
        [0.29, 0.31],
        "HEART",
        ["ORIGINAL", "PRIMARY", "TTE", "0011"],
    )
    src.StageNumber = src.ViewNumber = 1
    makers = ("GE Healthcare", "Philips, Inc. or so", "Siemens (Acuson)", "Esaote", "Mindray")
    scans = [(maker, frames, colour) for maker in makers for frames in (1, 3) for colour in (False, True)]
    for count in range(1, len(scans) + 1):  # a report names up to three scanners, and counts the others
        maker, frames, colour = scans[count - 1]
        src.Manufacturer, src.StudyDate = maker, f"202506{count:02}"
        about = replace(COPY, options=frozenset(OPTIONS), shift=-400, numbers=(1, 499 * count))
        shape = (frames, 32, 32, 3) if colour else (frames, 32, 32)
        path = tmp_path / f"patient000001_{count:07x}a.dcm"
        write_clean_dicom(path, np.full(shape, 9, np.uint8), src, ALL, 25.0, about)
        if count % 4 == 0:
            field_report(tmp_path)
            assert not find_patient_details(tmp_path), count
    report = tmp_path / REPORT_FILE
    assert "and 2 others" in (text := report.read_text(encoding="utf-8-sig"))
    report.write_text(text.replace("Esaote", "Jane Doe"), encoding="utf-8")
    assert "was modified" in str(find_patient_details(tmp_path))


def test_the_report_shows_no_date_in_the_field_of_a_number(tmp_path: Path) -> None:
    clean = _clean(tmp_path, _make_phi_source(), frames=3)
    clean.FrameTime, clean.PixelSpacing = "19300514", ["19300514", "19300514"]
    clean.save_as(clean.filename)
    assert "19300514" not in field_report(tmp_path) + (tmp_path / REPORT_FILE).read_text(encoding="utf-8-sig")


@pytest.mark.parametrize(
    "maker, is_formula", [("=1+HYPERLINK(A1)", True), ("+1+1", True), ("-1+1", True), ("-", False)]
)
def test_the_report_holds_no_formula(maker: str, is_formula: bool, tmp_path: Path) -> None:
    src = _make_phi_source()
    src.Manufacturer = maker
    write_clean_dicom(
        tmp_path / "patient000001_0a0a0a0a.dcm", np.full((1, 32, 32), 120, np.uint8), src, ALL, None, EVERY
    )
    field_report(tmp_path)
    cells = [cell for row in read_rows(tmp_path / REPORT_FILE)[1] for cell in row.values()]
    assert (maker in cells) is not is_formula
    assert bool(find_patient_details(tmp_path, search_text=False)) is is_formula


def test_a_long_damaged_field_does_not_stop_the_check() -> None:
    form = re.compile(HARMLESS_VALUES["ImageType"])
    before = time.process_time()
    assert not form.fullmatch("TEE " * 16_000 + "!x")
    assert time.process_time() - before < 1
    for value, passes in (
        ("['DERIVED', 'PRIMARY', 'TEE', '0011']", True),
        ("['DERIVED', '0011', 'TEE']", True),
        ("['DERIVED', 'PRIMARY']", True),
        ("", True),
        ("['0011', '0012']", False),
        ("['DERIVED', 'DOE']", False),
    ):
        assert bool(form.fullmatch(value)) is passes, value
