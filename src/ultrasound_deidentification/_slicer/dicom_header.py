"""Write a new DICOM file from pixels, with nothing from the old header but checked numbers, codes and standard words.

The header is built from an empty one, so a field that is not named here cannot get through: private fields, nested
sequences, overlays, curves, comments, names, places, devices, dates and times are all left behind.

Changes to the original, each because details could get through:
  * station, study description, manufacturer, model and transducer name are not copied: people type names into such
    fields. Maker and model stay only if the person chooses it and they look like no name, date or number.
  * dates and times are left empty; they were moved by 0 to 30 days, which the patient ID was enough to undo. If the
    person chooses it, dates stay, moved by a random number of days per patient that only the private table holds
  * the list of ultrasound regions is not copied, because private fields can hide inside it. A new one with a single
    region holds the size of a pixel in the kept area, if it is clear which size that is, and nothing but numbers
  * age and sex stay only if the person chooses it and they have the standard form
  * UIDs are replaced with a secret key; a plain hash lets anyone who has an original UID recognise the file. The key
    lies beside the private table, so that a later export gives a picture the same UID. A study belongs to one patient,
    also where the originals mix them up
  * series and pictures are counted anew, 1, 2, 3 in the old order: an old number can be that of a patient, or a date

Added, because it helps to sort and to split the pictures: kind of exam, body part, side, transducer type and the stage
of a stress test, each only if it is a word that the DICOM standard has for it, or a small number.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import re
import struct
import uuid
from collections import defaultdict
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.sequence import Sequence
from pydicom.uid import JPEG2000Lossless, JPEGBaseline8Bit, UltrasoundImageStorage, UltrasoundMultiFrameImageStorage

from ultrasound_deidentification import __version__
from ultrasound_deidentification.files import (
    AT_ONCE,
    DEFAULT_FPS,
    FRAME_TIME,
    PIXEL_MM,
    header_number,
    header_numbers,
    header_words,
    is_lossy,
    runs_unevenly,
    scales_on_screen,
)
from ultrasound_deidentification.names import may_name_someone

# What must not be part of the name of a scanner, besides the names of people
PLACES = {
    "PatientID",
    "OtherPatientIDs",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "StationName",
    "DeviceSerialNumber",
}
# The standard asks for these fields but lets them be empty
EMPTY_FIELDS = (
    "PatientBirthDate",
    "PatientSex",
    "StudyDate",
    "StudyTime",
    "ContentDate",
    "ContentTime",
    "StudyID",
    "AccessionNumber",
    "ReferringPhysicianName",
    "Manufacturer",
    "PatientOrientation",
)
# Parts of the body that are looked at with ultrasound (PS3.16, Table L-1): what a person has once, and what there is on
# both sides (Table L-5)
ONCE = set(
    "ABDOMEN ABDOMENPELVIS ABDOMINALAORTA AORTA APPENDIX BILEDUCT BLADDER BRAIN CERVIX CHEST COLON DUODENUM FACE "
    "FETALHEART GALLBLADDER HEAD HEADNECK HEART INFVENACAVA LARYNX LIVER MEDIASTINUM MOUTH NECK PANCREAS PELVIS PENIS "
    "PERINEUM PLACENTA PORTALV PROSTATE RECTUM RETROPERITONEUM SMALLINTESTINE SPINE SPLEEN STOMACH THORAX THYROID "
    "TONGUE TRACHEA UMBILICAL URETHRA UTERUS VAGINA WHOLEBODY".split()
)
TWICE = set(
    "ADRENAL ANKLE AXILLA BREAST CALF CAROTID CCA ECA ELBOW EXTREMITY EYE FOOT FOREARM HAND HIP ICA INGUINAL JOINT "
    "KIDNEY KNEE LOWERLEG LOWERLIMB LUNG ORBIT OVARY PARATHYROID PAROTID SCROTUM SHOULDER SUBMANDIBULAR TESTIS THIGH "
    "UPPERARM UPPERLIMB URETER WRIST".split()
)
# Fields that are copied if they hold one of the words that the standard has for them (PS3.3, C.7.3.1, C.7.6.1, C.8.5.6)
WORDS = {
    "BodyPartExamined": ONCE | TWICE,
    "Laterality": {"R", "L"},
    "ImageLaterality": {"R", "L", "U", "B"},
    "TransducerType": {
        "SECTOR_PHASED",
        "SECTOR_MECH",
        "SECTOR_ANNULAR",
        "LINEAR",
        "CURVED LINEAR",
        "SINGLE CRYSTAL",
        "SPLIT XTAL CWD",
        "IV_PHASED",
        "IV_ROT XTAL",
        "IV_ROT MIRROR",
        "ENDOCAV_PA",
        "ENDOCAV_MECH",
        "ENDOCAV_CLA",
        "ENDOCAV_AA",
        "ENDOCAV_LINEAR",
        "VECTOR_PHASED",
    },
}
STAGE_AND_VIEW = ("StageNumber", "NumberOfStages", "ViewNumber", "NumberOfViewsInStage")  # of a stress test, up to 99
# The third and the fourth value of ImageType (PS3.3, C.8.5.6.1.1)
KINDS_OF_EXAM = {
    "ABDOMINAL",
    "BREAST",
    "CHEST",
    "ENDOCAVITARY",
    "ENDORECTAL",
    "ENDOVAGINAL",
    "EPICARDIAL",
    "FETAL HEART",
    "GYNECOLOGY",
    "INTRACARDIAC",
    "INTRAOPERATIVE",
    "INTRAVASCULAR",
    "MUSCULOSKELETAL",
    "NEONATAL HEAD",
    "OBSTETRICAL",
    "OPHTHALMIC",
    "PEDIATRIC",
    "PELVIC",
    "RETROPERITONEAL",
    "SCROTAL",
    "SMALL PARTS",
    "TEE",
    "THYROID",
    "TRANSCRANIAL",
    "TTE",
    "US BIOPSY",
    "VASCULAR",
}
MODES, RENDERED = 0x077F, 0x0040  # bits of the fourth value: all that have a meaning, and "3D Rendering"
CENTIMETRES = 3  # DICOM code for the unit of an ultrasound region
TISSUE_IMAGE = 1  # DICOM code for an ordinary 2D picture, as opposed to a Doppler or M-mode strip
INSIDE = 0.8  # share of the kept area that has to lie in regions of one spacing
REGION = "SequenceOfUltrasoundRegions"
QUALITY = 95  # of the JPEG compression
LOSSLESS = "lossless"  # among the options of a copy: its pixels stay as they are, compressed as JPEG 2000
SMALL = 32  # pixels. OpenCV cannot write smaller pictures as JPEG 2000
PLACE_IN_THE_EXAM = ("SeriesNumber", "InstanceNumber")

# What a clean file says about itself. All of it is about the patient, so it is the same in all files of a patient.
NAME = f"US_DEID {__version__}"  # DICOM allows 16 characters in one place and 64 with the text below in another
METHOD = "new header, pictures approved by a person"
# The privacy check and the field report know our files by this
OURS = re.compile(rf"US_DEID [0-9.]+: {METHOD}")
# Codes of DICOM PS3.16, context group 7050
PROFILE = ("113100", "Basic Application Confidentiality Profile")
CLEAN_PIXELS = ("113101", "Clean Pixel Data Option")
KEEPS_AGE_AND_SEX = ("113108", "Retain Patient Characteristics Option")
IMPLEMENTATION = "2.25.320055264625364362476945970303306050716"  # this program: a random number, drawn once

# What it says about the single picture, one sentence after the other
AREA_ONLY = "Everything outside the approved area is black."
WHOLE_PICTURE = "The whole picture was approved."
ASSUMED_RATE = f"The original does not say how fast it runs: {DEFAULT_FPS:g} frames per second are assumed."
MEAN_STEPS = "The time between the frames of the original varies: here, every step is their mean."
LOSS_BEFORE = "The original was compressed with loss, too."
COMPRESSION = "JPEG compression, about {}:1."
WITHOUT_LOSS = "This copy is compressed without loss."
_ONE_OF = "|".join(
    re.escape(text).replace(re.escape("{}"), "[0-9]{1,5}")
    for text in (AREA_ONLY, WHOLE_PICTURE, ASSUMED_RATE, MEAN_STEPS, LOSS_BEFORE, COMPRESSION, WITHOUT_LOSS)
)
SENTENCES = re.compile(f"({_ONE_OF})( ({_ONE_OF}))*")  # all that can stand in that field of our files


class Option(NamedTuple):
    """What a person may keep: how the page and the reports name it, its group, the fields it concerns, what the clean
    file says about it, and its code in context group 7050."""

    label: str
    group: str
    fields: tuple[str, ...]
    note: str
    code: tuple[str, str] | None = None


EXAM, SIDE, TRANSDUCER, STAGE, PIXEL_SIZE = "exam", "side", "transducer", "stage", "pixel size"
AGE, SEX, MAKER, MODEL = "age", "sex", "manufacturer", "model"
DATES = ("study date", "acquisition date", "content date")
SHIFTED_DATES = ("113107", "Retain Longitudinal Temporal Information Modified Dates Option")
OPTIONS = {  # every field of an original that a person may keep, apart from the frame rate, which always stays
    EXAM: Option(
        "Body part and exam type", "Exam", ("BodyPartExamined", "ImageType"), "kept: body part and type of exam"
    ),
    SIDE: Option("Side of the body", "Exam", ("Laterality", "ImageLaterality"), "kept: side of the body"),
    TRANSDUCER: Option("Transducer type", "Exam", ("TransducerType",), "kept: transducer type"),
    STAGE: Option("Stress test stage and view", "Exam", STAGE_AND_VIEW, "kept: stage and view of a stress test"),
    PIXEL_SIZE: Option("Pixel size", "Image", (REGION, "PixelSpacing"), "kept: pixel size"),
    # The code alone would promise more: that size, weight and other details of the patient are there as well
    AGE: Option(
        "Age (90 and over as 90)",
        "Patient",
        ("PatientAge",),
        "kept by choice: age (90 and more as 90), no size or weight",
        KEEPS_AGE_AND_SEX,
    ),
    SEX: Option("Sex", "Patient", ("PatientSex",), "kept by choice: sex, no size or weight", KEEPS_AGE_AND_SEX),
    # Without a code: "Retain Device Identity" would promise the serial number and the station, which are removed
    MAKER: Option("Manufacturer", "Scanner", ("Manufacturer",), "kept by choice: scanner manufacturer"),
    MODEL: Option("Model", "Scanner", ("ManufacturerModelName",), "kept by choice: scanner model"),
    **{
        name: Option(
            f"{name.capitalize()}, shifted",
            "Dates",
            (name.title().replace(" ", ""),),
            f"kept by choice: {name}, shifted, no time",
            SHIFTED_DATES,
        )
        for name in DATES
    },
}
STANDARD = (EXAM, SIDE, TRANSDUCER, STAGE, PIXEL_SIZE)  # says nothing about the patient, the place or the time
PRESETS = {"Standard": STANDARD, "Research": tuple(OPTIONS)}
OPTION_OF = {keyword: name for name, option in OPTIONS.items() for keyword in option.fields}


class Place(NamedTuple):
    """Where a picture stands in its exam, as the original says."""

    study: str = ""  # UIDs
    series: str = ""
    series_number: float | None = None
    number: float | None = None


@dataclass(frozen=True)
class Copy:
    """What a clean copy has to say besides its pictures."""

    patient: str  # the new name
    original: str  # checksum of the original file
    secret: bytes  # key for the new UIDs
    numbers: tuple[int | None, int | None] = (None, None)  # of the series and of the picture, see `count_anew`
    text_stays: bool = False  # recognised text stays in this picture ...
    some_text_stays: bool = False  # ... or in any picture of this patient
    options: frozenset[str] = frozenset(STANDARD)  # names of the OPTIONS that stay, and LOSSLESS if wanted
    shift: int = 0  # days by which kept dates move


def write_clean_dicom(
    path: Path, frames: np.ndarray, source: Dataset, keep: np.ndarray, fps: float | None, copy: Copy
) -> tuple[bool, list[str]]:
    """Write frames, uint8 (T, H, W) or RGB (T, H, W, 3), as a new file.

    `keep`: kept pixels, bool (H, W). `fps`: frames per second, None if the source does not say.

    Returns False if the source gives sizes in mm, but not clearly which one belongs to the kept area, so that none was
    written; and the chosen fields left out because they looked personal.
    """
    ds, is_clear, refused = clean_header(source, frames.shape, keep, fps, copy)
    _add_pixels(ds, frames)
    ds.save_as(path, enforce_file_format=True)
    return is_clear, refused


def clean_header(
    source: Dataset, shape: tuple[int, ...], keep: np.ndarray, fps: float | None, copy: Copy
) -> tuple[Dataset, bool, list[str]]:
    """The whole new header but what the compression of the pixels adds, and the same two answers as above.

    A person can inspect it before anything is written, so it must be the one that is written. `shape`: of the frames.
    """
    ds = Dataset()
    for keyword in EMPTY_FIELDS:
        setattr(ds, keyword, "")
    refused = _describe_patient(ds, source, copy)
    _describe_exam(ds, source, copy)
    is_clear = _describe_scale(ds, source, keep, PIXEL_SIZE in copy.options)
    _describe_pictures(ds, shape, source, keep, fps, LOSSLESS in copy.options)
    # The same picture gets the same UID in every export, and another one if anything about it was decided differently
    decided = f"{hashlib.sha256(np.packbits(keep)).hexdigest()} {sorted(copy.options)} {QUALITY}"
    ds.SOPInstanceUID = new_uid(f"{copy.patient} {copy.original} {decided}", copy.secret)
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = JPEG2000Lossless if LOSSLESS in copy.options else JPEGBaseline8Bit
    ds.file_meta.ImplementationClassUID = IMPLEMENTATION
    ds.file_meta.ImplementationVersionName = NAME[:16]
    return ds, is_clear, refused


def _describe_patient(ds: Dataset, source: Dataset, copy: Copy) -> list[str]:
    ds.PatientName = ds.PatientID = copy.patient
    codes, method, refused = [PROFILE, *(() if copy.some_text_stays else (CLEAN_PIXELS,))], [], []
    if SEX in copy.options:
        ds.PatientSex = sex if (sex := str(source.get("PatientSex") or "")) in ("M", "F", "O") else ""
    if AGE in copy.options and (age := checked_age(str(source.get("PatientAge") or ""))):
        ds.PatientAge = age
    if chosen := {OPTIONS[name].fields[0] for name in (MAKER, MODEL) if name in copy.options}:
        kept, refused = scanner_names(source)
        refused = [keyword for keyword in refused if keyword in chosen]
        kept = {keyword: value for keyword, value in kept.items() if keyword in chosen}
        for keyword, value in kept.items():
            setattr(ds, keyword, value)
        if not "".join(kept.values()).isascii():
            ds.SpecificCharacterSet = "ISO_IR 192"  # UTF-8; without it, such letters become question marks
    ds.LongitudinalTemporalInformationModified = "REMOVED"
    for keyword in (OPTIONS[name].fields[0] for name in DATES if name in copy.options):
        if day := shifted(str(source.get(keyword) or ""), copy.shift):
            setattr(ds, keyword, day)
            ds.LongitudinalTemporalInformationModified = "MODIFIED"
    for name, option in OPTIONS.items():
        if name in copy.options:
            method.append(option.note)
            codes += [option.code] * bool(option.code)
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = [f"{NAME}: {METHOD}", *method]
    ds.DeidentificationMethodCodeSequence = Sequence(_code(*entry) for entry in dict.fromkeys(codes))
    # The person who approved the file confirmed that no patient detail is visible. Where recognised text stays, that
    # rests on their reading alone, so nothing is claimed about the picture: without the field, it counts as not known.
    if not copy.text_stays:
        ds.BurnedInAnnotation = "NO"
    return refused


def _describe_exam(ds: Dataset, source: Dataset, copy: Copy) -> None:
    study, series = (str(source.get(keyword) or "") for keyword in ("StudyInstanceUID", "SeriesInstanceUID"))
    if series and not study:  # the series is a study of its own, also if other files name a study for it
        study = series = f"{series} without a study"
    for keyword, old in (("StudyInstanceUID", study), ("SeriesInstanceUID", series)):
        # Without any, the file is a study or a series of its own
        setattr(ds, keyword, new_uid(f"{keyword} {copy.patient} {old or copy.original}", copy.secret))
    ds.Modality = "US"
    kind = kind_of_picture(source)
    if EXAM not in copy.options:
        kind = ["", *kind[1:]] if kind[1:] else []  # the modes of the scanner are part of the picture format
    ds.ImageType = ["DERIVED", "PRIMARY", *kind]
    for keyword, number in zip(PLACE_IN_THE_EXAM, copy.numbers):
        setattr(ds, keyword, "" if number is None else number)
    for keyword, words in WORDS.items():
        if OPTION_OF[keyword] not in copy.options:
            continue
        # Some scanners write CURVED_LINEAR for CURVED LINEAR
        spellings = {word.replace("_", " "): word for word in words}
        if (word := " ".join(header_words(source, keyword)).replace("_", " ")) in spellings:
            setattr(ds, keyword, spellings[word])
    if "ImageLaterality" in ds or ds.get("BodyPartExamined") in ONCE:
        ds.pop("Laterality", None)
    elif "Laterality" not in ds:
        ds.Laterality = ""  # not known, but the standard asks for it, because the part may exist twice
    numbers = {keyword: header_number(source, keyword) for keyword in STAGE_AND_VIEW}
    if STAGE in copy.options and numbers["StageNumber"] in range(1, 100):
        for keyword, number in numbers.items():
            if number in range(1, 100):
                setattr(ds, keyword, int(number))
            elif keyword.startswith("NumberOf"):  # the standard asks for these if there are stages
                setattr(ds, keyword, "")
    if header_words(source, "ContrastBolusAgent"):
        ds.ContrastBolusAgent = ""  # there was one, but its name was typed by a person


def _describe_scale(ds: Dataset, source: Dataset, keep: np.ndarray, with_size: bool) -> bool:
    spacing, is_clear = pixel_spacing(source, keep)
    if spacing and with_size:
        ds.SequenceOfUltrasoundRegions = Sequence([_region(spacing, keep)])
        ds.PixelSpacing = [f"{mm:.4g}" for mm in spacing]  # the only place where some programs look, such as SimpleITK
    else:
        # Also of a size that does not stay: without its proportions, the picture would look squeezed
        sides = spacing or header_numbers(source, "PixelAspectRatio")
        if len(sides) == 2 and min(sides) > 0 and 0.1 <= sides[0] / sides[1] <= 10:
            if (height := round(1000 * sides[0] / sides[1])) != 1000:  # the standard forbids the field for 1:1
                ds.PixelAspectRatio = [height, 1000]
    return is_clear or not with_size


def _describe_pictures(
    ds: Dataset, shape: tuple[int, ...], source: Dataset, keep: np.ndarray, fps: float | None, lossless: bool
) -> None:
    count, height, width = shape[:3]
    colour = len(shape) == 4
    says = [WHOLE_PICTURE if keep.all() else AREA_ONLY]
    ds.SOPClassUID = UltrasoundMultiFrameImageStorage if count > 1 else UltrasoundImageStorage
    if count > 1:
        ds.NumberOfFrames = count
        ds.FrameTime = f"{1000 / (fps or DEFAULT_FPS):.4g}"  # ms. More digits could be a date, such as 1987.0203
        ds.FrameIncrementPointer = FRAME_TIME
        says += [ASSUMED_RATE] * (not fps) + [MEAN_STEPS] * runs_unevenly(source)
    ds.Rows, ds.Columns = height, width
    ds.SamplesPerPixel = 3 if colour else 1
    ds.PhotometricInterpretation = ("YBR_RCT" if lossless else "YBR_FULL_422") if colour else "MONOCHROME2"
    if colour:
        ds.PlanarConfiguration = 0
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit, ds.PixelRepresentation = 7, 0
    says += [LOSS_BEFORE] * is_lossy(source)
    if lossless:
        ds.LossyImageCompression = "01" if is_lossy(source) else "00"  # what was lost before stays lost
        says.append(WITHOUT_LOSS)
    else:
        ds.LossyImageCompression = "01"
        ds.LossyImageCompressionMethod = "ISO_10918_1"
    ds.DerivationDescription = " ".join(says)


def _add_pixels(ds: Dataset, frames: np.ndarray) -> None:
    lossless = ds.file_meta.TransferSyntaxUID == JPEG2000Lossless
    with ThreadPoolExecutor(AT_ONCE) as pool:
        pictures = list(pool.map(_jpeg_2000 if lossless else _jpeg, frames))
    ds.PixelData = encapsulate(pictures)
    ds["PixelData"].VR = "OB"
    if lossless:
        return
    ratio = frames.nbytes / sum(map(len, pictures))
    ds.LossyImageCompressionRatio = f"{ratio:.1f}"
    ds.DerivationDescription += f" {COMPRESSION.format(round(ratio))}"


def people(source: Dataset) -> tuple[str, str]:
    """Whom the header names, in two texts: the patient, with other names, relatives and numbers, and everybody else."""
    patient, others = [], []

    def look(ds: Dataset) -> None:
        for tag in ds.keys():
            try:
                element = ds[tag]
                if element.VR == "SQ":
                    for inner in element.value:
                        look(inner)
                elif element.VR == "PN" or element.keyword in ("PatientID", "OtherPatientIDs"):
                    (patient if re.match("Patient|OtherPatient|Responsible", element.keyword) else others).append(
                        str(element.value or "")
                    )
            except Exception:  # this field is damaged, and the others still say who it is
                continue

    look(source)
    return " ".join(patient), " ".join(others)


def scanner_names(source: Dataset) -> tuple[dict[str, str], list[str]]:
    """Maker and model of the scanner as far as they look like nothing else, by field, and the fields that do not."""
    try:
        fields = [each for each in source.iterall() if each.value and (each.VR == "PN" or each.keyword in PLACES)]
        known = [str(each.value) for each in fields]
    except Exception:  # a damaged field somewhere: there may be names that cannot be compared
        known = None
    kept, refused = {}, []
    for keyword in (OPTIONS[MAKER].fields[0], OPTIONS[MODEL].fields[0]):
        value = source.get(keyword)
        if value and (known is None or not isinstance(value, str) or may_name_someone(value, known)):
            refused.append(keyword)
        elif value and (text := " ".join(value.split())):
            # What the standard does not allow in such a field (PS3.5, 6.2) is no name of a scanner
            if len(text) > 64 or "\\" in text or not text.isprintable():
                refused.append(keyword)
            else:
                kept[keyword] = text
    return kept, refused


def how_made(ds: Dataset) -> list[str] | None:
    """The OPTIONS that stayed in a clean file of ours. None for other files."""
    text = ds.get("DeidentificationMethod") or ""
    method, *notes = [text] if isinstance(text, str) else text
    if not OURS.fullmatch(method) or not set(notes) <= {option.note for option in OPTIONS.values()}:
        return None
    return [name for name, option in OPTIONS.items() if option.note in notes]


def place_of(source: Dataset) -> Place:
    """Where a picture stands in its exam."""
    uids = (str(source.get(keyword) or "") for keyword in ("StudyInstanceUID", "SeriesInstanceUID"))
    return Place(*uids, *(header_number(source, keyword) for keyword in PLACE_IN_THE_EXAM))


def count_anew(places: dict[Hashable, tuple[str, Place]]) -> dict[Hashable, tuple[int | None, int | None]]:
    """New numbers for the series of an exam and for the pictures of a series: 1, 2, 3 in the old order.

    `places`: for each file its patient, and what `place_of` says. What had no number, gets none.
    """
    of_series, of_pictures, of_exams = defaultdict(set), defaultdict(set), defaultdict(set)
    for patient, place in places.values():
        of_series[patient, place.study, place.series].add(place.series_number)
        of_pictures[patient, place.study, place.series].add(place.number)
    # One number for a series: some scanners give its pictures several, or leave it out in some
    lowest = {series: min(numbers - {None}, default=None) for series, numbers in of_series.items()}
    for (patient, study, series), number in lowest.items():
        of_exams[patient, study or series].add(number)  # without a study, the series is one of its own
    ranks = {
        group: {None: None} | {old: new for new, old in enumerate(sorted(numbers - {None}), 1)}
        for group, numbers in (of_exams | of_pictures).items()
    }
    return {
        file: (
            ranks[patient, place.study or place.series][lowest[patient, place.study, place.series]],
            ranks[patient, place.study, place.series][place.number],
        )
        for file, (patient, place) in places.items()
    }


def kind_of_picture(source: Dataset) -> list[str]:
    """The kind of exam, "" if it is not known, and the modes of the scanner, such as 0011 for colour Doppler."""
    _, _, kind, modes, *_ = [*header_words(source, "ImageType"), "", "", "", ""]
    if kind not in KINDS_OF_EXAM:
        kind = "INTRAVASCULAR" if header_words(source, "Modality") == ["IVUS"] else ""
    known = re.fullmatch("[0-9A-F]{4}", modes) and int(modes, 16) and not int(modes, 16) & ~MODES
    return [kind, modes] if known else [kind] * bool(kind)


def is_rendered(source: Dataset) -> bool:
    """True if the header says that the picture was made from a 3D volume. It can show a face."""
    return any(int(modes, 16) & RENDERED for modes in kind_of_picture(source)[1:])


def _region(spacing: tuple[float, float], keep: np.ndarray) -> Dataset:
    # Where ultrasound files say how large a pixel is (PS3.3, C.8.5.5)
    rows, columns = np.flatnonzero(keep.any(1)), np.flatnonzero(keep.any(0))
    region = Dataset()
    region.RegionSpatialFormat, region.RegionDataType, region.RegionFlags = TISSUE_IMAGE, 1, 0  # data type 1: tissue
    region.RegionLocationMinX0, region.RegionLocationMinY0 = int(columns[0]), int(rows[0])
    region.RegionLocationMaxX1, region.RegionLocationMaxY1 = int(columns[-1]), int(rows[-1])
    region.PhysicalUnitsXDirection = region.PhysicalUnitsYDirection = CENTIMETRES
    region.PhysicalDeltaY, region.PhysicalDeltaX = (float(f"{mm / 10:.4g}") for mm in spacing)
    return region


def region_spacing(ds: Dataset) -> tuple[float, float] | None:
    """Height and width of a pixel in mm from a region that `write_clean_dicom` wrote. None for anything else."""
    try:
        (region,) = ds.SequenceOfUltrasoundRegions
        height, width = 10 * region.PhysicalDeltaY, 10 * region.PhysicalDeltaX
        keep = np.zeros((ds.Rows, ds.Columns), bool)
        keep[
            region.RegionLocationMinY0 : region.RegionLocationMaxY1 + 1,
            region.RegionLocationMinX0 : region.RegionLocationMaxX1 + 1,
        ] = True
        plausible = PIXEL_MM[0] <= min(height, width) and max(height, width) <= PIXEL_MM[1]
        return (height, width) if plausible and region == _region((height, width), keep) else None
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _code(value: str, meaning: str) -> Dataset:
    code = Dataset()
    code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = value, "DCM", meaning
    return code


def new_uid(old: str, secret: bytes) -> str:
    """The same text always gives the same UID, so that images of one study stay together."""
    digest = hmac.new(secret, old.encode(), hashlib.sha256).digest()
    return f"2.25.{uuid.UUID(bytes=digest[:16], version=4).int}"  # after 2.25. the standard wants a UUID as one number


def checked_age(age: str) -> str:
    """The age if it has the standard form (045Y, 006M ...), else "". 90 and above becomes 090Y: such ages are rare."""
    if not re.fullmatch(r"[0-9]{3}[DWMY]", age):
        return ""
    return "090Y" if age[-1] == "Y" and int(age[:3]) >= 90 else age


def shifted(day: str, days: int) -> str:
    """A date of the form 20230417 moved by `days`, or "" if it has another form."""
    try:
        moved = datetime.strptime(day, "%Y%m%d") + timedelta(days)
    except (ValueError, OverflowError):
        return ""
    return moved.strftime("%Y%m%d") if re.fullmatch(r"[0-9]{8}", day) and moved.year >= 1000 else ""


def pixel_spacing(source: Dataset, keep: np.ndarray) -> tuple[tuple[float, float] | None, bool]:
    """Height and width of one pixel in mm for the kept area, if known, and whether that is clear."""
    scales = scales_on_screen(source, keep.shape)
    around = [spacing for spacing, area in scales.items() if area[keep].mean() >= INSIDE]
    return (around[0], True) if len(around) == 1 else (None, not scales)


def _jpeg(frame: np.ndarray) -> bytes:
    # OpenCV, because Pillow lets only one thread at a time do a large part of the work
    how = [cv2.IMWRITE_JPEG_QUALITY, QUALITY]
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        how += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422]  # what YBR_FULL_422 promises
    content = cv2.imencode(".jpg", frame, how)[1].tobytes()
    # Without the JFIF part, which comes after the first two bytes. The header says already what the colours are, and
    # the standard advises against a second statement (PS3.5, 8.2.1).
    if content[2:4] != b"\xff\xe0":
        return content
    return content[:2] + content[4 + int.from_bytes(content[4:6], "big") :]


def _jpeg_2000(frame: np.ndarray) -> bytes:
    """A picture that gives back the very same pixels."""
    if frame.ndim == 2 and min(frame.shape) >= SMALL:
        # OpenCV writes several at a time, and Pillow one. The picture itself is the last box of what OpenCV writes
        packed = cv2.imencode(".jp2", frame, [cv2.IMWRITE_JPEG2000_COMPRESSION_X1000, 1000])[1].tobytes()
        content = packed[packed.index(b"jp2c\xff\x4f\xff\x51") + 4 :]
    else:  # OpenCV packs each color on its own, which takes three times the space
        file = io.BytesIO()
        Image.fromarray(frame).save(file, "JPEG2000", no_jp2=True, irreversible=False, mct=int(frame.ndim == 3))
        content = file.getvalue()
    # Without the comment that names the program. Each part in front of the pixels has a mark, and then its length
    at = 2
    while (mark := content[at : at + 2]) != b"\xff\x90":
        size = 2 + struct.unpack(">H", content[at + 2 : at + 4])[0]
        if mark == b"\xff\x64":
            content = content[:at] + content[at + size :]
        else:
            at += size
    return content
