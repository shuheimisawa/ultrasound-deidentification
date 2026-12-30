"""Searches a folder for residual identifiers: file and folder names, headers, hidden parts, burned-in text."""

from __future__ import annotations

import contextlib
import os
import re
import textwrap
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from pydicom.uid import PYDICOM_IMPLEMENTATION_UID, UID_dictionary

from ultrasound_deidentification._slicer.annotation_file import texts_in
from ultrasound_deidentification._slicer.dicom_header import (
    AREA_ONLY,
    ASSUMED_RATE,
    CLEAN_PIXELS,
    DATES,
    IMPLEMENTATION,
    KEEPS_AGE_AND_SEX,
    KINDS_OF_EXAM,
    MAKER,
    MODEL,
    OPTION_OF,
    OPTIONS,
    PLACE_IN_THE_EXAM,
    PROFILE,
    REGION,
    SENTENCES,
    SHIFTED_DATES,
    STAGE_AND_VIEW,
    STANDARD,
    WHOLE_PICTURE,
    WORDS,
    _code,
    checked_age,
    how_made,
    region_spacing,
    shifted,
)
from ultrasound_deidentification.files import (
    DEFAULT_FPS,
    PIXEL_MM,
    file_stem,
    file_type,
    header_numbers,
    header_words,
    read_pixels,
    to_grey_levels,
)
from ultrasound_deidentification.geometry import FAN_COLUMNS, FANS_FILE, read_fans
from ultrasound_deidentification.hidden_parts import dicom_parts, listed, nifti_parts, photo_parts, video_parts
from ultrasound_deidentification.known_patients import KNOWN_PATIENTS_TEXT
from ultrasound_deidentification.labels import BETWEEN, LABELS_FILE, why_not
from ultrasound_deidentification.names import (
    NEW_FILE,
    NEW_PATIENT,
    is_harmless,
    is_new_folder,
    label,
    may_name_someone,
    shown_name,
)
from ultrasound_deidentification.originals import (
    WORKERS,
    FileProblem,
    Finding,
    is_hidden,
    kind_of,
    list_files,
    look_into,
    quiet,
    reason,
    stamp,
    unchanged,
)
from ultrasound_deidentification.regions import REGION_COLUMNS, REGIONS_FILE, read_regions
from ultrasound_deidentification.tables import (
    listed_as,
    read_rows,
    read_text,
    table_key,
    write_table,
)
from ultrasound_deidentification.text_search import DARK, networks, text_in_frames
from ultrasound_deidentification.who_is_who import PATIENTS_FILE, REPORT_FILE, UID_KEY_TEXT, counted, digest_of

if TYPE_CHECKING:
    from pydicom.dataelem import DataElement
    from pydicom.dataset import Dataset
    from pydicom.tag import BaseTag

    from ultrasound_deidentification.originals import Listing

# The only DICOM fields that are passed over, if they hold what belongs there: size, coding and timing of the picture.
# Everything else is reported.
STRUCTURE = {
    "FileMetaInformationGroupLength",
    "SamplesPerPixel",
    "PlanarConfiguration",
    "NumberOfFrames",
    "FrameIncrementPointer",
    "FrameTime",
    "Rows",
    "Columns",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "PixelData",
}
LARGEST_NUMBER = 65_535  # what Rows and Columns can hold, and below nearly every date with six digits
# Other limits. Most are lower, because a program that shows the picture may pass over a wrong number in these fields
LARGEST = {
    "NumberOfFrames": 999_999,  # `dicom_parts` compares it with the frames
    "FileMetaInformationGroupLength": 9999,
    "SamplesPerPixel": 4,
    "PlanarConfiguration": 1,
    "BitsAllocated": 64,
    "BitsStored": 64,
    "HighBit": 63,
    "PixelRepresentation": 1,
}
VERSION = r"[0-9]\.[0-9]{1,2}\.[0-9]{1,2}"
MODES = "0[0-7]{2}[0-9A-F]"  # of the scanner, in ImageType
# The defined terms of the DICOM standard (PS3.3, C.12.1.1.2). 6 is no term, but some programs name plain ASCII so
CHARACTER_SETS = "6|13|58|87|100|101|109|110|126|127|138|144|148|149|159|166|192|203"
KINDS_OF_PICTURE = "|".join(("ORIGINAL", "DERIVED", "PRIMARY", "SECONDARY", *sorted(KINDS_OF_EXAM)))
# These too, but only with the content that this tool or any scanner writes
HARMLESS_VALUES = {
    "FileMetaInformationVersion": re.escape(str(b"\0\1")),
    "ImplementationVersionName": rf"(PYDICOM|US_DEID) {VERSION}",
    "ImplementationClassUID": "|".join(map(re.escape, (PYDICOM_IMPLEMENTATION_UID, IMPLEMENTATION))),
    # Only the numbers that the DICOM standard knows, because any other one can end like a date
    **dict.fromkeys(
        ("SOPClassUID", "MediaStorageSOPClassUID", "TransferSyntaxUID"), "|".join(map(re.escape, UID_dictionary))
    ),
    "SpecificCharacterSet": rf"(\W*(ISO_IR|ISO 2022 IR) ({CHARACTER_SETS})\b|\W*GB18030|\W*GBK)*\W*",
    "LossyImageCompression": "0[01]",
    # The kinds of pictures of the DICOM standard
    "Modality": "US|IVUS|BMUS|BDUS|OT|SC|CR|CT|DX|ES|GM|IO|MG|MR|NM|OCT|OP|OPT|PT|PX|RF|RTDOSE|RTIMAGE|SEG|SM|XA|XC",
    # The modes only once, because several such numbers can be a date
    "ImageType": rf"\W*(({KINDS_OF_PICTURE})\W*)*({MODES}\W*(({KINDS_OF_PICTURE})\W*)*)?",
    **{keyword: "|".join(words) for keyword, words in WORDS.items()},
    **dict.fromkeys(PLACE_IN_THE_EXAM, "[0-9]{1,3}"),
    **dict.fromkeys(STAGE_AND_VIEW, "[0-9]{1,2}"),
    "PixelAspectRatio": r"\W*[0-9]{1,5}\W+[0-9]{1,5}\W*",
    "DerivationDescription": SENTENCES.pattern,
    "PhotometricInterpretation": (
        r"MONOCHROME[12]|RGB|PALETTE COLOR|YBR_(FULL|FULL_422|PARTIAL_422|PARTIAL_420|ICT|RCT)"
    ),
    # JPEG, JPEG-LS, JPEG 2000, HTJ2K, JPEG XL, MPEG-2, H.264 and H.265 (PS3.3, C.7.6.1.1.5.1)
    "LossyImageCompressionMethod": "ISO_(10918_1|14495_1|15444_1|15444_15|18181_1|13818_2|14496_10|23008_2)",
    "LossyImageCompressionRatio": r"[0-9]{1,3}(\.[0-9]{1,3})?",
    "PatientIdentityRemoved": "YES|NO",
    "BurnedInAnnotation": "YES|NO",
    "LongitudinalTemporalInformationModified": "REMOVED|MODIFIED",
    "PatientSex": "[MFO]",
    "PatientName": NEW_PATIENT.pattern,
    "PatientID": NEW_PATIENT.pattern,
}
OUR_UID = re.compile(r"2\.25\.[0-9]{30,39}")  # other programs write short numbers here, some of them dates
OUR_UIDS = {"StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "MediaStorageSOPInstanceUID"}
OUR_CODES = (PROFILE, CLEAN_PIXELS, KEEPS_AGE_AND_SEX, SHIFTED_DATES)
OUR_COUNT = "[1-9][0-9]{0,3}"  # of the series and pictures of our files. Longer numbers can be a date or a patient's
INNER_FILES = {
    "IconImageSequence",
    "EncapsulatedDocument",
    "EncapsulatedDocumentLength",
    "MIMETypeOfEncapsulatedDocument",
}

SHOWN = 4  # examples of each kind of finding
KEPT_NAME = "file names not replaced by random ones. Verify that none identifies a patient"
HARMLESS_NOTES = {"user.DOSATTRIB", "user.com.apple.provenance"}  # from the disks of Windows and Mac computers
CHOSEN = "retained on request"
NOT_PROOF = (
    "The absence of findings does NOT prove that the files are free of identifiers. Text over tissue can be missed, in "
    "particular if it is faint or handwritten. Inspect the files visually before sharing them."
)
NOT_SEARCHED = "The images were not searched for text, as selected in Setup."


class Findings(list):
    """A list of Finding that always prints with a reminder of what such a search can and cannot do."""

    def __init__(self, found: Iterable[Finding] = (), searches_text: bool = True):
        super().__init__(found)
        self.searches_text = searches_text
        self.chosen: Counter = Counter()  # option -> files that keep its fields, with values that look harmless

    def __str__(self) -> str:
        chosen = [f"Retained on request: {what}, in {counted(n, 'file')}." for what, n in sorted(self.chosen.items())]
        chosen += [NOT_SEARCHED] * (not self.searches_text)
        if not self:
            return "\n".join([*chosen, f"The check has no {'further ' * bool(chosen)}findings. {NOT_PROOF}"])
        groups = defaultdict(list)
        for finding in self:
            groups[finding.what].append(finding)
        places = len({finding.path for finding in self})
        lines = [f"REVIEW REQUIRED: {counted(places, 'location')} that may contain identifiers:"]
        for what, group in sorted(groups.items(), key=lambda pair: len(pair[1])):  # or a rare kind would be overlooked
            lines.append(f"* {what}: {len(group)}")
            lines += [f"    {each.file}" + (f": {each.where}" if each.where else "") for each in group[:SHOWN]]
            lines += [f"    ... and {len(group) - SHOWN} more"] * (len(group) > SHOWN)
        return "\n".join([*chosen, *lines, NOT_PROOF])

    __repr__ = __str__


# SHA-256 of a file and its kind, which says how it is opened -> the text in its images, as (what, where)
Searched = dict[tuple[str, str], list[tuple[str, str]]]


def find_patient_details(
    folder: str | Path,
    progress: Callable[[int, int], None] | None = None,
    search_text: bool = True,
    searched: Searched | None = None,
    numbers: dict[str, int] | None = None,
) -> Findings:
    """Search every file of a folder for residual identifiers, hidden files included.

    The values themselves are never shown. Finding nothing is not proof that there is nothing. `search_text`:
    whether the network looks for text in the images, which is pointless where text stays on purpose. Everything else is
    searched all the same.

    `searched` remembers what this network found in which content, for the next time: who corrects one of 20,000 files
    and saves again does not wait for the search of the others. Names, headers and tables are searched every time.

    `numbers`: by which number a person knows a file of the folder, such as that of its original in the review. A file
    that is not among them gets none. Without `numbers`, the files are counted as they are sorted in the folder.
    """
    root = Path(folder).resolve()
    inside = look_into(root)
    files = inside.files

    def check(number: int | None, path: Path) -> list[Finding]:
        if numbers is not None:
            number = numbers.get(path.relative_to(root).as_posix())
        named = shown_name(path) if number is None else label(path, number)
        found = [Finding(named, what, path=path) for what in _around(path, inside)]
        try:
            if is_hidden(path.relative_to(root)):
                found.append(Finding(named, "hidden files, which were not searched", path=path))
                return found
            for what, where in _details(path, search_text, searched):
                found.append(Finding(named, what, where, path))
        except Exception as error:  # keep what was found before the file became unreadable
            why = reason(error) if isinstance(error, FileProblem) else ""
            found.append(
                Finding(named, "files that could not be read completely and were not fully searched", why, path)
            )
        return found

    folders = [(f"folder {number}", path) for number, path in enumerate(inside.folders, 1)]
    findings = Findings(
        (
            Finding(named, "folder names with words or numbers that may identify a patient", path=path)
            for named, path in folders
            if not _folder_passes(path.name, "" if path.parent == root else path.parent.name)
        ),
        search_text,
    )
    others = [("the folder itself", root), *folders, *((shown_name(path), path) for path in inside.others)]
    findings += [Finding(named, what, path=path) for named, path in others for what in _around(path, inside)]
    with quiet, networks, ThreadPoolExecutor(WORKERS) as pool:
        with contextlib.closing(pool.map(check, range(1, len(files) + 1), files)) as results:  # `progress` may end it
            for done, found in enumerate(results, 1):
                findings += [finding for finding in found if finding.what != CHOSEN]
                findings.chosen.update(finding.where for finding in found if finding.what == CHOSEN)
                if progress:
                    progress(done, len(files))
    return findings


def _around(path: Path, inside: Listing) -> Iterator[str]:
    """What a file or folder can give away whatever it holds, and why it could not be searched."""
    if path in inside.closed:
        yield "folders that could not be opened, so their contents were not searched"
    if path.is_symlink():
        yield "links to other locations. A link contains the name of its target, which may identify a patient"
    elif path in inside.others:
        yield "entries that are neither files nor folders. They were not searched"
    try:  # only Linux tells this, and it uses other names for its own notes
        if any(note.startswith("user.") and note not in HARMLESS_NOTES for note in os.listxattr(path)):
            yield "attributes that the operating system stores with a file, such as its download address"
    except (AttributeError, OSError):
        pass


def _name_passes(name: str) -> bool:
    return bool(NEW_FILE.fullmatch(name)) or is_harmless(name)


def _folder_passes(name: str, around: str) -> bool:
    return is_new_folder(name, around) or _name_passes(name)


def _details(path: Path, search_text: bool, searched: Searched | None = None) -> Iterator[tuple[str, str]]:
    # (what, where) of every possible patient detail in one file
    if private := _private_list(path):
        yield private, ""
        return
    if path.name == REPORT_FILE:
        header, rows = read_rows(path)
        if not _is_own_report(header, rows, path.parent) or any(_table_details(path, header, rows)):
            yield (
                f"{REPORT_FILE} was modified, or does not match the files beside it any more. Inspect or delete it",
                "",
            )
        return
    if path.name == PATIENTS_FILE:
        header, rows = read_rows(path)
        if extra := len(set(header) - {"file", "patient", ""}):
            yield "patients.csv has columns other than file and patient", f"{extra} more"
        if not all(NEW_PATIENT.fullmatch(patient := row.get("patient", "")) or is_harmless(patient) for row in rows):
            yield "the patient column may contain original patient identifiers", ""
        yield from _table_details(path, header, rows)
        return
    if path.name == FANS_FILE:
        header, rows = read_rows(path)
        if tuple(header) != FAN_COLUMNS or len(read_fans(path)) != len(rows):
            yield f"{FANS_FILE} contains more than the shape of each image", ""
        yield from _table_details(path, header, rows)
        return
    if path.name == REGIONS_FILE:
        header, rows = read_rows(path)
        if tuple(header) != REGION_COLUMNS or len(read_regions(path)) != len(rows):
            yield f"{REGIONS_FILE} contains more than the region of each image", ""
        yield from _table_details(path, header, rows)
        return
    if path.name == LABELS_FILE:
        header, rows = read_rows(path)
        if header[:2] != ["file", "patient"] or not all(NEW_PATIENT.fullmatch(row["patient"]) for row in rows):
            yield f"{LABELS_FILE} contains more than labels", ""
        texts = [*header[2:], *(each for row in rows for group in header[2:] for each in row[group].split(BETWEEN))]
        if any(why_not(text) for text in texts if text):
            yield f"{LABELS_FILE} contains labels that may identify a patient", ""
        yield from _table_details(path, header, rows)
        return
    if path.suffix.lower() == ".json" and (texts := texts_in(path)) is not None:
        if not _name_passes(path.stem):
            yield "file names with words or numbers that may identify a patient", ""
        if texts:
            yield "free text in a SlicerUltrasound file", ", ".join(texts)
        return
    if not _name_passes(stem := file_stem(path)):
        yield "file names with words or numbers that may identify a patient", ""
    # A kept name passed this same rule when it was kept, so it is pointed out rather than passed
    kept = [(KEPT_NAME, "")] * (not NEW_FILE.fullmatch(stem) and is_harmless(stem))
    if file_type(path).startswith(".nii"):
        yield from nifti_parts(path)
        pixels = read_pixels(path)
        grey = pixels.frames if pixels.finished else to_grey_levels(pixels.frames)
        if search_text:
            yield from _text_details(grey.astype("uint8"))
        # The fractions of the darkest level can hold text that no screen shows. In pictures as dark as this one, the
        # search counts only whole lines of letters
        if search_text and (grey % 1).any() and any(text_in_frames((grey.clip(0, 1) * (DARK - 1)).astype("uint8"))):
            yield "burned-in text that is too dark to be visible", ""
        yield from kept
    elif kind := kind_of(path):
        yield from {"DICOM": _dicom_details, "photo": photo_parts, "video": video_parts}[kind](path)
        content = digest_of(path)
        known = search_text and searched and searched.get((content, file_type(path)))
        if not isinstance(known, list):
            with unchanged(path, kind, content) as picture:
                known = [*_text_details(picture.frames)] if search_text else []
            if search_text and searched is not None:
                searched[content, file_type(path)] = known
        yield from known
        yield from kept
    else:
        yield "files that are not images. They were not searched and require manual inspection", ""


def _table_details(path: Path, header: list[str], rows: list[dict]) -> Iterator[tuple[str, str]]:
    # What a table with one line for each file holds beside its columns, and the names of files that are gone
    cells = [*header, *(cell for row in rows for column, cell in row.items() if column)]
    if Counter(re.findall(r"\w", read_text(path).lower())) != Counter(re.findall(r"\w", "".join(cells).lower())):
        yield f"{path.name} contains cells outside its columns", ""
    names = {table_key(row["file"]) for row in rows if row.get("file")}
    gone = names - {listed_as(names, file.relative_to(path.parent)) for file in path.parent.rglob("*")}
    parts = {pair for name in gone for pair in zip(name.split("/"), ["", *name.split("/")]) if len(pair[0]) > 1}
    if not all(_folder_passes(*pair) for pair in parts):  # a single letter names no person
        yield f"{path.name} lists files that are not in the folder, and their names may identify a patient", ""


def _private_list(path: Path) -> str:
    # By what is in it, because a copy can have any name: a browser calls a second download PRIVATE_who_is_who (1).csv
    with path.open("rb") as file:
        start = file.read(1 << 12).replace(b"\0", b"")  # Excel may save it with two bytes for each letter
    if b"original_file" in start and b"original_patient" in start:
        return "THE PRIVATE LINKAGE TABLE with the original names. Never share it"
    if b"original_folder" in start and b"new_folder" in start:
        return "THE PRIVATE TABLE OF FOLDERS with the original names. Never share it"
    if b'"sha256"' in start and b'"status"' in start and b'"corners"' in start:
        return "THE PRIVATE LIST OF REVIEW DECISIONS with the original file names. Never share it"
    # What was added to a list since (`tables.Ledger`) begins with an empty line, and does not name all groups each time
    for begins, holds in ((b'{"groups"', b'"files"'), (b'{"files"', b'"declined"')):
        if start.lstrip().startswith(begins) and holds in path.read_bytes():
            return "THE PRIVATE LIST OF LABELS with checksums of the original files. Never share it"
    if b'"search"' in start and b'"found"' in start:
        return "THE PRIVATE LIST OF DETECTION RESULTS for the originals. Never share it"
    if start.startswith(UID_KEY_TEXT[:40].encode()):
        return "THE PRIVATE KEY of the new UIDs. Never share it"
    if start.startswith(b'{"about":"' + KNOWN_PATIENTS_TEXT.encode()):
        return "THE PRIVATE LIST OF KNOWN PATIENTS of earlier sessions. Never share it"
    return ""


def _text_details(frames: Iterable) -> Iterator[tuple[str, str]]:
    if count := sum(map(bool, text_in_frames(frames))):
        yield "burned-in text", f"in {count} of {len(frames)} frames" if len(frames) > 1 else ""


def _dicom_details(path: Path) -> Iterator[tuple[str, str]]:
    import pydicom

    ds = pydicom.dcmread(path, defer_size="64 KB")
    ours, chosen = how_made(ds) is not None, _chosen_fields(ds)
    fields, private, layers, inner, kept = [], 0, 0, [], set()
    # As they are stored, because bytes after the end of the data are read as some element behind the pixels
    for tag in [*ds.file_meta.keys(), *ds.keys()]:
        element = None if tag.is_private or tag.group & 0xFF00 in (0x5000, 0x6000) else _element(ds, tag)
        if element is None:
            private, layers = private + tag.is_private, layers + (not tag.is_private)
        elif element.keyword in INNER_FILES:
            inner.append(element.name)
        elif element.keyword in chosen and not element.is_empty and _shown(ds, element.keyword, element) is not None:
            kept.add(chosen[element.keyword])
        elif not _is_structure(ds, element, ours):
            fields.append(element.name if element.keyword else "unknown field")
    if inner:
        yield "embedded images or documents in the DICOM file", listed(inner)
    if fields:
        # Unique numbers last: every DICOM file has them, and they must not hide a name
        yield "DICOM fields that may identify the patient", listed(sorted(fields, key=lambda name: "UID" in name))
    if private:
        yield "private DICOM fields, which can contain any information", f"{private} fields"
    if layers:
        yield "additional graphic layers in the DICOM file", "overlays or curves"
    if any(ds.preamble or b""):
        yield "unknown data before the DICOM header", ""
    yield from ((CHOSEN, what) for what in sorted(kept))
    yield from dicom_parts(path, ds)


def _chosen_fields(ds: Dataset) -> dict[str, str]:
    # Fields that a person chose to keep beyond the standard, as a file of ours says: DICOM name -> option
    return {
        keyword: f"{OPTIONS[name].group.lower()}: {OPTIONS[name].label.lower()}"
        for name in how_made(ds) or ()
        if name not in STANDARD
        for keyword in OPTIONS[name].fields
    }


def _element(ds: Dataset, tag: BaseTag) -> DataElement:
    return (ds.file_meta if tag.group == 2 else ds)[tag]


def _has_usual_type(element: DataElement) -> bool:
    # A file says itself of what type a value is, so a text or a date can stand in the field of a number
    from pydicom.datadict import dictionary_VR

    return element.VR == dictionary_VR(element.tag)


def _digits(number: object) -> int:
    # How exact a number is. `dicom_header` writes 8 digits of a time and 4 of a size, and more could hide a date
    return len(re.sub(r"[^0-9]", "", str(number)).strip("0"))


def _is_structure(ds: Dataset, element: DataElement, ours: bool) -> bool:
    if element.is_empty or element.keyword == "PixelData":  # of the picture, `dicom_parts` looks at every byte
        return True
    if not element.keyword or not _has_usual_type(element):
        return False
    if element.keyword == "FrameIncrementPointer":  # the names of other fields, as numbers
        from pydicom.datadict import dictionary_has_tag

        fields = element.value if element.VM > 1 else [element.value]
        return all(dictionary_has_tag(field) for field in fields)
    if element.keyword in STRUCTURE:
        most = LARGEST.get(element.keyword, LARGEST_NUMBER)
        is_number = isinstance(element.value, int | float) and 0 <= element.value <= most
        # 010287 is a date
        return is_number and not re.match("0[0-9]", str(element.value)) and _digits(element.value) <= 8
    if element.keyword == REGION:
        return ours and region_spacing(ds) is not None
    if element.keyword == "PixelSpacing":
        sizes = header_numbers(ds, "PixelSpacing")
        is_size = len(sizes) == 2 and all(PIXEL_MM[0] <= mm <= PIXEL_MM[1] for mm in sizes)
        return is_size and all(_digits(mm) <= 4 for mm in element.value)
    if element.keyword in PLACE_IN_THE_EXAM and ours:  # counted anew, so more digits are allowed than elsewhere
        return bool(re.fullmatch(OUR_COUNT, str(element.value)))
    if element.keyword == "DeidentificationMethod":
        first = element.value if isinstance(element.value, str) else element.value[0]
        return ours and bool(re.match(rf"US_DEID {VERSION}:", first))
    if element.keyword == "DeidentificationMethodCodeSequence":
        return ours and all(code in [_code(*entry) for entry in OUR_CODES] for code in element.value)
    value = str(element.value)
    if element.keyword in ("PatientName", "PatientID") and not ours:  # some hospitals write patient773194 as well
        return False
    if element.keyword in OUR_UIDS:
        return ours and bool(OUR_UID.fullmatch(value))
    if element.keyword == "PatientAge":
        return checked_age(value) == value
    return element.keyword in HARMLESS_VALUES and bool(re.fullmatch(HARMLESS_VALUES[element.keyword], value))


# What the clean files hold, read back from them

REPORT_COLUMNS = ("field", "keyword", "what_happened", "value", "files")
PRIVATE, DRAWINGS = "(private)", "(overlay or curve)"
FORMAT, EMPTY, IMAGE, AGE_AND_SEX = "Image format details", "Required fields", "Image", "Patient age and sex"
NO_FRAME_TIME = "Frame time, not known"
PIXEL_SIZE = "Pixel size"
COUNTED = "counted anew"
SCANNER, SHIFTED = "Scanner maker and model", "Dates, shifted"
SCANNER_FIELDS = OPTIONS[MAKER].fields + OPTIONS[MODEL].fields
DATE_FIELDS = tuple(OPTIONS[name].fields[0] for name in DATES)
# Rows of the report, in this order: label, what happened, fields. A field of no row gets a row of its own.
ROWS = (
    ("Patient name and ID", "replaced", ("PatientName", "PatientID")),
    ("Study/series/instance UIDs", "replaced", tuple(sorted(OUR_UIDS))),
    (PIXEL_SIZE, "kept", (REGION, "PixelSpacing")),
    ("Position in examination", COUNTED, PLACE_IN_THE_EXAM),
    ("Examination type", "kept", ("BodyPartExamined", "ImageType")),
    ("Laterality", "kept", ("ImageLaterality", "Laterality")),
    ("Transducer type", "kept", ("TransducerType",)),
    ("Stress test stage", "kept", STAGE_AND_VIEW),
    ("Frame time (cine loops)", "kept", ("FrameTime",)),
    (NO_FRAME_TIME, "added, assumed", ("FrameTime",)),
    (AGE_AND_SEX, CHOSEN, ("PatientAge", "PatientSex")),
    (SCANNER, CHOSEN, SCANNER_FIELDS),
    (SHIFTED, CHOSEN, DATE_FIELDS),
    (IMAGE, "kept", ("PixelData",)),
    (
        FORMAT,
        "added",
        tuple(
            sorted(
                STRUCTURE | HARMLESS_VALUES.keys() | {"DeidentificationMethod", "DeidentificationMethodCodeSequence"}
            )
        ),
    ),
)
# The first row that names a field, and the row of videos whose frame time was not known
ROW_OF = {keyword: row for row in reversed(ROWS) for keyword in (row[0], *row[2])}
REPLACED = {"PatientName": NEW_PATIENT, "PatientID": NEW_PATIENT, **dict.fromkeys(OUR_UIDS, OUR_UID)}
SHOWN_AS = {
    "Patient name and ID": "random pseudonym",
    "Study/series/instance UIDs": "new UIDs, not traceable",
    NO_FRAME_TIME: f"{1000 / DEFAULT_FPS:g} ms, assumed",
    FORMAT: "image size and encoding",
    EMPTY: "left empty",
}
PICTURE = {AREA_ONLY: "black outside retained region", WHOLE_PICTURE: "full image, approved"}
RANGED = {
    REGION,
    "PixelSpacing",
    "FrameTime",
    "PatientAge",
    *PLACE_IN_THE_EXAM,
    *STAGE_AND_VIEW,
    *DATE_FIELDS,
}
WITH_UNIT = {
    REGION: "{} mm",
    "PixelSpacing": "{} mm",
    "FrameTime": "{} ms",
    **dict(zip(PLACE_IN_THE_EXAM, ("series {}", "image {}"))),
    **dict(zip(STAGE_AND_VIEW, ("stage {}", "of {}", "view {}", "of {}"))),
}
NOT_SHOWN = "not shown; inspect the file"
NOT_OURS = "not written by this program"
REMOVED = "removed"  # what happened to fields that no file holds any more
VALUES_SHOWN = ("kept", COUNTED, CHOSEN)  # what may have happened to fields whose values are in the report
# What the note on removed fields may name, in this order, and how to know it by DICOM name and kind of value
REMOVED_KINDS = (
    (
        "other patient identifiers",
        lambda keyword, vr: keyword.startswith(("Patient", "OtherPatient", "Ethnic", "Occupation")),
    ),
    ("staff names", lambda keyword, vr: vr == "PN"),
    ("dates", lambda keyword, vr: vr in ("DA", "DT")),
    ("times", lambda keyword, vr: vr == "TM"),
    ("institution and department", lambda keyword, vr: "Institution" in keyword),
    (
        "scanner and transducer",
        lambda keyword, vr: bool(re.search("Manufacturer|Station|Device|Transducer|Software", keyword)),
    ),
    ("private manufacturer fields", lambda keyword, vr: keyword == PRIVATE),
    (
        "free text and comments",
        lambda keyword, vr: (
            vr in ("LT", "ST", "UT") or bool(re.search("Comment|Description|History|Protocol", keyword))
        ),
    ),
    ("accession numbers and other IDs", lambda keyword, vr: vr == "UI" or keyword in ("AccessionNumber", "StudyID")),
    ("overlays and embedded preview images", lambda keyword, vr: keyword in (DRAWINGS, "IconImageSequence")),
)


def removed_fields(source: Dataset, path: Path) -> set[str]:
    """DICOM names of the fields of an original header that its clean copy at `path` does not hold, or holds empty.

    Fields of the picture format are left out: NumberOfFrames 1, for example, is not written, but nothing is lost.
    """
    import pydicom

    present = field_names(pydicom.dcmread(path, stop_before_pixels=True))
    return {name for name in field_names(source) - present if ROW_OF.get(name, ("",))[0] != FORMAT}


def what_happens(name: str) -> str:
    """What a clean copy does with a field of an original, by its DICOM name: "kept", "replaced" by a new value,
    "format" if it is written anew for the image in the copy, or "removed". Of a field in `OPTION_OF`, a person decides,
    and this is what happens if it is not chosen."""
    if name in OPTION_OF:
        return REMOVED
    row, what, *_ = ROW_OF.get(name, ("", REMOVED))
    if row == FORMAT:
        return "format"
    return what if what in ("kept", REMOVED) else "replaced"


def field_names(ds: Dataset) -> set[str]:
    """DICOM names of the fields that hold something. All private fields have one name, as have all overlays."""
    from pydicom.datadict import keyword_for_tag

    found = set()
    for tag in [*getattr(ds, "file_meta", {}).keys(), *ds.keys()]:
        try:
            empty = not tag.is_private and _element(ds, tag).is_empty
        except Exception:  # a value that cannot be read is still there
            empty = False
        if not empty:
            found.add(_name(tag, keyword_for_tag(tag)))
    return found


def _name(tag: BaseTag, keyword: str) -> str:
    if tag.is_private:
        return PRIVATE
    return DRAWINGS if tag.group & 0xFF00 in (0x5000, 0x6000) else keyword or "(unknown)"


def field_report(folder: str | Path, removed: Counter | None = None) -> str:
    """What the clean files in a folder hold, read back from them. Also saved as fields_report.csv in that folder.

    `removed`: DICOM names of the fields of the originals that were left out -> number of files. The values of removed
    or unknown fields are never shown, so the report can be shared.
    """
    with quiet:
        return _field_report(Path(folder), removed or Counter())


class Contents(NamedTuple):
    """What the clean files of a folder hold."""

    table: list[tuple]  # the lines for the person
    rows: list[tuple]  # those of fields_report.csv ...
    pictures: list[tuple]  # ... and, at its end, on the files without fields
    dicom: int  # number of files
    other_files: Counter


# What each copy held when the last report was made. With 20,000 copies, reading them again takes ten seconds
_HELD: dict[tuple[Path, tuple[int, ...]], tuple] = {}


def _held(ds: Dataset) -> tuple[list[str], list[tuple[str, str]], list[tuple], set[str], list, str]:
    """What the report says about one copy: its empty fields, the others with their row, the values to show, all rows,
    the scanner, and how the picture was made."""
    empty, present, shown, in_file, kept = [], [], [], set(), {}
    options, chosen = how_made(ds), _chosen_fields(ds)
    says = "" if options is None else str(ds.get("DerivationDescription"))
    for tag in [*ds.file_meta.keys(), *ds.keys()]:
        element = None if tag.is_private or tag.group & 0xFF00 in (0x5000, 0x6000) else _element(ds, tag)
        name = _name(tag, element.keyword if element is not None else "")
        if element is not None and element.is_empty:
            empty.append(name)
            in_file.add(EMPTY)
            continue
        row = ROW_OF.get(NO_FRAME_TIME if name == "FrameTime" and ASSUMED_RATE in says else name)
        if name == "ImageType" and _shown(ds, name, element) == "":
            row = ROW_OF[FORMAT]  # nothing about the exam
        row = None if row and row[1] == CHOSEN and name not in chosen else row
        present.append((row[0] if row else plain_name(name), name))
        in_file.add(row[0] if row else plain_name(name))
        if row and row[1] in VALUES_SHOWN:
            shown.append((name, kept.setdefault(name, _shown(ds, name, element))))
        elif row and row[1] == "replaced" and not REPLACED[name].fullmatch(str(element.value)):
            shown.append((name, None))
    maker = [kept[name] for name in SCANNER_FIELDS if name in kept]
    how = next((how for text, how in PICTURE.items() if text in says), NOT_OURS)
    return empty, present, shown, in_file, [None if None in maker else " ".join(maker)] * bool(maker), how


def _contents(root: Path) -> Contents:
    import pydicom

    present, empty, shown = Counter(), Counter(), defaultdict(list)
    per_row, pictures, other_files, scanners = Counter(), Counter(), Counter(), []
    dicom, held = 0, {}
    for path in list_files(root):
        if path.name in (PATIENTS_FILE, REPORT_FILE, FANS_FILE, REGIONS_FILE, LABELS_FILE) or is_hidden(
            path.relative_to(root)
        ):
            continue
        if kind_of(path) != "DICOM":
            other_files[{".png": "PNG", ".avi": "video"}.get(file_type(path), "other")] += 1
            continue
        try:
            same = path, stamp(path)
            # The pixels are described by the row Image
            there = _HELD.get(same)  # once: another report can empty it
            ds = None if there else pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:  # not written by this tool, or damaged since
            other_files["other"] += 1
            continue
        dicom += 1
        each = held[same] = there or _held(ds)
        empty_here, present_here, shown_here, in_file, maker, how = each
        empty.update(empty_here)
        present.update(present_here)
        for name, value in shown_here:
            shown[name].append(value)
        per_row.update(in_file)
        if maker:
            scanners.append(maker[0])
        pictures[how] += 1
    _HELD.clear()  # only of the folder that was looked at last
    _HELD.update(held)

    unknown = defaultdict(list)
    for row_label, name in present:
        if row_label not in {row[0] for row in ROWS}:
            unknown[row_label].append(name)
    table, csv_rows = [], []
    for field, what, fields in [
        *ROWS,
        (EMPTY, "added, empty", tuple(sorted(empty))),
        *((field, "not checked", tuple(sorted(names))) for field, names in sorted(unknown.items())),
    ]:
        if field == IMAGE:
            table += [(field if k == 0 else "", how, n) for k, (how, n) in enumerate(pictures.most_common())]
            csv_rows += [(IMAGE, "PixelData", "kept", how, n) for how, n in pictures.most_common()]
            continue
        if not per_row[field]:
            continue
        files = {
            name: empty[name] if field == EMPTY else present[field, name]
            for name in fields
            if field == EMPTY or (field, name) in present
        }
        values = {name: _summary(name, shown[name]) for name in files} if what in VALUES_SHOWN else {}
        if field in (SCANNER, SHIFTED):  # one value for each scanner, one range for all dates
            value = (
                _summary(field, scanners)
                if field == SCANNER
                else _summary(fields[0], [value for name in files for value in shown[name]])
            )
        elif values:  # each only once: the size of a pixel stands in two places
            value = ", ".join(dict.fromkeys(values.values())) + " (standard format only)" * (field == AGE_AND_SEX)
        elif what == "not checked" or None in [value for name in files for value in shown[name]]:
            value = NOT_SHOWN
        else:
            value = SHOWN_AS[field]
        table += [
            (field, value, per_row[field]),
            *[("", what, "")] * (what == CHOSEN),
        ]
        csv_rows += [(field, name, what, values.get(name, ""), n) for name, n in files.items()]
    pictures_only = [
        (f"{kind} files", "", "picture only", "", other_files[kind]) for kind in ("PNG", "video") if other_files[kind]
    ]
    return Contents(table, csv_rows, pictures_only, dicom, other_files)


def _field_report(root: Path, removed: Counter) -> str:
    table, csv_rows, pictures_only, dicom, other_files = _contents(root)
    csv_rows += [(_kind(name) or "other", name, REMOVED, "", n) for name, n in sorted(removed.items())]
    csv_rows += pictures_only
    write_table(root / REPORT_FILE, REPORT_COLUMNS, [dict(zip(REPORT_COLUMNS, row)) for row in csv_rows])

    total = dicom + sum(other_files.values())
    lines = [f"CONTENTS OF THE DE-IDENTIFIED FILES ({counted(total, 'file')})"]
    if table:
        width = max(29, *(len(value) + 2 for _, value, _ in table))
        lines += [
            "",
            f"{'Field':<27}{'In the de-identified files':<{width}}{'Files':>5}",
            *(f"{label:<27}{value:<{width}}{n:>5}".rstrip() for label, value, n in table),
        ]
    if n := other_files["PNG"] + other_files["video"]:
        kinds = " and ".join(kind for kind in ("PNG", "video") if other_files[kind])
        lines += ["", f"{counted(n, f'{kinds} file')}: image data only, no patient fields."]
    if n := other_files["other"]:
        lines += [
            "",
            f"{counted(n, 'other file')}, not written by this program, {'is' if n == 1 else 'are'} not described here.",
        ]
    kinds = [kind for kind, _ in REMOVED_KINDS if kind in {_kind(name) for name in removed}]
    note = (
        f"All other content, including: {', '.join(kinds).replace('dates, times', 'dates and times')}."
        if kinds
        else "All other content."
    ) + " Values are not shown, because they may contain identifiers."
    lines += [
        "",
        "REMOVED FROM ALL FILES",
        *textwrap.wrap(note, 78),
        "",
        f"Saved as {REPORT_FILE} next to the de-identified files. The report contains no identifiers.",
    ]
    return "\n".join(lines)


def _is_own_report(header: list[str], rows: list[dict], folder: Path) -> bool:
    """Whether every row of a table is one that `field_report` writes for the files in `folder`. More files may have
    come since: they are reported by themselves. What was removed is in no file, but these rows hold no values."""
    from pydicom.datadict import tag_for_keyword

    if tuple(header) != REPORT_COLUMNS or any(set(row) != set(REPORT_COLUMNS) for row in rows):
        return False
    contents, n_files = _contents(folder), len(list_files(folder))
    held = {row[:-1] for row in contents.rows + contents.pictures}

    def is_ours(field: str, keyword: str, what: str, value: str, files: str) -> bool:
        if not re.fullmatch("[1-9][0-9]*", files) or len(files) > 5 and int(files) > n_files:
            return False  # a longer number can be a date, unless there are as many files
        if what != REMOVED:
            return (field, keyword, what, value) in held
        is_field = keyword in (PRIVATE, DRAWINGS, "(unknown)") or tag_for_keyword(keyword) is not None
        return is_field and field == (_kind(keyword) or "other") and not value

    return all(is_ours(*(row[column] for column in REPORT_COLUMNS)) for row in rows)


def plain_name(name: str) -> str:
    """What the DICOM standard calls a field, for people."""
    from pydicom.datadict import dictionary_description

    if name in (PRIVATE, DRAWINGS):
        return {PRIVATE: "Private fields", DRAWINGS: "Overlays and curves"}[name]
    try:
        return dictionary_description(name)
    except (KeyError, ValueError):
        return "Unknown field"


def _kind(name: str) -> str:
    from pydicom.datadict import dictionary_VR

    try:
        vr = dictionary_VR(name)
    except (KeyError, ValueError):
        vr = ""
    return next((kind for kind, belongs in REMOVED_KINDS if belongs(name, vr)), "")


def _shown(ds: Dataset, keyword: str, element: DataElement) -> str | None:
    # A kept value as the report shows it, or None if it may hold a patient detail
    if not _has_usual_type(element):
        return None
    if keyword in ("PixelSpacing", "FrameTime") and not _is_structure(ds, element, ours=False):
        return None
    try:
        if keyword in (REGION, "PixelSpacing"):
            sizes = (region_spacing(ds) if keyword == REGION else element.value) or ()
            return (
                " x ".join(f"{float(mm):.2f}" if float(mm) >= 0.1 else f"{float(mm):.3f}" for mm in sizes)
                if len(sizes) == 2
                else None
            )
        if keyword == "FrameTime":
            return f"{float(element.value):.0f}"
    except (TypeError, ValueError):
        return None
    value = str(element.value)
    if keyword == "ImageType" and re.fullmatch(HARMLESS_VALUES[keyword], value):
        return " ".join(header_words(ds, keyword)[2:3])  # the others say only that it is a changed picture
    if keyword in DATE_FIELDS:
        return f"{value[:4]}-{value[4:6]}-{value[6:]}" if shifted(value, 0) == value else None
    if keyword in PLACE_IN_THE_EXAM and how_made(ds) is not None:
        passes = _is_structure(ds, element, ours=True)
    elif keyword in HARMLESS_VALUES:
        passes = bool(re.fullmatch(HARMLESS_VALUES[keyword], value))
    elif keyword == "PatientAge":
        passes = checked_age(value) == value
    else:
        # Excel would run a text such as =1+1 in the report as a formula
        passes = keyword in SCANNER_FIELDS and not may_name_someone(value) and not re.match("[=+-].", value)
    return value if passes else None


def _summary(keyword: str, values: list[str | None]) -> str:
    # One range, or the most common values, of the files
    if None in values:
        return NOT_SHOWN
    counts = Counter(values)
    if keyword in RANGED:
        ordered = sorted(
            counts,
            key=lambda value: [
                float(n) * {"D": 1, "W": 7, "M": 30.4, "Y": 365.25}.get(value[-1], 1)
                for n in re.findall(r"[0-9.]+", value)
            ],
        )
        text = ordered[0] if len(ordered) == 1 else f"{ordered[0]} to {ordered[-1]}"
    else:
        # Equally common values in the order of the alphabet: the order of the files is random, as their names are
        common = sorted(counts, key=lambda value: (-counts[value], value))
        text = " or ".join(common) if len(common) <= 3 else f"{', '.join(common[:3])} and {len(common) - 3} others"
    return WITH_UNIT.get(keyword, "{}").format(text)
