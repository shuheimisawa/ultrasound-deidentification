"""File names: which reveal nothing about a patient, and how a message refers to a file whose name might."""

from __future__ import annotations

import re
import secrets
import unicodedata
from collections.abc import Iterable
from pathlib import Path

from ultrasound_deidentification.files import IMAGE_TYPES, VIDEO_TYPES, file_stem, file_type

# What this tool calls patients, and `unknown` those of files that do not say whose they are. Some hospitals use such
# names as well.
NEW_PATIENT = re.compile(r"(?:patient|unknown)[0-9]{6}")
# The random end of the names of its files never looks like a date, with the year at the start or at the end
NEW_FILE = re.compile(rf"{NEW_PATIENT.pattern}_(?!(19|20)[0-9]{{6}}$|[0-9]{{4}}(19|20)[0-9]{{2}}$)[0-9a-f]{{8}}")
# Not here: words that are also first names or surnames, such as Im, Val, Case, Still, Normal, Lung or Echo, and
# "patient", which turns the number after it into a patient number
SAFE_WORDS = (
    "image|images|img|mask|masks|label|labels|frames|scan|scans|cine|video|videos|clip|us|ultrasound|dicom|"
    "training|validation|test|left|right|apical|liver|breast|thyroid|kidney|classes|class|healthy|abnormal|"
    "disease|diseased|benign|malignant|clean|files|data|dataset|results|view|views|parasternal|subcostal|"
    "suprasternal|transverse|sagittal|longitudinal|coronal|cardiac|carotid|abdomen|abdominal|gallbladder|spleen|"
    "pancreas|bladder|uterus|ovary|prostate|fetal|fetus|lesion|nodule|cyst|tumor|tumour"
)
# A word of the list, a short number, or both. 19.. and 20.. look like a year of birth.
SAFE_TOKEN = re.compile(rf"(?:{SAFE_WORDS})?(?!(?:19|20)[0-9]{{2}}$)[0-9]{{0,4}}", re.IGNORECASE)
SHORT_DATE = re.compile(r"(?<![0-9])[0-9]{1,2}[ _.-]+[0-9]{1,2}[ _.-]+[0-9]{2}(?![0-9])")
# A list of structures beside segmentation masks, as public datasets have it. It is no scan
STRUCTURES_FILE = "classes.txt"
MASK_FOLDERS = {"masks", "mask", "labels", "label", "labelstr", "labelsts", "gt", "ground_truth", "groundtruth"}
MASK_FOLDERS |= {"segmentations", "segmentation", "annotations"}
MASK_SUFFIX = re.compile(r"(?<=.)[ _.-]+(masks?|gt|labels?|seg|segmentation|annotation)([ _-]?\d+)?$", re.IGNORECASE)
# Only wording that clearly names a person. A bare number such as 0012_03 could just as well be a date or a counter.
# "case" comes last, because case000_patient00 numbers the recordings and the patients.
PATIENT_WORDS = (
    re.compile(r"(?:^|[/ _.-])((?:patient|pat|subject|subj|sub|pt)[ _-]?\d+)", re.IGNORECASE),
    re.compile(r"(?:^|/)(p\d{2,})(?=[ _.-])", re.IGNORECASE),
    re.compile(r"(?:^|[/ _.-])(case[ _-]?\d+)", re.IGNORECASE),
)
SHORT_P = re.compile(r"(?:^|/)(p\d)(?=[ _.-])", re.IGNORECASE)  # alone, p1 could just as well be a plane or a phase
KNOWN_TYPES = (*IMAGE_TYPES, *VIDEO_TYPES, ".csv", ".txt", ".json", ".zip", ".pdf", ".xlsx")
# Five digits and more are record or serial numbers; models such as S2000 have four. ^ joins the parts of a DICOM name.
PERSONAL = re.compile(
    r"[0-9]{5}|\b(19|20)[0-9]{2}\b|[0-9]{1,2}/[0-9]{1,2}/[0-9]{2}|[\^@]|\b(dr|mr|mrs|ms|miss|prof)\b", re.IGNORECASE
)
MONTH = (
    "(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|"
    "nov(?:ember)?|dec(?:ember)?)"
)
WRITTEN_DATE = re.compile(  # 02JAN1987, Jan. 2, 87
    rf"(?<![0-9])[0-9]{{1,2}}[ _.-]*{MONTH}[ _.,-]*[0-9]{{2}}|{MONTH}[ _.-]*[0-9]{{1,2}}[ _.,-]+[0-9]{{2}}",
    re.IGNORECASE,
)


def is_outline(inside: Path) -> bool:
    """Whether a file holds outlines and is no scan, going by its path inside the folder: a_gt.png, masks/a.png."""
    folders = {folder.lower() for folder in inside.parts[:-1]}
    return bool(MASK_FOLDERS & folders or MASK_SUFFIX.search(file_stem(inside)))


def folded(name: str) -> str:
    """A folder name in the form in which two are compared: macOS stores accents as separate characters."""
    return unicodedata.normalize("NFC", name).lower()


def is_new_folder(name: str, around: str) -> bool:
    """Whether a folder has a name that this tool gives: the new name of a patient, or a number after the name of the
    folder `around` it if it has one. A number such as 1950 would look like a year."""
    return bool(not around and NEW_PATIENT.fullmatch(name)) or bool(
        re.fullmatch(rf"(?:folder|{re.escape(around) or 'folder'})_(?!(?:19|20)[0-9]{{2}}$)[0-9]{{2,4}}", name)
    )


def new_ending() -> str:
    """What tells the files of one patient apart: random, so that it says nothing about their order."""
    while not NEW_FILE.fullmatch(f"patient000000_{(ending := secrets.token_hex(4))}"):
        pass  # by chance, it can look like a date
    return ending


def is_harmless(name: str) -> bool:
    """True if a name consists of harmless words and at most one short number. Anything unknown may be a name."""
    # Two numbers can be a date or a record number such as 0311-55, and so can a number alone
    parts = re.split(r"[ _.-]+", name)
    return (
        all(SAFE_TOKEN.fullmatch(part) for part in parts)
        and len(re.findall(r"[0-9]+", name)) <= 1
        and bool(re.search(r"[a-z]", name, re.IGNORECASE))
    )


def may_name_someone(text: str, known: Iterable[str] = ()) -> bool:
    """For a text that should name a thing, such as a scanner model: True if it holds a date, a year, a long number, a
    title such as Dr, a name in DICOM form, or a word of `known`, such as the patient's name."""
    text, known = _plain(text), [_plain(value) for value in known]
    # A single Latin letter is an initial, a single Chinese one a whole name
    words = {word for value in known for word in re.findall(r"[^\W_]+", value) if len(word) > 1 or not word.isascii()}
    whole = set(re.findall(r"[^\W_]+", text))
    # Short ones only as a whole word: Li is not in "clinic". Other scripts have no gaps between the words
    return bool(
        SHORT_DATE.search(text)
        or WRITTEN_DATE.search(text)
        or PERSONAL.search(text)
        or words & whole
        or any(word in text for word in words if len(word) > 3 or not word.isascii())
    )


def _plain(text: str) -> str:
    # In small letters without accents, and with 0 to 9 for the digits of every script. The same name can be written in
    # several ways: with an accent as a character of its own, with the wide letters of Japanese programs, or without
    letters = (letter for letter in unicodedata.normalize("NFKD", text) if not unicodedata.combining(letter))
    return re.sub(r"\d", lambda digit: str(int(digit[0])), "".join(letters).casefold())


def label(path: Path, number: int) -> str:
    """A label to find the file by, without a person's name: its number in the sorted folder and its harmless words."""
    return f"file {number} ({shown_name(path)})"


def shown_name(path: Path) -> str:
    """The name of a file, with every word hidden that might name a person. Random names of this tool stay."""
    kind = file_type(path) if file_type(path) in KNOWN_TYPES else ""
    stem = path.name[: len(path.name) - len(file_type(path))]
    if SHORT_DATE.search(stem):
        stem = "***"
    elif not NEW_FILE.fullmatch(stem):
        several = len(re.findall(r"[0-9]+", stem)) > 1  # two short numbers can be a date
        stem = re.sub(
            r"[^\W_]+",
            lambda word: (
                word[0] if _may_be_shown(word[0]) and not (several and re.search(r"[0-9]", word[0])) else "***"
            ),
            stem,
        )
        stem = re.sub(r"[^\w .*()+-]", "", stem)
    return f"{stem}{kind}"


def _may_be_shown(word: str) -> bool:
    return bool(SAFE_TOKEN.fullmatch(word)) and not re.search(r"[0-9]{3}", word)


def patient_in_name(name: str, short: bool = False) -> str:
    """The part of a file name or path that clearly names a patient, such as patient012, or "". `short`: also p1."""
    for words in (*PATIENT_WORDS, *([SHORT_P] if short else [])):
        if match := words.search(name):
            return re.sub(r"[ _-]", "", match[1]).lower()
    return ""


def counts_patients(names: Iterable[str]) -> bool:
    """True if a file name or path starts with p10 or a higher number. Then p1 is a patient, too."""
    return any(PATIENT_WORDS[1].search(name) for name in names)


def same_person(name: str) -> str:
    """A patient's name or number in the form in which it is compared: P 01, p01 and P1 are one person."""
    name = re.sub(r"[\s_-]+", " ", unicodedata.normalize("NFKC", name).casefold()).strip()
    # A mark between two numbers stays: 1-12 and 11-2 are two people
    return re.sub(r"(?<!\d)0+(?=\d)", "", re.sub(r"(?<=[^\W\d]) (?=\d)", "", name))
