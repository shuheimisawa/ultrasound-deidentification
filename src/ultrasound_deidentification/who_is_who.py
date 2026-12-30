"""The patients of the original files, and the private table that links their new names to the original ones."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import secrets
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

from ultrasound_deidentification.files import AT_ONCE, IMAGE_TYPES, VIDEO_TYPES, DataError, file_type
from ultrasound_deidentification.names import NEW_PATIENT, patient_in_name, same_person
from ultrasound_deidentification.tables import ANY_KIND, listed_as, read_rows, table_key, whole_or_nothing, write_table

PATIENTS_FILE = "patients.csv"
REPORT_FILE = "fields_report.csv"
PRIVATE_FOLDER = "PRIVATE_do_not_share"  # inside the folder with the originals
KEY_FILE = "PRIVATE_who_is_who.csv"
UID_KEY_FILE = "PRIVATE_uid_key.txt"
UID_KEY_TEXT = (
    "Never share this file. From this key and the old identity numbers (UIDs) of your DICOM files, the new ones are "
    "made, so that they are the same in every export."
)
UID_KEY_OF = re.compile(r"(patient[0-9]{6}) ([0-9a-f]{64})")  # a line about one patient, see `uid_keys`
KEY_COLUMNS = (
    "new_file",
    "patient",
    "original_file",
    "original_patient",
    "sha256",
    "clean_folder",
    "clean_sha256",
    "state",
    "date_shift_days",
    "approved_as",  # tells whether the area or an option was changed since
    "written_as",  # tells whether the same file would be written now, see `clean_copies._written_as`
    "original_exam",  # its StudyInstanceUID, see `clean_copies._split`
)
OTHERWISE = "otherwise, a later evaluation on these files will overestimate the performance of a model."
SHIFT = (365, 3650)  # days back by which kept dates move: never close to the real ones, and the year stays unknown
WRITTEN, REMOVED, NOT_OURS = "written", "removed", "changed by someone"  # states of a clean file

# Patient IDs and names that stand for no person
NOBODY = re.compile(
    r"(anon[a-z]*|unknown|none|no ?name|no ?id|test|patient|default|dummy|de-?identified|removed|0+|x+|n/?a)"
    r"[\W_]*",
    re.IGNORECASE,
)
# In the name of a newborn who has none yet: two of them can have the same birthday, as twins have
UNNAMED = re.compile(r"baby|boy|girl|newborn|neonate|infant|twin", re.IGNORECASE)
BIRTH_DATE = re.compile(r"(19(?!00)|20)[0-9]{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])")  # 1900 is a scanner's guess
KNOWN_ID = re.compile(r"(DICOM patient ID|named|listed) (.*)", re.DOTALL)
NAME_ONLY = re.compile(r"DICOM patient name (.*?)( [0-9]{8})?", re.DOTALL)


def counted(n: int, one: str, many: str = "") -> str:
    """1 file, 2 files, 20,000 files."""
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def digest_of(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def written_path(path: Path | str) -> str:
    """A path as the private table holds it: a name in an old encoding has bytes that cannot be written as text."""
    return str(path).encode("utf-8", "backslashreplace").decode("utf-8")


def look_at_copies(rows: list[dict], out_dir: Path) -> tuple[list[dict], list[str], list[str]]:
    """Look for earlier clean copies. Returns the rows of those that are as this tool wrote them, and the names of those
    that were changed and of those that are gone. The rows of these say so afterwards."""
    unchanged, changed, missing = [], [], []

    def content(row: dict) -> str | None:
        path = out_dir / row["new_file"]
        return digest_of(path) if path.is_file() else None

    with ThreadPoolExecutor(AT_ONCE) as pool:
        contents = list(pool.map(content, rows))
    for row, now in zip(rows, contents):
        if now is None:
            row["state"] = REMOVED
            missing.append(row["new_file"])
        elif now != row["clean_sha256"]:
            row["state"] = NOT_OURS
            changed.append(row["new_file"])
        else:
            unchanged.append(row)
    return unchanged, changed, missing


def delete_copies(rows: list[dict], out_dir: Path) -> None:
    """Delete clean copies. Their rows stay and say so, because copies of them may have been passed on already."""
    for row in rows:
        try:
            (out_dir / row["new_file"]).unlink(missing_ok=True)
        except PermissionError as error:
            raise DataError(
                "An earlier de-identified file is open in another program. Close it there and repeat this step."
            ) from error
        with contextlib.suppress(OSError):  # it stops at the first folder that holds something else
            for folder in list(Path(row["new_file"]).parents)[:-1]:
                (out_dir / folder).rmdir()  # its name may be that of a patient
        row["state"] = REMOVED


def as_recorded(out_dir: Path, folder: Path) -> str:
    """An output folder as the private table of the input `folder` names it: next to the input folder by its name alone,
    so that both can be moved together, and anywhere else by its whole path."""
    return written_path(Path(out_dir.name) if out_dir.parent == folder.parent else out_dir)


def recorded_place(name: str, folder: Path) -> Path | None:
    """Where the output folder is that the private table calls `name`. None if it is the path of another system."""
    return None if _is_whole_path(name) and not Path(name).is_absolute() else folder.parent / name


def _is_whole_path(name: str) -> bool:
    # Of any system: a table on a network drive can be used by several
    return PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute()


def claim_copies(rows: list[dict], out_dir: Path, folder: Path) -> str:
    """Find the rows of the copies in an output folder. Afterwards, all of them name it as `as_recorded` does, which is
    returned.

    A row can name another place: earlier versions wrote only the name of any folder, also of one far from the input
    folder, and a folder can be moved. So a copy also belongs to a row if the folder has the same name, and the file has
    the name and the content that the row tells. Otherwise nobody would delete it after its approval was withdrawn.
    """
    here = as_recorded(out_dir, folder)
    names = {row["clean_folder"] for row in rows}
    places = {name: recorded_place(name, folder) for name in names}
    same = {name for name, place in places.items() if place and _is_same_folder(place, out_dir)}
    for row in rows:
        if row["clean_folder"] in same:
            row["clean_folder"] = here
    known = {row["new_file"] for row in copies_in(here, rows)}
    alike = re.compile(rf"(.*[/\\])?{re.escape(written_path(Path(out_dir.name)))}", re.DOTALL)
    for row in rows[::-1]:  # the newest first
        name, copy, place = row["clean_folder"], out_dir / row["new_file"], places.get(row["clean_folder"])
        # A folder that is gone can have been renamed: the study goes on in it all the same
        may_be_it = alike.fullmatch(name) or place and not os.path.isdir(place)
        if row["new_file"] in known or not may_be_it or not copy.is_file():
            continue
        if digest_of(copy) != row["clean_sha256"]:
            continue
        known.add(row["new_file"])
        # Another copy may be there, or in a folder that is only away for now, as on a drive that is not connected: then
        # that one keeps its row, and a later export still tells about it
        if name != here and (not place or not os.path.isdir(place) or os.path.isfile(place / row["new_file"])):
            rows.append(row := dict(row))
        row["clean_folder"], row["state"] = here, WRITTEN
    return here


def _is_same_folder(one: Path, other: Path) -> bool:
    # Not by the spelling alone: for macOS and Windows, Clean and clean are one folder
    if written_path(one) == written_path(other):
        return True
    with contextlib.suppress(OSError, ValueError):  # one of them is not there, or is no path of this system
        return os.path.samefile(one, other)
    return False


def copies_in(here: str, rows: list[dict]) -> list[dict]:
    """The rows of the files that this tool wrote to a clean folder and that are still there. `here`: its name in the
    private table."""
    return [row for row in rows if row["clean_folder"] == here and row["state"] == WRITTEN]


def new_patient(taken: set[str], known: bool = True) -> str:
    """A random name. One computed from the patient ID could be undone by trying out all possible IDs."""
    while (name := f"{'patient' if known else 'unknown'}{secrets.randbelow(10**6):06d}") in taken:
        pass
    taken.add(name)
    return name


def new_shift() -> int:
    """Days by which the dates of one patient move. Random, for the same reason as `new_patient`."""
    return -(SHIFT[0] + secrets.randbelow(SHIFT[1] - SHIFT[0] + 1))


def is_shift(text: str) -> bool:
    return text == "" or bool(re.fullmatch(r"-[0-9]{1,5}", text)) and SHIFT[0] <= -int(text) <= SHIFT[1]


def patient_notes(files_of: list[tuple[str, str, str]]) -> list[str]:
    """Doubts about who is who. `files_of`: for each file its patient, the person's name and birth date if known, and
    who gave out the patient ID if known."""
    files, people, issuers = Counter(patient for patient, *_ in files_of), defaultdict(set), defaultdict(set)
    spellings = defaultdict(set)
    for patient, person, issuer in files_of:
        people[patient].add(person)
        issuers[patient].add(issuer)
        if known := KNOWN_ID.fullmatch(patient):
            number = "".join(re.findall(r"\d", known[2])).lstrip("0")
            spellings[known[1], number, "".join(re.findall(r"[^\W\d_]", known[2])).lower()].add(known[2])
    mixed = {
        patient
        for patient in files
        if not patient.startswith(("listed", "named"))
        and max(len(people[patient] - {""}), len(issuers[patient] - {""})) > 1
    }
    shared = sum(
        n
        for patient, n in files.items()
        if n > 1 and patient not in mixed and _names_nobody(patient, only_one=len(files) == 1)
    )
    apart = any(patient.startswith("named ") for patient in files) and any(
        patient.startswith("DICOM ") for patient in files
    )
    with_letters = {(source, number) for source, number, letters in spellings if letters}
    unsure = sum(
        len(written) > 1 or (not letters and (source, number) in with_letters)
        for (source, number, letters), written in spellings.items()
        if number
    )
    unknown = sum(not is_known(patient) for patient in files.elements())
    patients = defaultdict(set)
    for patient, person, _ in files_of:
        # With a birth date, because a name alone can be two people
        if re.fullmatch(r".*[^\W\d].* [0-9]{8}", person) and not patient.startswith("listed"):
            patients[person].add(patient)
    doubled = sum(len(each) > 1 for each in patients.values())
    table = "a patients.csv (columns file and patient) to the input folder and load it again"
    notes = []
    if shared:
        notes.append(
            f"{shared} files share a placeholder patient ID or name, such as ANONYMOUS or 000, and are treated as one "
            f"patient. If they show several patients, add {table}."
        )
    if mixed:
        notes.append(
            f"{counted(len(mixed), 'patient ID')} with different names, birth dates or institutions: files with the "
            f"same ID are treated as one patient. If they show several patients, add {table}."
        )
    if doubled:
        notes.append(
            f"{counted(doubled, 'person', 'people')} with the same name and birth date but different or missing "
            f"patient IDs: treated as separate patients. If the files show one patient, add {table}; {OTHERWISE}"
        )
    if apart:
        notes.append(
            "Some patients are identified by DICOM headers and others by file names, without a link between the two: "
            f"they are treated as different patients. If some are identical, add {table}."
        )
    if unsure:
        notes.append(
            f"{counted(unsure, 'patient number')} in different spellings, for example with and without zeros, "
            "dashes or letters: each spelling is treated as a separate patient. If they denote one patient, add "
            f"{table}; {OTHERWISE}"
        )
    if unknown:
        notes.append(
            f"{counted(unknown, 'file')} without a patient name or number: each is treated as a separate patient. "
            f"If some show the same patient, add {table}; {OTHERWISE}"
        )
    return notes


def _names_nobody(patient: str, only_one: bool) -> bool:
    known, name = KNOWN_ID.fullmatch(patient), NAME_ONLY.fullmatch(patient)
    text = (known[2] if known else name[1] if name else "").strip()
    # The number 1 for all files is more often what a scanner fills in than a patient
    return bool(NOBODY.fullmatch(text)) or only_one and bool(re.fullmatch(r"0*1", text))


def is_known(patient: str) -> bool:
    """Whether the originals say whose a file is. Otherwise its patient is called by the checksum of the file."""
    return not patient.startswith("file ")


def can_be_recognised(patient: str, alone: bool) -> bool:
    """Whether a patient, as `as_compared` gives it, is known well enough to be the same person in another input folder:
    by an ID in the header, by the table that a person made, or by a name of several words with a birth date.

    Not by the name of a file or folder: patient01 can be somebody else in every folder. `alone`: the folder holds no
    other patient. Then the ID 1 is more often what a scanner fills in.
    """
    if known := KNOWN_ID.fullmatch(patient):
        return known[1] != "named" and not _names_nobody(patient, only_one=alone and known[1] != "listed")
    if (known := NAME_ONLY.fullmatch(patient)) and BIRTH_DATE.fullmatch((known[2] or "").strip()):
        words = {*re.findall(r"[^\W\d_]+", known[1].casefold())}
        return len(words) > 1 and not any(NOBODY.fullmatch(word) or UNNAMED.fullmatch(word) for word in words)
    return False


def named_patient(path: Path, root: Path, short: bool = False) -> str:
    """The patient named in a path, or "". `short`: see `patient_in_name`."""
    patient = patient_in_name(path.relative_to(root).with_suffix("").as_posix(), short)
    return f"named {same_person(patient)}" if patient else ""


def as_compared(patient: str) -> str:
    """A patient as the private table names them, in the form in which two are compared. Only what people typed can have
    several spellings, so the patient IDs of DICOM files stay as they are."""
    kind, _, name = patient.partition(" ")
    return f"{kind} {same_person(name)}" if kind in ("listed", "named") else patient


def patient_table(root: Path) -> dict[str, str]:
    """The table patients.csv of the originals: file as `table_key` gives it -> patient, spelled as in the first row.

    A name without an ending stands there a second time with ANY_KIND, because it also speaks of a video."""
    path = next((path for path in root.iterdir() if path.name.lower() == PATIENTS_FILE), None)
    if path is None:
        return {}
    header, rows = read_rows(path)
    if not rows or not {"file", "patient"} <= set(header):
        raise DataError(
            "patients.csv requires a header row with the columns file and patient, followed by one row per file. "
            "Correct the table, or remove it from the folder."
        )
    table, spelling = {}, {}
    for row in rows:
        patient = f"listed {spelling.setdefault(same_person(row['patient']), row['patient'])}"
        if not row["file"] or not row["patient"]:
            continue
        key = table_key(row["file"])
        has_ending = file_type(Path(row["file"])) in (*IMAGE_TYPES, *VIDEO_TYPES)
        for each in (key,) if has_ending else (key, key + ANY_KIND):
            if table.setdefault(each, patient) != patient:
                raise DataError(
                    "patients.csv assigns one file to several patients. If different folders contain the same file "
                    "name, include the folder: healthy/scan_01.png."
                )
    return table


def table_notes(table: dict[str, str], paths: Iterable[Path]) -> list[str]:
    """Rows of patients.csv that do something else than expected. `paths`: all files, inside the folder."""
    found = defaultdict(set)
    for path in paths:
        found[listed_as(table, path)].add(path.parent)
    notes = []
    if unused := len({key.removesuffix(ANY_KIND) for key in table} - {key.removesuffix(ANY_KIND) for key in found}):
        notes.append(
            f"{counted(unused, 'row')} of patients.csv {'matches' if unused == 1 else 'match'} no file in this "
            "folder. Check the spelling of the file names in the table."
        )
    if several := sum(len(folders) > 1 for key, folders in found.items() if key):
        notes.append(
            f"{counted(several, 'row')} of patients.csv {'contains' if several == 1 else 'contain'} only a file name "
            "that occurs in several folders, and all these files are treated as one patient. If they show several "
            "patients, include the folder: healthy/scan_01.png."
        )
    return notes


def read_keys(path: Path) -> list[dict]:
    """The rows of the private table, if there is one."""
    if not path.exists():
        return []
    header, rows = read_rows(path)
    # Tables of earlier versions lack the last four columns
    if not set(KEY_COLUMNS[:-4]) <= set(header) or not all(
        NEW_PATIENT.fullmatch(row["patient"])
        and (_is_whole_path(name := row["clean_folder"]) or Path(name).name == name != "")
        and is_shift(row.get("date_shift_days", ""))
        # It comes after the original patient. In a line that breaks off before, that could be the start of another ID
        and re.fullmatch("[0-9a-f]{64}", row["sha256"])
        for row in rows
    ):
        raise DataError(
            f"{KEY_FILE} was modified and cannot be used. Restore it, or move its folder to a safe place; "
            "the patients then receive new names."
        )
    return rows


def write_patients(out_dir: Path, copies: list[dict], others: dict[str, str]) -> None:
    """Write patients.csv for the clean folder. `copies`: see `copies_in`. `others`: files that the private table does
    not know."""
    patient_of = others | {row["new_file"]: row["patient"] for row in copies}
    # Sorted by the new name: the order of the originals would say more than it should
    write_table(
        out_dir / PATIENTS_FILE,
        ("file", "patient"),
        [{"file": name, "patient": patient_of[name]} for name in sorted(patient_of)],
    )


def uid_key(keys_dir: Path) -> bytes:
    """The secret from which the UIDs of new DICOM files are made. Drawn once, and kept in the private folder.

    With it, a later export gives a picture the same UIDs again. Without it, a guessed UID cannot be checked against the
    new files.
    """
    path = keys_dir / UID_KEY_FILE
    if not path.exists():
        with whole_or_nothing(path) as file:
            file.write(f"{UID_KEY_TEXT}\n{secrets.token_hex(32)}\n")
    try:
        key = bytes.fromhex(path.read_text(encoding="ascii").split()[-1])
    except (IndexError, ValueError):
        key = b""
    if len(key) != 32:
        raise DataError(
            f"{UID_KEY_FILE} in the private folder is damaged. Restore a backup copy, or delete the file: the "
            "new DICOM files then receive different UIDs than before."
        )
    return key


def uid_keys(keys_dir: Path, more: Mapping[str, bytes] | None = None) -> dict[str, bytes]:
    """The keys of those patients whose UIDs are not made with `uid_key`, by their new names: they came from an earlier
    session, whose key they keep. Otherwise, the two halves of one exam would not belong together. `more`: to be added.
    """
    path, own = keys_dir / UID_KEY_FILE, uid_key(keys_dir)
    before = {line[1]: line[2] for line in UID_KEY_OF.finditer(path.read_text(encoding="ascii"))}
    now = before | {name: key.hex() for name, key in (more or {}).items() if key != own}
    if now != before:
        with whole_or_nothing(path) as file:  # the own key stays the last word, where earlier versions look for it
            file.write("\n".join([UID_KEY_TEXT, *map(" ".join, now.items()), own.hex(), ""]))
    return {name: bytes.fromhex(key) for name, key in now.items()}
