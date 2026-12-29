"""The folders inside the output folder: which there are, and what they are called.

A folder of scans is often named after a patient. So each one gets a number, and a subfolder has the name of its folder
in front of its own number: folder_01/folder_01_02. The private table of the folders keeps these numbers the same.
"""

from __future__ import annotations

import re
import secrets
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from itertools import count
from pathlib import Path, PurePosixPath

from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.names import folded, is_harmless
from ultrasound_deidentification.tables import read_rows, write_table
from ultrasound_deidentification.who_is_who import written_path

# The same folders with new names, the same folders and files with their own names, one for each patient with the new
# name of the patient, or no folders
RENAMED, ORIGINAL, BY_PATIENT, ONE_FOLDER = LAYOUTS = ("renamed", "original", "by patient", "one folder")
MARK = "MAY_CONTAIN_PHI"  # in the name of an output folder with the original names
FOLDERS_FILE = "PRIVATE_folder_names.csv"  # in the private folder
COLUMNS = ("original_folder", "new_folder", "number")
RESERVED = re.compile(r"(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(COM|LPT)[0-9¹²³]) *(\.|$)", re.IGNORECASE)  # on Windows
LONGEST = 240  # bytes of a name that stays
SHOWN = 8  # subfolders of one folder that the front page lists


def folder_of(inside: Path) -> str:
    """The folder of a file, from its path inside the input folder. "" if it lies in none."""
    return written_path(inside.parent.as_posix()) if inside.parent.parts else ""


def with_original_name(inside: Path) -> str:
    """The same, as the output folder gets it, see `usable`."""
    return "/".join(usable(part) or "_" for part in inside.parent.parts)


def usable(name: str) -> str:
    """An original name of a folder or a file, without its ending, as every system and table can hold it. "" if nothing
    is left of it.

    A name in an old encoding has bytes that no table can hold. Windows knows no <>:"|?* and backslashes in names, no
    dots and spaces at their end, and no file CON or COM1, whatever its ending. A table such as patients.csv takes a
    cell that begins with =, +, - or @ for a formula, and without these, a name must not begin with a dot, which hides
    it. A name has room for 255 bytes, with its ending.
    """
    name = re.sub(r'[\ud800-\udfff\0-\x1f<>:"|?*\\]', "_", name).lstrip(" =+-@.")
    name = name.encode()[:LONGEST].decode(errors="ignore").rstrip(" .")
    return f"_{name}" if RESERVED.match(name) else name


def as_on_disk(name: str) -> str:
    """The form in which two names are compared that must not become one file. Windows, macOS and Google Drive take
    A.dcm and a.dcm for one, and macOS also the two ways to store an accent. Rather too much alike than too little."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).upper().casefold())


def number_folders(folders: Iterable[str], before: Mapping[str, int], there: Collection[str] = ()) -> dict[str, int]:
    """The number of each folder, and of all folders around them, among those beside it. `before`: numbers that stay.
    `there`: new names of folders that other input folders have in the output folder. New numbers come after theirs, or
    folder_01 would hold the scans of two input folders.

    New numbers are drawn, because the order of the original names would say something about them.
    """
    beside, taken, theirs = defaultdict(set), defaultdict(set), _numbers_in(there)
    for folder in {*folders} - {""}:
        for each in (PurePosixPath(folder), *PurePosixPath(folder).parents[:-1]):
            beside[_around(str(each))].add(str(each))
    for folder, number in before.items():
        taken[_around(folder)].add(number)
    numbers = {}
    for around, inside in beside.items():
        # A folder that keeps its name must not meet a new name
        names = {folded(PurePosixPath(folder).name) for folder in inside}
        new = sorted(inside - before.keys())
        secrets.SystemRandom().shuffle(new)
        free = (
            number
            for number in count(1 + max(theirs[folded(around)], default=0))
            if number not in taken[around]
            and not 1900 <= number < 2100  # it would look like a year of birth
            and not {folded(_new_name(PurePosixPath(around).name, number)), _new_name("", number)} & names
        )
        numbers |= {folder: before[folder] for folder in inside & before.keys()} | dict(zip(new, free))
    return numbers


def without_taken(numbers: Mapping[str, int], there: Collection[str], mine: Collection[str] = ()) -> dict[str, int]:
    """The numbers that folders can keep in an output folder where other input folders have the folders `there`. `mine`:
    those that this input folder has there already. They stay, whatever else is in them by now."""
    theirs, ours = _numbers_in(there), _numbers_in(mine)
    return {
        folder: number
        for folder, number in numbers.items()
        if number not in theirs[at := folded(_around(folder))] or number in ours[at]
    }


def _numbers_in(new: Iterable[str]) -> dict[str, set[int]]:
    """The numbers in the new names of folders, by the `folded` path of the folder around them.

    An original folder is compared with the one of the same path. This is right at the top, and for a folder that keeps
    its name, as healthy can in the output of every input folder. Any other gets a new name, and nobody else's is in it.
    """
    numbers = defaultdict(set)
    for folder in new:
        around = _around(folder)
        if match := re.fullmatch(rf"{re.escape(_numbered(around))}([0-9]{{2,6}})", PurePosixPath(folder).name):
            numbers[folded(around)].add(int(match[1]))
    return numbers


def folders_of(files: Iterable[str]) -> set[str]:
    """All folders on the way to these files of an output folder."""
    return {str(folder) for file in {*files} for folder in [*PurePosixPath(file).parents][:-1]}


def with_earlier(drawn: Mapping[str, int], earlier: Mapping[str, int]) -> dict[str, int]:
    """Numbers that were drawn in this session together with those of the table, which come first: another session may
    have given the same number to another folder in the meantime."""
    taken = {(_around(folder), number) for folder, number in earlier.items()}
    return {folder: n for folder, n in drawn.items() if (_around(folder), n) not in taken} | {**earlier}


def new_folders(numbers: Mapping[str, int], keep: Mapping[str, str]) -> dict[str, str]:
    """The new path of each folder. `keep`: names that stay, by their `folded` form.

    Two folders never get the same: Windows takes Left and left for one, so only the first of them keeps its name.
    """
    new, beside = {"": ""}, defaultdict(list)
    for folder in sorted(numbers, key=numbers.get):
        beside[_around(folder)].append(folder)
    for around in sorted(beside, key=lambda folder: (folder != "", folder.count("/"))):
        numbered = {each: _new_name(PurePosixPath(new[around]).name, numbers[each]) for each in beside[around]}
        used = {folded(name) for name in numbered.values()}
        for each, name in numbered.items():
            kept = keep.get(folded(PurePosixPath(each).name))
            if kept and folded(kept) not in used:
                used.add(folded(name := kept))
            new[each] = f"{new[around]}/{name}".lstrip("/")
    return new


def read_numbers(private: Path) -> dict[str, int]:
    """The numbers of earlier exports, from the table in the private folder."""
    path = private / FOLDERS_FILE
    if not path.exists():
        return {}
    header, rows = read_rows(path)
    if not set(COLUMNS) <= set(header) or not all(re.fullmatch("[0-9]{1,6}", row["number"]) for row in rows):
        raise DataError(
            f"{FOLDERS_FILE} was modified and cannot be used. Restore it, or move it to a safe place; the folders then "
            "receive new names."
        )
    return {_unmarked(row["original_folder"]): int(row["number"]) for row in rows}


def write_folders(private: Path, numbers: Mapping[str, int], new: Mapping[str, str]) -> None:
    """Record which folder became which."""
    rows = [
        {"original_folder": _marked(folder), "new_folder": new[folder], "number": number}
        for folder, number in numbers.items()
    ]
    write_table(private / FOLDERS_FILE, COLUMNS, sorted(rows, key=lambda row: row["new_folder"]))


def _marked(folder: str) -> str:
    # Tables are read without spaces at the ends of a cell, but the name of a folder can have some: "./Smith /"
    return folder if folder == folder.strip() else f"./{folder}/"


def _unmarked(folder: str) -> str:
    return folder[2:-1] if folder.startswith("./") else folder


def rows_to_show(numbers: Mapping[str, int], keep: Collection[str]) -> list[dict]:
    """The folders for the table of the front page, each followed by its subfolders, in the order of the new numbers.

    `may_stay`: its name says nothing about a patient, or is one of `keep`. `more`: folders that the table leaves out.
    """
    inside = defaultdict(list)
    for folder in sorted(numbers, key=numbers.get):
        inside[_around(folder)].append(folder)

    def below(around: str, level: int) -> Iterable[dict]:
        seen, hidden = set(), 0
        for n, folder in enumerate(inside[around]):
            name = PurePosixPath(folder).name
            may_stay = is_harmless(name) or folded(name) in keep
            if n >= SHOWN and (not may_stay or folded(name) in seen):
                hidden += 1
                continue
            seen.add(folded(name))
            yield {"name": name, "level": level, "number": numbers[folder], "may_stay": may_stay}
            yield from below(folder, level + 1)
        if hidden:
            yield {"more": hidden, "level": level}

    return list(below("", 0))


def _around(folder: str) -> str:
    return folder.rpartition("/")[0]


def _new_name(around: str, number: int) -> str:
    return f"{_numbered(around)}{number:02d}"


def _numbered(around: str) -> str:
    # What stands before the number, in a folder with this name or path
    return f"{PurePosixPath(around).name or 'folder'}_"
