"""Writes the de-identified copies of the approved files, and keeps their folder consistent with the private table.

This also holds after an interruption, such as a full disk or a power failure: no copy remains whose approval was
withdrawn, no other copy is lost, and every file in the folder can be traced back with the private table.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING

import cv2
import numpy as np
from pydicom.dataset import Dataset

from ultrasound_deidentification import __version__, known_patients
from ultrasound_deidentification._slicer.dicom_header import (
    LOSSLESS,
    OPTIONS,
    Copy,
    clean_header,
    count_anew,
    write_clean_dicom,
)
from ultrasound_deidentification.files import AT_ONCE, CUT_OFF, DEFAULT_FPS, DataError, file_stem, read_pixels
from ultrasound_deidentification.geometry import FANS_FILE, read_fans, write_fans
from ultrasound_deidentification.item import APPROVED, SKIPPED, TO_REVIEW, Item
from ultrasound_deidentification.known_patients import NOT_FOUND, Study, files_of_patients, remember
from ultrasound_deidentification.labels import LABELS_FILE, read_labels, write_labels
from ultrasound_deidentification.names import NEW_FILE, label, new_ending, shown_name
from ultrasound_deidentification.originals import (
    WORKERS,
    FileProblem,
    Finding,
    header_of,
    list_files,
    quiet,
    reason,
    room_if_big,
    stamp,
    unchanged,
)
from ultrasound_deidentification.output_folders import (
    BY_PATIENT,
    FOLDERS_FILE,
    LAYOUTS,
    MARK,
    ORIGINAL,
    RENAMED,
    as_on_disk,
    folder_of,
    folders_of,
    new_folders,
    number_folders,
    read_numbers,
    usable,
    with_earlier,
    with_original_name,
    without_taken,
    write_folders,
)
from ultrasound_deidentification.privacy_check import field_report, removed_fields
from ultrasound_deidentification.regions import REGIONS_FILE, read_regions, write_regions
from ultrasound_deidentification.tables import facts_of, locked, move, read_rows, take_lock, write_table
from ultrasound_deidentification.who_is_who import (
    KEY_COLUMNS,
    KEY_FILE,
    PATIENTS_FILE,
    PRIVATE_FOLDER,
    REPORT_FILE,
    UID_KEY_FILE,
    WRITTEN,
    as_compared,
    as_recorded,
    can_be_recognised,
    claim_copies,
    copies_in,
    counted,
    delete_copies,
    digest_of,
    is_known,
    look_at_copies,
    new_patient,
    new_shift,
    read_keys,
    recorded_place,
    uid_key,
    uid_keys,
    write_patients,
    written_path,
)

if TYPE_CHECKING:
    from ultrasound_deidentification.session import Session

CLEAN_FOLDER = "clean_files"
# New files, until all of them are written and listed in the private table
UNFINISHED = ".ultrasound_deidentification_unfinished"
OUTPUT_LOCK = f"{UNFINISHED}.lock"  # in the output folder during an export, and removed at its end
LOCK_FILE = "PRIVATE_export.lock"  # it may stay there: only the lock on it counts, and that ends with the program
FULL = {errno.ENOSPC, errno.EDQUOT}  # no space on the disk, or none left for this user
DISK_IS_FULL = (
    "The disk is full, so no new file was written. Earlier de-identified files remain, except those withdrawn or "
    "changed since. Free disk space, and repeat this step."
)
# How far a copy with JPEG images can differ from black where nothing was retained. Content stays inside its blocks of 8
# pixels. Its color also spreads over the blocks of SHARED rows and columns that have it in common, and CLOSE pixels
# further when it is enlarged again; without brightness, no color gives a gray above 79.
BLOCK, CLOSE = 8, 3
SHARED = {".dcm": (8, 16), ".avi": (16, 16)}
BLACK, ONLY_COLOUR = 8, 80  # the brightest gray far from everything retained, and in a block without retained pixels
NOTHING_APPROVED = "No file is approved yet, so nothing was written. Review the files first."
NO_RATE = f"The file does not specify a frame rate. A rate of {DEFAULT_FPS:g} frames per second is assumed."


@dataclass(repr=False)
class Summary:
    """What an export did. Print it: it contains no identifiers and no name of a folder that the user chose."""

    exported: int
    not_reviewed: int
    skipped: int
    failed: list[Finding]
    problems: list[Finding]  # files without a review, because they cannot be opened
    patients: int
    out_dir: Path = field(repr=False)
    key_file: Path = field(repr=False)
    notes: list[str]
    source: Path = field(repr=False)
    fields: str = ""  # what the clean files hold, read back from them
    kept: int = 0  # of the exported: how many were in the folder already, just as they would be written now
    continued: int = 0  # of the patients: how many have copies from another input folder there as well
    study: str = ""  # the same in words, if there is any other input folder

    def __str__(self) -> str:
        beside = self.out_dir.parent == self.source.parent
        where = f"{_folder_name(self.out_dir)}, next to the input folder" if beside else "the output folder"
        inside = self.key_file.parent.parent == self.source
        table = f"{self.key_file.parent.name}, inside the input folder" if inside else "the private folder"
        lines = [
            (
                f"{counted(self.exported, 'approved file')} of {counted(self.patients, 'patient')} "
                f"{'was' if self.exported == 1 else 'were'} written to {where}."
                + f" Of these, {self.kept} had not changed since the last time and were kept."
                * bool(self.kept)
            ),
            *([self.study] if self.study else []),
            (
                f"NOT written: {counted(self.skipped, 'skipped file')}, {counted(self.not_reviewed, 'file')} not yet "
                f"reviewed, and {counted(len(self.problems), 'file')} that cannot be processed"
                + (":" if self.problems else ".")
            ),
            *(f"  {each}" for each in self.problems),
        ]
        if self.failed:
            lines += [
                f"{counted(len(self.failed), 'approved file')} could not be written:",
                *(f"  {each}" for each in self.failed),
            ]
        lines += [
            *self.notes,
            "",
            f"KEEP PRIVATE: {self.key_file.name} in {table}.",
            (
                "This linkage table maps the new names to the original files and patients. Anyone with access to it "
                "can re-identify the patients. Never share it, upload it or store it next to the new files."
            ),
            "",
            "Automatic detection can miss identifiers. Inspect the new files again before sharing them.",
        ]
        return "\n".join(lines)

    __repr__ = __str__


def export(
    session: Session,
    out_dir: str | Path | None,
    keys_dir: str | Path | None,
    folders: str,
    progress: Callable[[int, int], None] | None,
    options: frozenset[str],
) -> Summary:
    """See `Session.export`."""
    if unknown := options - {*OPTIONS, LOSSLESS}:
        raise DataError(f"Unknown field: {', '.join(sorted(unknown))}. Choose from: {', '.join((*OPTIONS, LOSSLESS))}.")
    if folders not in LAYOUTS:
        raise DataError(f"Unknown kind of folders. Choose from: {', '.join(LAYOUTS)}.")
    if not session.folder.is_dir():
        raise DataError(
            "The folder with the original files no longer exists. If it was moved or renamed, choose it again."
        )
    keys_dir = Path(keys_dir or session.folder / PRIVATE_FOLDER).resolve()
    if out_dir:
        _check_folders(session.folder, Path(out_dir).resolve(), keys_dir, folders)
    session.make_private(keys_dir)
    with _only_export(keys_dir):
        try:
            return _export(session, out_dir, keys_dir, folders, progress, options)
        except OSError as error:
            if error.errno in FULL:
                raise DataError(DISK_IS_FULL) from None
            raise


def _export(
    session: Session,
    out_dir: str | Path | None,
    keys_dir: Path,
    folders: str,
    progress: Callable[[int, int], None] | None,
    options: frozenset[str],
) -> Summary:
    session.read_decisions()  # a file that was withdrawn in another tab must not be written again
    withdrawn = _check_approvals(session)
    key_file = keys_dir / KEY_FILE
    rows = read_keys(key_file)
    out_dir = Path(out_dir).resolve() if out_dir else usual_folder(session.folder, rows, folders)
    _check_folders(session.folder, out_dir, keys_dir, folders)
    approved = [item for item in session.items if item.status == APPROVED]
    if not out_dir.is_dir() and not approved and not copies_in(claim_copies(rows, out_dir, session.folder), rows):
        raise DataError(NOTHING_APPROVED)  # before the folder is made
    session.forget_frames()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Alone already while looking at what is there: it could be the unfinished work of another export
    with _alone_in(out_dir):
        if (table := out_dir / PATIENTS_FILE).exists() and set(read_rows(table)[0]) - {"file", "patient", ""}:
            raise DataError(
                f"{PATIENTS_FILE} in the output folder has columns other than file and patient. This step rewrites the "
                "table, and they would be lost. Move the table to another folder first, then repeat this step."
            )
        if not copies_in(claim_copies(rows, out_dir, session.folder), rows) and not approved:
            raise DataError(NOTHING_APPROVED)
        summary = _replace_copies(session, approved, rows, out_dir, keys_dir, folders, progress, options)
    if withdrawn:
        summary.notes.append(
            f"WARNING: the approval of {counted(withdrawn, 'file')} was withdrawn, and no copy was written: the text "
            "detection failed, the retained region is empty, or more text would be retained than was displayed. Review "
            "again, or skip."
        )
    return summary


def _check_approvals(session: Session) -> int:
    """Withdraw approvals that are not valid. The session does so itself with every change; this is for the case that it
    has missed one. Returns their number."""
    with session.lock:
        approved = [item for item in session.items if item.status == APPROVED]
        for item in approved:
            session._check_approval(item)
        return sum(item.status != APPROVED for item in approved)


def _replace_copies(
    session: Session,
    approved: list[Item],
    rows: list[dict],
    out_dir: Path,
    keys_dir: Path,
    folders: str,
    progress: Callable[[int, int], None] | None,
    options: frozenset[str],
) -> Summary:
    key_file, here = keys_dir / KEY_FILE, as_recorded(out_dir, session.folder)
    earlier = copies_in(here, rows)
    secret = uid_key(keys_dir)
    # Both tables first, as they are: if Excel has them open, they cannot be replaced, and then nothing may change
    write_table(key_file, KEY_COLUMNS, rows)
    study = Study(others := _listed_by_others(out_dir, here, rows))
    write_patients(out_dir, earlier, others)
    try:
        (out_dir / REPORT_FILE).unlink(missing_ok=True)  # after a crash, an old report would describe other files
    except PermissionError as error:
        raise DataError(f"{REPORT_FILE} is open in another program. Close it there and repeat this step.") from error

    # Also of the copies whose original is gone: or the tables would speak of one that is no longer there, or not ours
    intact, changed, missing = look_at_copies(earlier, out_dir)
    intact, orphans = _with_withdrawn(session.items, intact)
    replaceable = {row["new_file"] for row in intact}
    mine = folders_of(row["new_file"] for row in earlier)
    numbers, new_folder = _new_folders(session, keys_dir, folders_of(others), mine) if folders == RENAMED else ({}, {})
    who = _choose_names(session, approved, rows, out_dir, folders, new_folder, study, replaceable)
    keys = uid_keys(keys_dir, who.keys)

    if numbers:  # before any copy is touched: it cannot be written while Excel has it open
        write_folders(keys_dir, numbers, new_folder)

    # Earlier copies that will look different go before anything is written: whatever happens next, none stays that
    # a person has withdrawn. The others stay until all new ones are there, so that a full disk costs nothing.
    as_before, renamed, outdated = _compared_with_now(intact, approved, options)
    delete_copies(outdated, out_dir)
    write_table(key_file, KEY_COLUMNS, rows)
    write_patients(out_dir, copies_in(here, rows), others)
    _remove_leftovers(out_dir, keys_dir)
    staging = out_dir / f"{UNFINISHED}_{secrets.token_hex(4)}"
    try:
        there = {row["new_file"]: row for row in as_before if row.get("written_as")}
        written, failed, unclear, refused, removed = _write_all(
            approved,
            out_dir,
            staging,
            progress,
            _dicom_copies(session, approved, secret, keys, options),
            options,
            there,
            session._copied,
        )
        kept = {item.new_file for item, copy, _ in written if copy is None}
        new = {
            item.new_file: _row(
                item,
                digest_of(copy) if copy else there[item.new_file]["clean_sha256"],
                here,
                options,
                session.shifts,
                written_as,
            )
            for item, copy, written_as in written
        }
        failed_as = {_approved_as(item, options) for item in approved if item.new_file not in new}
        replaced = [row for row in renamed if row["approved_as"] not in failed_as]
        as_before += [row for row in renamed if row["approved_as"] in failed_as]
        outdated += replaced
        as_now = rows
        try:
            anew = new.keys() - kept
            again = [row for row in as_before if row["new_file"] in anew]
            with _set_aside(again + replaced, out_dir, staging):
                # The private table before the files move: after a crash, every file in the clean folder can be traced
                # back and is known to be ours
                rows = [row for row in rows if row["new_file"] not in new or row["clean_folder"] != here]
                rows += [new[name] for name in sorted(new)]
                write_table(key_file, KEY_COLUMNS, rows)
                _give_names([(item, copy) for item, copy, _ in written if copy], out_dir)
        except BaseException:
            with contextlib.suppress(DataError, OSError):  # it must not speak of files that are not there
                write_table(key_file, KEY_COLUMNS, as_now)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    # The new copies are in the folder by now, so an error here must not say that nothing was written
    items, fields, unfinished = [item for item, *_ in written], "", []
    with _unless_it_fails(PATIENTS_FILE, unfinished):
        write_patients(out_dir, copies_in(here, rows), others)
    # Before the other tables, which take ten seconds with 20,000 files: if the program ended in that time, the same
    # people would get second names in the next input folder
    are_known = remember(session, rows, secret, keys)
    with _unless_it_fails(FANS_FILE, unfinished):
        _write_fans(out_dir, items)
    with _unless_it_fails(REGIONS_FILE, unfinished):
        _write_regions(out_dir, items)
    notes = [*session.notes, *_export_notes(items, unclear, folders)]
    with _unless_it_fails(LABELS_FILE, unfinished):
        notes += _write_labels(session, out_dir, items)
    with _unless_it_fails(REPORT_FILE, unfinished):
        fields = field_report(out_dir, removed)

    if unfinished:
        notes.insert(
            0,
            f"CAUTION: the files were written, but not {' and '.join(unfinished)}. If the disk is full, free some "
            "space; if a table is open in Excel, close it. Then save again.",
        )
    if not are_known:
        notes.append(
            "The new names of the patients could not be saved for later sessions. If the scans of a patient come in "
            "another input folder, they receive another new name. To avoid that, open this input folder again before, "
            "until all its files are loaded."
        )
    if session.unsaved:
        notes.append(
            "The review decisions could not be saved in the private folder. They are lost when this session ends."
        )
    if refused:
        notes.append(
            f"{counted(refused, 'DICOM file')}: scanner manufacturer or model omitted, because the value "
            "resembles a name, a date or a number."
        )
    notes += _notes_on_the_study(items, study, who)
    notes += _notes_on_the_folder(
        out_dir,
        copies_in(here, rows),
        others,
        new,
        outdated,
        as_before,
        changed,
        missing,
        orphans,
        _taken_places(session.items, outdated),
    )
    elsewhere = [row for row in rows if row["clean_folder"] != here and row["state"] == WRITTEN]
    # As in the output folder: of two files with the same content, one that is approved is enough
    if withdrawn := _split(approved, _with_withdrawn(session.items, elsewhere)[0])[1]:
        notes.append(
            f"CAUTION: another output folder, used earlier, received {counted(len(withdrawn), 'copy', 'copies')} of "
            "files that are not approved any more. If they are still there, delete them, or save to that folder again."
        )
    states = Counter(item.status for item in session.items)
    return Summary(
        len(written),
        states[TO_REVIEW],
        states[SKIPPED],
        failed,
        list(session.problems),
        len(patients := {item.patient for item in items}),
        out_dir,
        key_file,
        notes,
        session.folder,
        fields,
        len(kept),
        len(patients & study.names),
        _about_the_study(len(patients & study.names), study),
    )


@contextlib.contextmanager
def _unless_it_fails(table: str, unfinished: list[str]) -> Iterator[None]:
    try:
        yield
    except (DataError, OSError):
        unfinished.append(table)


def _notes_on_the_folder(
    out_dir: Path,
    copies: list[dict],
    others: dict[str, str],
    new: dict[str, dict],
    outdated: list[dict],
    as_before: list[dict],
    changed: list[str],
    missing: list[str],
    orphans: list[dict],
    taken: int,
) -> list[str]:
    """What became of the copies of earlier exports, and what else is in the clean folder."""
    notes = []
    if n := len({row["new_file"] for row in outdated} - new.keys()):
        notes.append(
            f"{counted(n, 'file')} of an earlier export {'was' if n == 1 else 'were'} removed from the output "
            "folder, because the original is no longer approved or its copy has a new name."
        )
    if taken:
        notes.append(
            f"CAUTION: of these, {taken} {'was' if taken == 1 else 'were'} the copy of a file whose place in the input "
            "folder was taken by another one with the same name. If it was another visit, put its scans into an input "
            "folder of its own, and save that one to the same output folder."
        )
    if n := len({row["new_file"] for row in as_before} - new.keys()):
        notes.append(
            f"{counted(n, 'de-identified file')} of an earlier export {'was' if n == 1 else 'were'} retained, because "
            "the original could not be read this time."
        )
    if changed:
        notes.append(
            f"WARNING: {counted(len(changed), 'file')} in the output folder changed after export. This program "
            f"does not delete files modified by others. Inspect them, and delete them manually if required: "
            f"{_some(changed)}."
        )
    if missing:
        notes.append(
            f"{counted(len(missing), 'earlier copy', 'earlier copies')} {'was' if len(missing) == 1 else 'were'} "
            f"not found in {_folder_name(out_dir)}. If that folder was moved, delete them there manually: "
            f"{_some(missing)}."
        )
    if n := len(orphans):
        notes.append(
            f"{counted(n, 'file')} of an earlier export {'belongs' if n == 1 else 'belong'} to an original "
            "that is no longer in the input folder, or can no longer be opened. The de-identified copy was retained: "
            f"{_some(row['new_file'] for row in orphans)}."
        )
    ours = {
        PATIENTS_FILE,
        REPORT_FILE,
        FANS_FILE,
        REGIONS_FILE,
        LABELS_FILE,
        OUTPUT_LOCK,
        *others,
        *(row["new_file"] for row in copies),
    }
    if other := [
        path.relative_to(out_dir).as_posix()
        for path in list_files(out_dir)
        if path.relative_to(out_dir).as_posix() not in ours
    ]:
        were = "was" if len(other) == 1 else "were"
        notes.append(
            f"WARNING: {counted(len(other), 'other file')} in the output folder {were} not written by this program "
            f"and not checked: {_some(other)}."
        )
    return notes


def _about_the_study(continued: int, study: Study) -> str:
    """How many patients of an earlier session came again. Also if there is none: it can be the wrong output folder."""
    if not study.others:
        return ""
    if continued:
        one = continued == 1
        return (
            f"{counted(continued, 'patient')} {'was' if one else 'were'} there already, from another input folder, and "
            f"{'keeps the new name' if one else 'keep their new names'}: all visits stay together."
        )
    lost = "" if study.names == study.recorded else f", or from before {PRIVATE_FOLDER} was removed"
    return (
        f"The output folder also holds {counted(len(study.others), 'copy', 'copies')} of "
        f"{counted(len(study.names), 'patient')} from other input folders{lost}. None of them was recognized in this "
        "one."
    )


def _notes_on_the_study(written: list[Item], study: Study, who: Names) -> list[str]:
    """Whom of the patients from other input folders this program could not recognize, or not tell apart."""
    notes, patients = [], {as_compared(item._patient) for item in written}
    table = "a patients.csv (columns file and patient)"
    if n := len(who.replaced & patients):
        notes.append(
            f"CAUTION: {counted(n, 'patient ID')} had another birth date, name or issuer in an earlier session from "
            "this input folder. Within one input folder, the same ID is one patient, so both have the same new name. "
            "If they are two, copy the scans of one of them into an input folder of its own, skip them in this one, "
            "and save both again."
        )
    if not study.others:
        return notes
    if n := len(study.unrecorded - {item.patient for item in written}):
        why = (
            f"they were saved on another computer, by an earlier version, or before {PRIVATE_FOLDER} was removed, or "
            "their original files are gone"
            if study.known.problem in ("", NOT_FOUND)
            else "the file in which it keeps the patients of earlier sessions is damaged or cannot be read"
        )
        notes.append(
            f"This computer does not know {counted(n, 'patient')} from other input folders: {why}. If one of them came "
            "again, this person has two new names now. Before you save the next input folder there, open the earlier "
            "ones here until all their files are loaded."
        )
    if n := len(who.doubled & patients):
        notes.append(
            f"{counted(n, 'patient')} {'has' if n == 1 else 'have'} two new names in the output folder, with different "
            "shifts of the dates: one from this input folder and one from another. Each input folder keeps the names "
            "with which it was saved first."
        )
    if n := len(alike := who.mistakable & patients):
        # Not a table for both folders: a birth date tells the patients of a table apart as well
        rows = ", with their rows of patients.csv," * any(each.startswith("listed") for each in alike)
        notes.append(
            f"{counted(n, 'patient')} {'has' if n == 1 else 'have'} the same ID as a patient from another input "
            "folder, but another birth date, name or issuer of the ID: treated as different patients. If they are one, "
            f"copy the scans of the patient{rows} into one of the two input folders, where the same ID is one patient. "
            "Skip them in the other one, and save both again."
        )
    if n := len((who.alike - who.doubled - who.mistakable) & patients):
        notes.append(
            f"{counted(n, 'patient')} {'seems' if n == 1 else 'seem'} to be in the output folder already, from another "
            "input folder: with the same name and birth date but another or no patient ID, or with the same ID in "
            f"another spelling. Treated as different patients. If they are one, add {table} with the same patient name "
            "to both input folders, and save both again."
        )
    if n := len(who.renamed & patients):
        notes.append(
            f"CAUTION: {counted(n, 'patient')} {'keeps' if n == 1 else 'keep'} the new name from another input folder "
            "because of the same ID and birth date, although the name in the header is another one. If they are two "
            f"people, add {table} with two names to both input folders, and save both again."
        )
    if n := len(who.without_id & patients):
        notes.append(
            f"{counted(n, 'patient')} without a patient ID could not be compared with those from other input folders. "
            f"If one of them came again, add {table} with the same patient name to both input folders, and save both "
            "again."
        )
    if n := sum(study.holds(item._digest) for item in written):
        notes.append(
            f"{counted(n, 'file')} {'is' if n == 1 else 'are'} the same as in another input folder, so the output "
            "folder holds two copies."
        )
    return notes


def usual_folder(folder: Path, rows: list[dict] | None = None, folders: str = RENAMED) -> Path:
    """Where the clean copies of a folder go unless another place is chosen: to the earlier ones, or into a new folder.
    `rows`: of its private table. `folders`: see `Session.export`. Copies with original names never go to others."""
    parent, rows = folder.parent, read_keys(folder / PRIVATE_FOLDER / KEY_FILE) if rows is None else rows
    for name in dict.fromkeys(row["clean_folder"] for row in reversed(rows)):
        # Not on a drive that is not connected now: its folder would be made anew on this disk
        place = recorded_place(name, folder)
        if place and os.path.isdir(place.parent) and (MARK in place.name) == (folders == ORIGINAL):
            return place
    # Never the folder of other originals with the same parent: patient01 there is another person
    marked = CLEAN_FOLDER + f"_{MARK}" * (folders == ORIGINAL)
    names = (f"{marked}{f'_{n}' * (n > 1)}" for n in count(1))
    return next(parent / name for name in names if _is_free(parent / name))


def _is_free(place: Path) -> bool:
    """Whether the copies of a folder that never had any can go there: nothing is there, or only what an export leaves
    that was cut off before a copy got its name. The next export into the folder removes that, and only that one."""
    if not place.is_dir():
        return not place.exists()
    for path in place.iterdir():
        if path.name.startswith(UNFINISHED) or re.fullmatch(rf"{PATIENTS_FILE}\.[0-9a-f]{{8}}\.tmp", path.name):
            continue
        try:  # the table of an export that wrote no copy has no rows
            if path.name != PATIENTS_FILE or read_rows(path)[1]:
                return False
        except (DataError, OSError):
            return False
    return True


def copies_there(folder: Path, out_dir: Path | None, folders: str) -> list[dict]:
    """The rows of the copies of an input folder that are in its output folder now. No row if the table cannot be read:
    the next export says why. `out_dir`, `folders`: see `Session.export`."""
    with contextlib.suppress(DataError, OSError):
        rows = read_keys(folder / PRIVATE_FOLDER / KEY_FILE)
        out_dir = Path(out_dir).resolve() if out_dir else usual_folder(folder, rows, folders)
        return [row for row in copies_in(as_recorded(out_dir, folder), rows) if (out_dir / row["new_file"]).is_file()]
    return []


def withdrawn_copies(session: Session, out_dir: Path | None, folders: str = RENAMED) -> int:
    """How many copies of earlier exports the next one only takes away, because their file is not approved any more."""
    rows = read_keys(session.folder / PRIVATE_FOLDER / KEY_FILE)
    out_dir = Path(out_dir).resolve() if out_dir else usual_folder(session.folder, rows, folders)
    mine, _ = _with_withdrawn(session.items, copies_in(claim_copies(rows, out_dir, session.folder), rows))
    _, withdrawn = _split([item for item in session.items if item.status == APPROVED], mine)
    return sum((out_dir / row["new_file"]).is_file() for row in withdrawn)


def check_new_folder(folder: Path, out_dir: Path, folders: str = RENAMED) -> None:
    """Raises DataError if the clean copies of a folder should not go there. To report it before the review of all
    the files."""
    _check_folders(folder, out_dir, folder / PRIVATE_FOLDER, folders)


def _check_folders(folder: Path, out_dir: Path, keys_dir: Path, folders: str) -> None:
    if folders == ORIGINAL and MARK not in out_dir.name:
        raise DataError(
            f"Original names of folders and files may identify patients. The name of the output folder has to contain "
            f"{MARK}, so that everyone who receives it knows."
        )
    try:
        str(out_dir).encode()
    except UnicodeEncodeError:
        raise DataError(  # OpenCV would end the whole program at the first video
            "The path of the output folder contains characters in an old encoding, which videos cannot be written to. "
            "Choose another output folder."
        ) from None
    if _is_inside(out_dir, folder) or _is_inside(folder, out_dir):
        raise DataError(
            "The new files must be kept apart from the originals. Choose an output folder that is neither inside the "
            "input folder nor contains it."
        )
    if _is_inside(keys_dir, out_dir) or _is_inside(out_dir, keys_dir):
        raise DataError(
            "The private linkage table and the new files require separate folders, neither inside the other, because "
            "the table allows re-identification of the patients."
        )


def _is_inside(path: Path, folder: Path) -> bool:
    """Whether a path is the folder or lies in it, also if it is not there yet. The paths alone do not tell: for macOS
    and Windows, Scans and scans are one folder."""
    if path.is_relative_to(folder):
        return True
    for each in (path, *path.parents):
        with contextlib.suppress(OSError):  # one of them does not exist
            if os.path.samefile(each, folder):
                return True
    return False


def _split(items: list[Item], earlier: list[dict]) -> tuple[list[dict], list[dict]]:
    """The rows of earlier copies whose original is one of `items`, and those of the others. A file that was edited
    since is still the same original, but not one of another exam: many scanners call the first image of every exam
    IM_0001, and whoever puts the next visit into the same folder must not lose the copies of the last one."""
    contents, there = {item._digest for item in items}, {written_path(item.source): _exam_of(item) for item in items}
    mine, orphans = [], []
    for row in earlier:
        now, before = there.get(row["original_file"]), row.get("original_exam")
        is_same = now is not None and not (now and before and now != before)
        (mine if is_same or row["sha256"] in contents else orphans).append(row)
    return mine, orphans


def _with_withdrawn(items: list[Item], earlier: list[dict]) -> tuple[list[dict], list[dict]]:
    """The same, but the copies of files that were withdrawn, before others took their place, count to the first ones:
    they still have to go."""
    mine, orphans = _split(items, earlier)
    withdrawn = {(written_path(item.source), digest) for item in items for digest in item._withdrawn}
    rest = []
    for row in orphans:
        (mine if (row["original_file"], row["sha256"]) in withdrawn else rest).append(row)
    return mine, rest


def _taken_places(items: list[Item], outdated: list[dict]) -> int:
    """How many of the removed copies were of files whose place another one has now, and nobody can tell whether it is
    of another exam: a photo does not say to which one it belongs."""
    contents, exams = {item._digest for item in items}, {written_path(item.source): _exam_of(item) for item in items}
    unsure = [row for row in outdated if not (row.get("original_exam") and exams.get(row["original_file"]))]
    return len({row["sha256"] for row in unsure} - contents - {each for item in items for each in item._withdrawn})


def _exam_of(item: Item) -> str:
    """The UID of the study or, without one, of the series. "" if the file does not say to which exam it belongs."""
    return item._place.study or item._place.series if item._place else ""


def _listed_by_others(out_dir: Path, here: str, rows: list[dict]) -> dict[str, str]:
    # Files in patients.csv that this private table does not know, such as after it was lost
    table = out_dir / PATIENTS_FILE
    ours = {row["new_file"] for row in rows if row["clean_folder"] == here} | {"", None}
    listed = read_rows(table)[1] if table.exists() else []
    found = {
        row["file"]: row["patient"]
        for row in listed
        if row.get("patient") and row.get("file") not in ours and (out_dir / row["file"]).is_file()
    }
    # A copy without a row, as if the table was deleted, or the program ended before it was written: its random name
    # says whose it is
    for path in list_files(out_dir) if out_dir.is_dir() else ():
        if NEW_FILE.fullmatch(path.stem) and (name := path.relative_to(out_dir).as_posix()) not in ours:
            found.setdefault(name, path.stem.split("_")[0])
    return found


def _new_folders(
    session: Session, keys_dir: Path, there: set[str], mine: set[str]
) -> tuple[dict[str, int], dict[str, str]]:
    # The number and the new path of every folder. Those of earlier exports stay the same, also if it holds nothing now,
    # unless another input folder has one of this name in the output folder (`there`), and this one has not (`mine`)
    every = with_earlier(session.folder_numbers, read_numbers(keys_dir))
    here = {folder_of(item.source.relative_to(session.folder)) for item in session.items}
    before = without_taken(every, there, mine)
    numbers = before | number_folders(here | every.keys(), before, there)
    session.folder_numbers = numbers
    return numbers, new_folders(numbers, session.kept_folders)


def _original_names(session: Session) -> dict[Path, tuple[str, str]]:
    """The folder and the name of each file, as far as every system can hold them. The name is "" if another copy would
    get the same."""
    names = {
        item.source: (with_original_name(item.source.relative_to(session.folder)), usable(file_stem(item.source)))
        for item in session.items
    }
    alike = {item.source: (*map(as_on_disk, names[item.source]), item.kind) for item in session.items}
    same = Counter(alike.values())
    return {source: (folder, stem if same[alike[source]] == 1 else "") for source, (folder, stem) in names.items()}


@dataclass
class Names:
    """What `_name_patients` found out about the patients, each as `as_compared` gives it."""

    keys: dict[str, bytes] = field(default_factory=dict)  # new names of those who came from an earlier session -> keys
    doubled: set[str] = field(default_factory=set)  # who has another new name in the output folder as well
    mistakable: set[str] = field(default_factory=set)  # whose ID somebody else in the output folder has
    without_id: set[str] = field(default_factory=set)  # who cannot be recognized in another input folder
    alike: set[str] = field(default_factory=set)  # who seems to be there already, but is not known for sure
    renamed: set[str] = field(default_factory=set)  # who was recognized, but has another name in the header now
    replaced: set[str] = field(default_factory=set)  # whose new name somebody else with the same ID had before


def _name_patients(session: Session, rows: list[dict], here: str, study: Study, only: str = "") -> Names:
    """Give all files of a patient the same new name and the same shift of dates: those of the private table of this
    input folder, else those of an earlier session in the output folder, else new ones. `only`: a single patient."""
    new_name, who = {}, Names()
    for row in rows:
        new_name[patient := as_compared(row["original_patient"])] = row["patient"]
        if row.get("date_shift_days"):
            session.shifts[patient] = int(row["date_shift_days"])
    # Whom this input folder has brought to the output folder. Of the others, a name that is there by now can have been
    # drawn for two people: here, before this output folder was chosen, and there
    mine = {
        row["patient"]
        for row in rows
        if row["clean_folder"] == here or study.others.get(row["new_file"]) == row["patient"]
    }
    theirs, used = study.names - mine, {*new_name.values()}  # once: with 20,000 patients, `-` takes half a millisecond
    taken, files_of = used | study.names | study.known.names, files_of_patients(session)
    for patient, items in files_of.items():
        if only and patient != only:
            continue
        found, name = [], new_name.get(patient)
        # A file that was left out can be the one of somebody else with the same ID
        items, every = [item for item in items if item.status != SKIPPED] or items, items
        if can_be_recognised(patient, alone=len(files_of) == 1):
            found, somebody_else = study.find(patient, items)
            who.mistakable |= {patient} if somebody_else else set()
            who.replaced |= {patient} if name and study.was_somebody_else(patient, name, items) else set()
        else:
            who.without_id.add(patient)
        if name in theirs and all(each.name != name for each in found):
            name = None
        if name is None and found and found[0].name not in used:
            name, session.shifts[patient] = found[0].name, found[0].shift
        # Also of a name that is known here already: the file with the keys can have been lost since
        who.keys |= {each.name: bytes.fromhex(each.uid_key) for each in found if each.name == name}
        if name is None:
            if (name := items[0].patient) in taken:
                name = new_patient(taken, is_known(patient))
                if patient not in new_name:
                    session.shifts.pop(patient, None)  # it can be that of another study, which was only looked at
        who.doubled |= {patient} if any(each.name != name for each in found) else set()
        if study.looks_like(patient, items) - {name, *(each.name for each in found)}:
            who.alike.add(patient)
        if found and found[0].traits.has_another_name(study.known.traits_of(patient, items)):
            who.renamed.add(patient)
        used.add(name)
        taken.add(name)
        # Drawn even if dates are not kept: a later export that keeps them must move them the same for this patient
        session.shifts.setdefault(patient, new_shift())
        for item in every:
            item.name = f"{name}_{item.name.split('_')[1]}"
    return who


def remember_patients(session: Session) -> None:
    """Keep the patients of an input folder that was saved before, for later sessions with other input folders: it can
    have been saved by an earlier version, or on another computer."""
    keys_dir = session.folder / PRIVATE_FOLDER
    with contextlib.suppress(DataError, OSError):  # the next export says what is wrong with the tables
        # Not if the key was lost: a new one would take the place of the one that this computer still knows
        if (rows := read_keys(keys_dir / KEY_FILE)) and (keys_dir / UID_KEY_FILE).exists():
            remember(session, rows, uid_key(keys_dir), uid_keys(keys_dir))


def study_in(folder: Path, out_dir: Path) -> tuple[Study, set[str]]:
    """What other input folders than this one have in an output folder, and the folders of this one there. For the front
    page, before any file is opened."""
    with contextlib.suppress(DataError, OSError):
        rows, here = read_keys(folder / PRIVATE_FOLDER / KEY_FILE), as_recorded(out_dir, folder)
        mine = folders_of(row["new_file"] for row in copies_in(here, rows))
        return Study(_listed_by_others(out_dir, here, rows)), mine
    return Study({}), set()


def names_there(session: Session, out_dir: Path | None) -> tuple[list[dict], str, Study]:
    """The private table, the output folder as it names it, and what other input folders have there. The session keeps
    them until one of these tables or a folder with copies changes: with 20,000 files, reading them takes most of a
    second."""
    key_file = session.folder / PRIVATE_FOLDER / KEY_FILE
    rows = None if out_dir else read_keys(key_file)
    out_dir = Path(out_dir).resolve() if out_dir else usual_folder(session.folder, rows)
    now = out_dir, *map(facts_of, (key_file, out_dir / PATIENTS_FILE, known_patients.known_patients_file()))
    kept = session._names_there  # once: another request can be here without the lock
    # A folder has another time once a file was added to it or taken away
    if kept is None or kept[0] != now or kept[1] != _changed_at(kept[1]):
        rows, here = read_keys(key_file) if rows is None else rows, as_recorded(out_dir, session.folder)
        study = Study(_listed_by_others(out_dir, here, rows))
        # With their full paths, once: this is asked at every look at a header, for up to thousands of folders
        with_copies = {str(out_dir), *(os.path.join(out_dir, os.path.dirname(name)) for name in study.others)}
        kept = session._names_there = now, _changed_at(with_copies), (rows, here, study)
    return kept[2]


def _changed_at(folders: Iterable[str]) -> dict[str, int]:
    times = {}
    for folder in folders:
        try:
            times[folder] = os.stat(folder).st_mtime_ns
        except OSError:  # it is no longer there
            times[folder] = 0
    return times


def new_header(session: Session, item: Item, out_dir: Path | None, options: frozenset[str]) -> tuple[Dataset, Dataset]:
    """The header of a DICOM file, and the one that its copy would get now. Nothing is written but the key for UIDs.

    It comes from the same functions as in an export, with the same names, UIDs and dates, so that a person inspects
    what will be saved. Only the size of the compressed pixels is not known yet.
    """
    keys_dir, patient = session.folder / PRIVATE_FOLDER, as_compared(item._patient)
    session.make_private(keys_dir)  # nobody may have decided anything yet
    who = _name_patients(session, *names_there(session, out_dir), only=patient)
    # Text that stays in another file of the same patient is told in all of them
    same = [
        each
        for each in session.items
        if each is item or each.status == APPROVED and as_compared(each._patient) == patient
    ]
    keys = uid_keys(keys_dir) | who.keys
    copy = _dicom_copies(session, same, uid_key(keys_dir), keys, options)[item.source]
    with quiet:
        source = header_of(item.source)
        shape = (item.n_frames, *item.shape, *([3] * item._colour))
        fps = None if NO_RATE in item._notes else item.fps
        return source, clean_header(source, shape, item.keep, fps, copy)[0]


def _choose_names(
    session: Session,
    approved: list[Item],
    rows: list[dict],
    out_dir: Path,
    folders: str,
    new_folder: dict[str, str],
    study: Study,
    replaceable: set[str],
) -> Names:
    # The same patient keeps the new name of earlier exports, and so does the same file. `replaceable`: copies of this
    # program that make room for new ones.
    who = _name_patients(session, rows, as_recorded(out_dir, session.folder), study)
    endings = defaultdict(list)
    for row in rows:
        if (stem := Path(row["new_file"]).stem).startswith(f"{row['patient']}_"):
            endings[row["sha256"]].append(stem.split("_")[-1])
    originals = _original_names(session) if folders == ORIGINAL else {}
    # Beside the folder a.png, the copy of a.jpg cannot be called a.png
    inside = {PurePosixPath(folder) for folder, _ in originals.values()}
    taken_by_folders = {as_on_disk(str(each)) for folder in inside for each in (folder, *folder.parents)}
    given = set()  # of two equal files, each takes any of the endings that both had
    for item in approved:
        if known := endings[item._digest]:
            item.name = f"{item.patient}_{known.pop(0)}"
        place = new_folder.get(folder_of(item.source.relative_to(session.folder)), "")
        place = item.patient if folders == BY_PATIENT else place
        item.folder, item.kept_name = originals.get(item.source, (place, ""))
        while (
            item.new_file in given
            or as_on_disk(item.new_file) in taken_by_folders
            or item.new_file not in replaceable
            and (out_dir / item.new_file).exists()
        ):
            # Or a file of this name exists that this program did not write
            if item.kept_name:  # first the random name that it had before, or every export would draw another one
                item.kept_name = ""
            else:
                item.name = f"{item.patient}_{new_ending()}"
        given.add(item.new_file)
    return who


def _row(item: Item, content: str, here: str, options: frozenset[str], shifts: dict[str, int], written_as: str) -> dict:
    return dict(
        zip(
            KEY_COLUMNS,
            (
                item.new_file,
                item.patient,
                written_path(item.source),
                item._patient,
                item._digest,
                here,
                content,
                WRITTEN,
                str(shifts[as_compared(item._patient)]),
                _approved_as(item, options),
                written_as,
                _exam_of(item),
            ),
        )
    )


def _dicom_copies(
    session: Session, approved: list[Item], secret: bytes, keys: dict[str, bytes], options: frozenset[str]
) -> dict[Path, Copy]:
    # What the new headers have to say, by original file. `secret`, `keys`: see `uid_key` and `uid_keys`
    # All files of these patients count, also those that are not approved, so that a number does not change with a later
    # decision
    theirs = {as_compared(item._patient) for item in approved}
    numbers = count_anew(
        {
            item.source: (patient, item._place)
            for item in session.items
            if item._place and (patient := as_compared(item._patient)) in theirs
        }
    )
    text_stays = {item.source for item in approved if item._place and item.text_may_stay}
    patients = {item.patient for item in approved if item.source in text_stays}
    return {
        item.source: Copy(
            item.patient,
            item._digest,
            keys.get(item.patient, secret),
            numbers[item.source],
            item.source in text_stays,
            item.patient in patients,
            options,
            session.shifts[as_compared(item._patient)],
        )
        for item in approved
        if item._place
    }


def _compared_with_now(
    rows: list[dict], approved: list[Item], options: frozenset[str]
) -> tuple[list[dict], list[dict], list[dict]]:
    """Earlier copies of files that are here: those that stay as they are, those of which only the name or the folder
    changes, and those of which the picture changes as well, or that nobody approves any more."""
    approved_as = {item.new_file: _approved_as(item, options) for item in approved}
    as_before, renamed, outdated, all_now = [], [], [], {*approved_as.values()}
    for row in rows:
        before = row.get("approved_as")  # empty in tables of earlier versions
        if before and before == approved_as.get(row["new_file"]):
            as_before.append(row)
        else:
            (renamed if before and before in all_now else outdated).append(row)
    return as_before, renamed, outdated


def _remove_leftovers(out_dir: Path, keys_dir: Path) -> None:
    """Unfinished files of an export that was cut short."""
    for old in out_dir.glob(f"{UNFINISHED}_*"):
        shutil.rmtree(old, ignore_errors=True)
    tables = [out_dir / name for name in (PATIENTS_FILE, FANS_FILE, REGIONS_FILE, LABELS_FILE, REPORT_FILE)]
    for table in [*tables, keys_dir / KEY_FILE, keys_dir / FOLDERS_FILE]:
        for old in table.parent.glob(f"{table.name}.{'[0-9a-f]' * 8}.tmp"):  # see `whole_or_nothing`
            with contextlib.suppress(OSError):
                old.unlink()


def _write_all(
    approved: list[Item],
    out_dir: Path,
    staging: Path,
    progress: Callable[[int, int], None] | None,
    copies: dict[Path, Copy],
    options: frozenset[str],
    there: dict[str, dict],
    copied: dict[Path, tuple[str, tuple[bool, list[str], set[str]]]],
) -> tuple[list[tuple[Item, Path | None, str]], list[Finding], int, int, Counter]:
    """Write the copies into `staging`, but none that is in the output folder already, just as it would be written now:
    who corrects one of 2,000 recordings does not wait until all are written again. `there`: the rows of earlier copies
    by name. `copied`: what this session has returned about each copy before. Returns None in place of the path of a
    copy that stays."""
    written, failed, unclear, refused, removed, alike = [], [], 0, 0, Counter(), {}

    def write(number: int, item: Item) -> tuple[Path | None, str, tuple[bool, list[str], set[str]] | Exception]:
        copy, about, written_as = staging / f"{number}{Path(item.new_file).suffix}", copies.get(item.source), ""
        try:
            written_as = _written_as(item, options, about)
            before = there.get(item.new_file)
            # An original that was touched since the review is read again, and refused if its content is another one
            if before and before["written_as"] == written_as and stamp(item.source) == item._stamp:
                same, result = copied.get(item.source, ("", None))
                return (
                    None,
                    written_as,
                    (result if same == written_as else _as_written(item, out_dir / item.new_file, about)),
                )
            return copy, written_as, _write(item, copy, about)
        except Exception as error:  # one bad file must not stop the others
            return copy, written_as, error

    # In random order, because the times of the new files would show the order of the old names
    in_turn = secrets.SystemRandom().sample(approved, len(approved))
    if in_turn:
        staging.mkdir(exist_ok=True)
    with quiet, ThreadPoolExecutor(WORKERS) as pool, contextlib.closing(pool.map(write, count(1), in_turn)) as results:
        for done, (item, (copy, written_as, result)) in enumerate(zip(in_turn, results), 1):
            if isinstance(result, Exception):
                if _is_full(result, staging):
                    raise DataError(DISK_IS_FULL) from None
                failed.append(Finding(label(item.source, item.number), reason(result), path=item.source))
            else:
                clear, left_out, gone = result
                gone = alike.setdefault(frozenset(gone), gone)  # 20,000 files of one scanner share a single set
                copied[item.source] = written_as, (clear, left_out, gone)
                written.append((item, copy, written_as))
                unclear, refused = unclear + (not clear), refused + bool(left_out)
                removed.update(gone)
            if progress:
                progress(done, len(approved))
    return written, failed, unclear, refused, removed


def _write(item: Item, path: Path, about: Copy | None) -> tuple[bool, list[str], set[str]]:
    # Returns False if a size in mm had to be left out, the chosen fields that were refused, and the removed fields
    keep, clear, refused, removed = item.keep, True, [], set()
    with unchanged(item.source, item.kind, item._digest) as picture:
        frames = picture.frames
        _blacken(frames, keep)
        shape = frames.shape
        if item.kind == "DICOM":
            fps = picture.fps if picture.fps_known else None
            clear, refused = write_clean_dicom(path, frames, picture.header, keep, fps, about)
            removed = removed_fields(picture.header, path)
        elif item.kind == "video":
            write_video(path, frames, picture.fps)
        else:
            cv2.imencode(".png", cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR) if frames.ndim == 4 else frames[0])[
                1
            ].tofile(path)
        del frames
    _verify(path, shape, keep, about is not None and LOSSLESS in about.options)
    return clear, refused, removed


def _as_written(item: Item, path: Path, about: Copy | None) -> tuple[bool, list[str], set[str]]:
    """What `_write` has returned for a copy that stays. It needs only the header of the original, not its frames."""
    if item.kind != "DICOM":
        return True, [], set()
    header, shape = header_of(item.source), (item.n_frames, *item.shape, *([3] * item._colour))
    _, clear, refused = clean_header(header, shape, item.keep, None if NO_RATE in item._notes else item.fps, about)
    return clear, refused, removed_fields(header, path)


@contextlib.contextmanager
def _set_aside(rows: list[dict], out_dir: Path, staging: Path) -> Iterator[None]:
    """Take earlier copies out of the way. If one is open in another program, which Windows does not allow, or if what
    follows fails, all of them come back."""
    moved = []
    try:
        for n, row in enumerate(rows):
            copy, aside = out_dir / row["new_file"], staging / f"earlier_{n}"
            try:
                move(copy, aside)
            except PermissionError as error:
                raise DataError(
                    "An earlier de-identified file is open in another program. Close it there and repeat this step."
                ) from error
            moved.append((copy, aside, row))
        delete_copies(rows, out_dir)  # only their rows and empty folders are left to do
        yield
    except BaseException:
        for copy, aside, row in moved:
            copy.parent.mkdir(parents=True, exist_ok=True)
            move(aside, copy)
            row["state"] = WRITTEN
        raise


def _give_names(written: list[tuple[Item, Path]], out_dir: Path) -> None:
    """Give the new copies their names, or none of them."""
    done = []
    try:
        for item, copy in written:
            path = out_dir / item.new_file
            path.parent.mkdir(parents=True, exist_ok=True)
            move(copy, path)
            done.append((copy, path))
    except BaseException as error:
        for copy, path in done:
            move(path, copy)
        for item, _ in written:
            with contextlib.suppress(OSError):  # it stops at the first folder that holds something else
                for folder in list(Path(item.new_file).parents)[:-1]:
                    (out_dir / folder).rmdir()
        if isinstance(error, OSError) and error.errno not in FULL:
            raise DataError(
                "A new file could not get its name in the output folder, so no new file was written. Another program, "
                "such as a virus scanner, may have it open, or the path of the output folder may be too long. Repeat "
                "this step, or choose another output folder."
            ) from error
        raise


def _write_fans(out_dir: Path, written: list[Item]) -> None:
    # The approved area says where the beams start and end, for outlining and training
    now = {item.new_file: item.fan for item in written}
    earlier = {name: fan for name, fan in read_fans(out_dir / FANS_FILE).items() if (out_dir / name).is_file()}
    fans = {name: fan for name, fan in (earlier | now).items() if fan}
    if fans or (out_dir / FANS_FILE).exists():
        write_fans(out_dir / FANS_FILE, fans)


def _write_regions(out_dir: Path, written: list[Item]) -> None:
    # Of every copy, also of those that this review does not know
    earlier = {name: each for name, each in read_regions(out_dir / REGIONS_FILE).items() if (out_dir / name).is_file()}
    write_regions(out_dir / REGIONS_FILE, earlier | {item.new_file: item.region for item in written})


def _write_labels(session: Session, out_dir: Path, written: list[Item]) -> list[str]:
    """Write the table of labels, and return what the summary says about it. Copies that this review does not know keep
    the labels that they have, and so do all copies if labels are off now."""
    try:
        groups, files = read_labels(out_dir)
    except DataError as error:
        return [
            f"CAUTION: {LABELS_FILE} in the output folder was changed in another program and cannot be read. {error} "
            "The table stays as it is, and no label of this review was added. Move it to another folder and save again."
        ]
    files = {name: each for name, each in files.items() if (out_dir / name).is_file()}
    if session.labels:
        for group in session.labels.groups:
            groups.setdefault(group, [])
        at = {id(item): i for i, item in enumerate(session.items)}
        files |= {item.new_file: (item.patient, session.labels_of(at[id(item)])) for item in written}
    # No column without a label: its name has not been compared with those of the patients
    groups = {group: [] for group in groups if any(labels.get(group) for _, labels in files.values())}
    write_labels(out_dir, groups, files)
    n = sum(any(labels.values()) for _, labels in files.values())
    if session.labels or not n:
        return []
    return [
        f"{LABELS_FILE} still lists the labels that {counted(n, 'file')} received in an earlier export, because labels "
        "are switched off now. Delete the table if they are not wanted."
    ]


def _export_notes(written: list[Item], unclear: int, folders: str) -> list[str]:
    notes = []
    if folders == ORIGINAL:
        n = sum(not item.kept_name for item in written)
        notes.append(
            "WARNING: folders and files have their original names, as selected in Setup. These may identify patients, "
            "so the output folder is not de-identified."
            + f" {counted(n, 'file')} received a new name, because two copies would have the same."
            * bool(n)
        )
    if any(item.keeps_text for item in written):
        notes.append(
            "WARNING: text was not removed from the images and not searched for, as selected in Setup. Any names in "
            "the retained regions are still there, also those that are too dark to be seen."
        )
    if any(item.keeps_outside for item in written):
        notes.append(
            "WARNING: the area around the scan was not removed, except where a region was selected during the review. "
            "Text that was not detected is still visible there."
        )
    if n := sum(NO_RATE in item._notes for item in written):
        notes.append(
            f"{counted(n, 'cine loop')} without a specified frame rate: {DEFAULT_FPS:g} frames per second were "
            "assumed. Do not measure times in them."
        )
    if n := sum(any(note.startswith(CUT_OFF.split("{")[0]) for note in item._notes) for item in written):
        notes.append(
            f"{counted(n, 'file')} with fewer frames than specified, probably truncated during copying: the "
            "de-identified copy holds only the frames that could be read."
        )
    if unclear:
        notes.append(
            f"{counted(unclear, 'DICOM file')} with regions of different scale: the pixel size was "
            "omitted, so distances cannot be measured. Retain a single region if measurements are required."
        )
    return notes


def _approved_as(item: Item, options: frozenset[str]) -> str:
    """A fingerprint of what was approved and how it is written. Another area or another option gives another one."""
    text = [sorted(boxes) for boxes in (item.text, item.dark_text, item.kept_text)]
    what = [item._digest, item.corners, *text, item._found.marked if item._found else "", sorted(options)]
    if item.keeps_outside or item.keeps_text:  # these change what the header says
        what += [item.keeps_outside, item.keeps_text]
    if item.black_boxes:  # not always, or every copy of an earlier version would count as another one
        what += [["black boxes", sorted(item.black_boxes)]]
    return hashlib.sha256(json.dumps(what, default=float).encode()).hexdigest()[:16]


def _written_as(item: Item, options: frozenset[str], about: Copy | None) -> str:
    """A fingerprint of everything that a copy depends on. As long as it is the same, the same file would be written.

    More than `_approved_as`: the new names and numbers in the header, which change with other files of the folder, and
    this version of the program. The pixels that stay are taken as they are, whatever they were computed from."""
    what = [__version__, _approved_as(item, options), item.kind, item.shape, item.n_frames, item.fps]
    if about:
        what += [{**vars(about), "secret": about.secret.hex(), "options": sorted(about.options)}]
    pixels = np.packbits(item.keep).tobytes()
    return hashlib.sha256(json.dumps(what, default=float, sort_keys=True).encode() + pixels).hexdigest()


@contextlib.contextmanager
def _only_export(keys_dir: Path) -> Iterator[None]:
    """Two exports of one folder at the same time could give the picture of one patient the name of another."""
    with locked(keys_dir / LOCK_FILE) as is_mine:
        if not is_mine:
            raise DataError(
                "An export of this folder is already in progress, possibly in another tab. Wait until it is complete, "
                "and repeat this step."
            )
        yield


@contextlib.contextmanager
def _alone_in(out_dir: Path) -> Iterator[None]:
    """Two exports of different input folders into one output folder would delete each other's unfinished files, and
    each would write the tables without the files of the other.

    The lock file is gone afterwards, because the folder is shared. After a crash it stays, but its lock does not, and
    the next export removes it.
    """
    path, windows = out_dir / OUTPUT_LOCK, os.name == "nt"
    try:
        with contextlib.ExitStack() as held:
            for tries_left in reversed(range(20)):  # after that, this drive gives a file no lasting number to compare
                try:
                    file = held.enter_context(path.open("a"))
                except PermissionError:
                    raise DataError(
                        "The output folder is read-only, or another export has just used it. Repeat this step, or "
                        "choose another output folder."
                    ) from None
                # Whoever can write in the folder can use the file after a crash. The user always: Windows marks
                # folders such as Documents as read-only, and a file with that mark cannot be removed there
                with contextlib.suppress(OSError):
                    path.chmod(out_dir.stat().st_mode & 0o666 | stat.S_IRUSR | stat.S_IWUSR)
                if not take_lock(file):
                    raise DataError(
                        "Another export into this output folder is in progress. Wait until it is complete, and repeat "
                        "this step."
                    )
                # The export before may have removed the file after it was opened here. Then the lock on it means
                # nothing, unless `file` is still the one in the folder
                if windows or not tries_left or _is_at(file, path):
                    break
                held.close()
                time.sleep(0.01)
            try:
                yield
            finally:
                if not windows:  # before the lock ends, or it could be the file of the next export
                    with contextlib.suppress(OSError):
                        path.unlink()
    finally:
        if windows:  # there, no open file can be removed: not before the lock ends, and not if another export has it
            with contextlib.suppress(OSError):
                path.unlink()


def _is_at(file: IO, path: Path) -> bool:
    try:
        return os.path.samestat(os.fstat(file.fileno()), path.stat())
    except FileNotFoundError:
        return False


def _is_full(error: Exception, folder: Path) -> bool:
    # Whether nothing could be written because the disk is full. OpenCV does not say why it failed, so this tries again.
    if isinstance(error, OSError) and error.errno in FULL:
        return True
    try:
        with tempfile.TemporaryFile(dir=folder) as file:
            file.write(bytes(1 << 20))
    except OSError as problem:
        return problem.errno in FULL
    return False


def _folder_name(out_dir: Path) -> str:
    # A name that the person chose could say too much
    return out_dir.name if re.fullmatch(rf"{CLEAN_FOLDER}(_{MARK})?(_[0-9]+)?", out_dir.name) else "the output folder"


def _some(names: Iterable[str]) -> str:
    # Clean copies have random names; other names are shown with every word hidden that might name a person
    names = [shown_name(Path(name)) for name in names]
    return ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")


def write_video(path: Path, frames: np.ndarray, fps: float) -> None:
    """Write RGB frames (T, H, W, 3) as AVI."""
    # OpenCV cuts off the last row or column if a side is odd, so a black one is added instead
    _, h, w, _ = frames.shape
    video = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w + w % 2, h + h % 2))
    if not video.isOpened():
        raise FileProblem("it could not be written as a video")
    for frame in frames:
        video.write(cv2.cvtColor(np.pad(frame, ((0, h % 2), (0, w % 2), (0, 0))), cv2.COLOR_RGB2BGR))
    video.release()


def _blacken(frames: np.ndarray, keep: np.ndarray) -> None:
    """Set all pixels but `keep`, bool (H, W), to 0 in every frame."""
    mask = np.where(keep, np.uint8(255), np.uint8(0))
    mask = cv2.merge([mask] * 3) if frames.ndim == 4 else mask
    with ThreadPoolExecutor(AT_ONCE) as pool:  # OpenCV, because NumPy lets only one thread at a time do this
        list(pool.map(lambda frame: cv2.bitwise_and(frame, mask, dst=frame), frames))


def _verify(path: Path, shape: tuple[int, ...], keep: np.ndarray, lossless: bool = False) -> None:
    """Read a copy again, and refuse it if frames are missing or anything is left outside the approved region.
    `lossless`: whether a DICOM file keeps its pixels exactly."""
    with room_if_big(math.prod(shape)):
        is_exact = lossless or path.suffix == ".png"  # so also a pixel that is too blue to count as gray
        frames = read_pixels(path, colour=is_exact).frames
        if len(frames) != shape[0] or any(not 0 <= new - old <= 1 for new, old in zip(frames.shape[1:], shape[1:3])):
            raise FileProblem("it was not written completely")
        if is_exact:
            black = [(~keep, 0)]
        else:
            black = [
                (_blocks_without(keep, (BLOCK, BLOCK)), ONLY_COLOUR),
                (_blocks_without(keep, SHARED[path.suffix], CLOSE), BLACK),
            ]
        brightest = frames.max(axis=0)[: shape[1], : shape[2]]  # of every pixel in all frames
        if any(brightest[area].max(initial=0) > level for area, level in black):
            raise FileProblem("the area outside the retained region is not completely black")


def _blocks_without(keep: np.ndarray, size: tuple[int, int], close: int = 0) -> np.ndarray:
    """The pixels, bool (H, W), in JPEG blocks of this size that hold none of `keep`, and more than `close` pixels away
    from the other blocks."""
    rows, columns = (range(0, side, step) for side, step in zip(keep.shape, size))
    held = np.logical_or.reduceat(np.logical_or.reduceat(keep, rows, axis=0), columns, axis=1)
    held = held.repeat(size[0], 0).repeat(size[1], 1)[: keep.shape[0], : keep.shape[1]].astype(np.uint8)
    return cv2.dilate(held, np.ones((2 * close + 1, 2 * close + 1), np.uint8)) == 0
