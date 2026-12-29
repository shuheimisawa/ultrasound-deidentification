"""The patients that were saved on this computer, so that somebody who comes again keeps the new name.

An output folder is a study: whoever saves another input folder into it goes on with that study. The private table of
the first input folder can be away by then, as on a USB drive. So this program keeps one private file in the settings
folder of the user. It holds no name, no ID, no birth date and no path, only keyed hashes (HMAC-SHA-256) of them, which
tell whether two are the same. Who has the file has its key as well, and could try out IDs. So it is as private as the
tables beside the originals, and nothing of it goes into the output.

The new names stay random. A code that is made from the ID of a person, even with a key, is derived from information
about that person, which 45 CFR 164.514(c) does not allow for codes in de-identified data.

A new name counts only in an output folder that lists a file which this computer has written for that patient. The name
alone would not do: there are a million of them, so somebody else in another study can have got the same.
"""

from __future__ import annotations

import functools
import hmac
import json
import os
import re
import secrets
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ultrasound_deidentification.config import settings_folder
from ultrasound_deidentification.names import NEW_PATIENT
from ultrasound_deidentification.tables import locked, whole_or_nothing
from ultrasound_deidentification.who_is_who import (
    BIRTH_DATE,
    NOBODY,
    WRITTEN,
    as_compared,
    can_be_recognised,
    is_known,
    is_shift,
)

if TYPE_CHECKING:
    from ultrasound_deidentification.item import Item
    from ultrasound_deidentification.session import Session

KNOWN_PATIENTS_TEXT = "Never share this file. By it, this computer recognizes the patients of earlier sessions."
NOT_FOUND, DAMAGED, CLOSED = "not found", "damaged", "closed"
PATIENCE = 10  # seconds to wait for another program that is saving its patients


def known_patients_file() -> Path:
    return settings_folder(is_private=True) / "PRIVATE_known_patients.json"


@dataclass
class Traits:
    """What tells two people with the same ID apart, each as a keyed hash. Empty if the files do not say it."""

    births: set[str] = field(default_factory=set)
    issuers: set[str] = field(default_factory=set)  # who gave out the ID
    words: set[str] = field(default_factory=set)  # of the name

    def contradict(self, other: Traits) -> bool:
        """Whether these must be two people. The name counts only where no birth date says that they are one, because it
        can change with a marriage. There, one name has to hold all words of the other: John or Mrs alone says nothing,
        and small sites count their patients from 1."""
        if _differ(self.births, other.births) or _differ(self.issuers, other.issuers):
            return True
        return self.births.isdisjoint(other.births) and self.has_another_name(other)

    def __or__(self, other: Traits) -> Traits:
        return Traits(self.births | other.births, self.issuers | other.issuers, self.words | other.words)

    def has_another_name(self, other: Traits) -> bool:
        return bool(self.words and other.words) and not (self.words <= other.words or other.words <= self.words)


def _differ(one: set[str], other: set[str]) -> bool:
    return bool(one and other) and one.isdisjoint(other)


@dataclass
class Patient:
    """A patient under one new name."""

    who: str  # keyed hash of the ID. "" if nothing but this name is known, so nobody can be recognised by it
    name: str
    shift: int  # days by which the dates move
    uid_key: str  # hexadecimal, see `who_is_who.uid_key`
    traits: Traits
    files: dict[str, str] = field(default_factory=dict)  # new file -> its original, both as keyed hashes
    alike: set[str] = field(default_factory=set)  # see `KnownPatients.looks_of`
    # What each input folder has said, by a keyed hash of its key: `traits` is all of it. A folder can take it back
    said: dict[str, Traits] = field(default_factory=dict)


class KnownPatients:
    """What the file says now. `problem`: why it says nothing, or ""."""

    def __init__(self) -> None:
        self.patients: list[Patient] = []
        self.problem, self._key = "", secrets.token_bytes(32)
        try:
            saved = json.loads(known_patients_file().read_text(encoding="ascii"))
            self.patients, self._key = [*map(_checked, saved["patients"])], bytes.fromhex(saved["key"])
            if len(self._key) != 32:
                raise ValueError
        except (FileNotFoundError, NotADirectoryError):
            self.problem = NOT_FOUND
        except OSError:
            self.problem = CLOSED
        except (ValueError, TypeError, KeyError, AttributeError):
            self.patients, self.problem, self._key = [], DAMAGED, secrets.token_bytes(32)

    @property
    def names(self) -> set[str]:
        """Every new name that this computer has ever given to one of them."""
        return {each.name for each in self.patients}

    def mark(self, *what: str) -> str:
        """A text as a keyed hash. The first word says what it is, so that no two kinds can be compared."""
        return hmac.digest(self._key, "\0".join(what).encode(errors="backslashreplace"), "sha256").hex()[:32]

    def traits_of(self, patient: str, items: Iterable[Item]) -> Traits:
        """What the headers of these files say about their patient. Of somebody whom the user's own table names, only
        the birth date: the table is there because the rest of the header does not tell who is who."""
        births, issuers, words = set(), set(), set()
        for item in items:
            born = re.sub(r"\D", "", item._born)
            births |= {born} if BIRTH_DATE.fullmatch(born) else set()
            if patient.startswith("DICOM patient ID"):
                issuers.add("".join(re.findall(r"\w", item._issuer.casefold())))
                words.update(re.findall(r"[^\W\d_]+", item._person))
        # A single Latin letter is an initial, a single Chinese one a whole name
        words = {word for word in words if len(word) > 1 or not word.isascii()}
        if any(map(NOBODY.fullmatch, words)):
            words = set()
        # With the ID, so that nobody sees which patients have the same birthday
        return Traits(
            {self.mark("birth", patient, each) for each in births},
            {self.mark("issuer", patient, each) for each in issuers - {""}},
            {self.mark("word", patient, each) for each in words},
        )

    def looks_of(self, patient: str, items: Iterable[Item]) -> set[str]:
        """What a person would notice about somebody whom the ID does not tell, as keyed hashes: the same name and birth
        date, or the same ID in another spelling. It joins nobody, and only the summary speaks of it."""
        looks = set()
        for item in items:
            born, words = re.sub(r"\D", "", item._born), re.findall(r"[^\W\d_]+", item._person)
            if BIRTH_DATE.fullmatch(born) and len(words) > 1 and not any(map(NOBODY.fullmatch, words)):
                looks.add(self.mark("person", born, *sorted(words)))
        if patient.startswith("DICOM patient ID "):
            number = unicodedata.normalize("NFKC", patient.removeprefix("DICOM patient ID ")).casefold()
            looks.add(self.mark("spelling", re.sub(r"(?<!\d)0+(?=\d)", "", re.sub(r"[\W_]", "", number))))
        return looks

    def _add(self, session: Session, rows: list[dict], own_key: bytes, keys: Mapping[str, bytes]) -> None:
        files_of, known = files_of_patients(session), {(each.who, each.name): each for each in self.patients}
        compared = {name: as_compared(name) for name in {row["original_patient"] for row in rows}}
        alone = len({*compared.values()} | files_of.keys()) == 1
        now: dict[str, Patient] = {}
        gone: set[str] = set()  # new names of which no original is here: once, not for each of 20,000 rows
        ours, written = {self.mark("file", row["new_file"]) for row in rows}, defaultdict(set)
        here = self.mark("folder", own_key.hex())
        for row in rows:
            written[row["patient"]] |= {row["sha256"]} if row["state"] == WRITTEN else set()
        for row in rows:
            if row["state"] != WRITTEN or not row.get("date_shift_days"):
                continue
            patient, name = compared[row["original_patient"]], row["patient"]
            if not is_known(patient) or name in gone:
                continue  # a file without a patient, and nobody will ever be compared with it
            if name not in now:
                who = self.mark("patient", patient) if can_be_recognised(patient, alone) else ""
                # A file that was skipped or withdrawn can be the one of somebody else with the same ID
                items = [item for item in files_of.get(patient, ()) if item._digest in written[name]]
                if (who, name) not in known:
                    if who and not items:
                        gone.add(name)
                        continue  # only the ID is left, which cannot tell this patient from another one with the same
                    known[who, name] = Patient(who, name, 0, "", Traits())
                    self.patients.append(known[who, name])
                each = now[name] = known[who, name]
                # The private table is always right
                each.shift, each.uid_key = int(row["date_shift_days"]), keys.get(name, own_key).hex()
                more = self.traits_of(patient, items) if who else Traits()
                each.said = each.said or {"": each.traits}  # of an earlier version
                if written[name] <= {item._digest for item in items}:  # all copies are of these files
                    each.said = {} if each.files.keys() <= ours else each.said | {here: Traits()}
                each.traits = functools.reduce(Traits.__or__, each.said.values(), Traits())
                each.alike |= self.looks_of(patient, items)
                if not each.traits.contradict(more):  # see `Study.was_somebody_else`
                    each.said[here] = each.said.get(here, Traits()) | more
                    each.traits |= more
            now[name].files[self.mark("file", row["new_file"])] = self.mark("original", row["sha256"])

    def _as_text(self) -> str:
        patients = [
            vars(each)
            | {"traits": vars(each.traits), "said": {folder: vars(said) for folder, said in each.said.items()}}
            for each in self.patients
        ]
        saved = {"about": KNOWN_PATIENTS_TEXT, "key": self._key.hex(), "patients": patients}
        return json.dumps(saved, default=sorted, separators=(",", ":"))  # sorted: how a set is written


def _checked(saved: dict) -> Patient:
    traits = _traits(saved["traits"])
    said = {str(folder): _traits(each) for folder, each in saved.get("said", {}).items()}
    each = Patient(**saved | {"traits": traits, "alike": set(saved.get("alike", ())), "said": said})
    if not (
        NEW_PATIENT.fullmatch(each.name)
        and is_shift(str(each.shift))
        and re.fullmatch("[0-9a-f]{64}", each.uid_key)
        and isinstance(each.files, dict)
    ):
        raise ValueError
    return each


def _traits(saved: dict) -> Traits:
    return Traits(**{name: set(marks) for name, marks in saved.items()})


def files_of_patients(session: Session) -> dict[str, list[Item]]:
    """The files of each patient of an input folder, by what the files say about the patient."""
    files_of = defaultdict(list)
    for item in session.items:
        files_of[as_compared(item._patient)].append(item)
    return files_of


def remember(session: Session, rows: list[dict], own_key: bytes, keys: Mapping[str, bytes]) -> bool:
    """Keep the patients of an input folder for later sessions. `rows`: of its private table. `own_key`, `keys`: see
    `who_is_who.uid_key` and `uid_keys`. Returns False if they could not be saved."""
    place = known_patients_file()
    try:
        place.parent.mkdir(parents=True, exist_ok=True)
        with locked(place.with_suffix(".lock"), PATIENCE) as is_mine:
            known = KnownPatients()  # read here, because another program may have saved its patients in the meantime
            if not is_mine or known.problem == CLOSED:
                return False
            for left in place.parent.glob(f"{place.name}.*.tmp"):  # the program ended while it was writing
                left.unlink()
            if known.problem == DAMAGED:
                os.replace(place, place.with_name(f"{place.stem}_damaged.json"))
            before = known._as_text()
            known._add(session, rows, own_key, keys)
            if (now := known._as_text()) != before:
                with whole_or_nothing(place, only_mine=True) as file:
                    file.write(now)
        return True
    except OSError:
        return False


class Study:
    """The patients in an output folder who came from other input folders. `others`: the files of these in patients.csv
    and their patients."""

    def __init__(self, others: Mapping[str, str]):
        self.others, self.names = others, {*others.values()}
        self.recorded: set[str] = set()  # those of them whom this computer has saved
        self.originals: set[str] = set()  # of their files, see `Patient.files`
        self._by_id: dict[str, list[Patient]] = defaultdict(list)
        self._looks: dict[str, set[str]] = defaultdict(set)  # see `KnownPatients.looks_of` -> new names
        files_of = defaultdict(set)
        for file, name in others.items():
            files_of[name].add(self.known.mark("file", file))
        for each in self.known.patients if others else ():
            if there := each.files.keys() & files_of.get(each.name, ()):
                self._by_id[each.who].append(each)
                self.recorded.add(each.name)
                for look in each.alike:
                    self._looks[look].add(each.name)
                self.originals |= {each.files[file] for file in there}

    @functools.cached_property
    def known(self) -> KnownPatients:
        return KnownPatients()  # not before it is needed: mostly, there is no other input folder

    @functools.cached_property
    def _by_name(self) -> dict[tuple[str, str], Patient]:
        return {(each.who, each.name): each for each in self.known.patients}

    @property
    def unrecorded(self) -> set[str]:
        """Those whom this computer does not know. Not the files without a patient: no record could tell more."""
        return {name for name in self.names - self.recorded if not name.startswith("unknown")}

    def holds(self, digest: str) -> bool:
        """Whether a copy of an original with this checksum came from another input folder."""
        return self.known.mark("original", digest) in self.originals

    def looks_like(self, patient: str, items: Iterable[Item]) -> set[str]:
        """The new names of those who seem to be this patient, although nothing says it for sure."""
        return set().union(*(self._looks.get(look, ()) for look in self.known.looks_of(patient, items)))

    def was_somebody_else(self, patient: str, name: str, items: Iterable[Item]) -> bool:
        """Whether an earlier session gave this new name to another person with the same ID, as far as this computer
        remembers: the input folder was emptied, and filled again."""
        before = self._by_name.get((self.known.mark("patient", patient), name))
        return before is not None and before.traits.contradict(self.known.traits_of(patient, items))

    def find(self, patient: str, items: Iterable[Item]) -> tuple[list[Patient], bool]:
        """Who of them this patient is: nobody or one, or the same person under several names. The second value says
        whether somebody else has the same ID, or nobody can tell which one of two people it is."""
        same_id = self._by_id.get(self.known.mark("patient", patient), [])
        traits = self.known.traits_of(patient, items) if same_id else Traits()
        found = [each for each in same_id if not each.traits.contradict(traits)]
        if any(one.traits.contradict(other.traits) for one in found for other in found):
            found = []
        return found, len(found) < len(same_id)
