"""Labels that a person gives to whole files, such as the zone of a lung or a maneuver.

Sonographers type them on the image, and they go with the rest of the text there. So they are chosen anew during the
review, from a list, while looking at the original. They are saved in a table beside the new files, one row for each.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.names import may_name_someone
from ultrasound_deidentification.tables import locked, read_text, whole_or_nothing, write_table

LABELS_FILE = "labels.csv"  # in the output folder
CHOSEN_FILE, CHOSEN_LOCK = "PRIVATE_labels.json", "PRIVATE_labels.lock"  # in the private folder
UNCLEAR = "Unclear"  # every group has it: a guess would be worse for whoever learns from the labels
LONGEST, MOST = 40, 200  # characters of a label or the name of a group, and labels in all
BETWEEN = "; "  # several labels of one group in the table
OTHER = "Other"  # the group of a label that comes without one

Groups = dict[str, list[str]]  # name of a group -> its labels, both in the order in which they are shown


def _zones(n: int) -> list[str]:
    return [f"{side}{zone}" for side in "RL" for zone in range(1, n + 1)]


_LUNG = {
    "Finding": ["Normal", "B-lines", "Consolidation", "Effusion", "Pneumothorax"],
    "Maneuver": ["Rest", "Deep breath", "Sniff"],
}
_SIDE = ["Right", "Left"]
# To begin with. The abbreviations are those of the AIUM (Standard Presentation and Labeling of Ultrasound Images, 6th
# edition) and of hospital protocols, as short as they are typed on images. The name of a lung group says how many zones
# there are, because R3 is another place in every scheme
STARTERS: dict[str, Groups] = {
    "Lung, 8 zones": {"Zone (8)": _zones(4), **_LUNG},
    "Lung, 12 zones": {"Zone (12)": _zones(6), **_LUNG},
    "Heart": {
        "View": ["PLAX", "PSAX", "A4C", "A2C", "A3C", "A5C", "Subcostal", "SSN", "IVC"],
        "Maneuver": ["Rest", "Sniff", "Valsalva", "Stress"],
    },
    "eFAST": {
        "View": ["RUQ", "LUQ", "Subxiphoid", "PSL", "Pelvis SAG", "Pelvis TRANS", "Right lung", "Left lung"],
        "Finding": ["No free fluid", "Free fluid", "Pericardial effusion", "Pleural effusion", "Pneumothorax"],
    },
    "Abdomen": {
        "Structure": [
            *("Liver", "GB", "CBD", "Pancreas", "Spleen", "RT kidney", "LT kidney", "Aorta", "IVC", "Bladder"),
            "Appendix",
        ],
        "Region": ["RUQ", "LUQ", "RLQ", "LLQ"],
        "Plane": ["SAG", "TRANS", "COR", "LONG", "OBL"],
        "Position": ["Supine", "LLD", "RLD"],
    },
    "Kidneys": {
        "Side": _SIDE,
        "Structure": ["Kidney", "Renal artery", "Ureter", "Bladder"],
        "Region": ["SUP", "MID", "INF"],
        "Plane": ["SAG", "TRANS", "COR", "LONG"],
    },
    "Aorta": {
        "Region": ["Prox", "Mid", "Dist", "Bifurcation", "RT iliac", "LT iliac"],
        "Plane": ["LONG", "TRANS"],
    },
    "Leg veins": {
        "Side": _SIDE,
        "Vein": ["CFV", "SFJ", "FV prox", "FV mid", "FV dist", "POP", "PTV", "GSV"],
        "Maneuver": ["No compression", "Compression", "Augmentation", "Valsalva"],
    },
    "Carotid": {
        "Side": _SIDE,
        "Vessel": ["CCA", "Bulb", "ICA", "ECA", "VERT"],
        "Region": ["Prox", "Mid", "Dist"],
        "Plane": ["LONG", "TRANS"],
    },
    "Thyroid": {
        "Side": [*_SIDE, "Isthmus"],
        "Region": ["SUP", "MID", "INF", "MED", "LAT"],
        "Plane": ["SAG", "TRANS"],
        "Structure": ["Nodule", "Lymph node", "Parathyroid area"],
    },
    "Breast": {
        "Side": _SIDE,
        "Clock position": [f"{hour}:00" for hour in range(1, 13)],
        "Direction": ["TRANS", "LONG", "RAD", "ARAD"],
    },
    "Pelvis": {
        "Structure": ["Uterus", "Endometrium", "Cervix", "RT ovary", "LT ovary", "Adnexa", "Cul-de-sac", "Bladder"],
        "Approach": ["TA", "TV"],
        "Plane": ["SAG", "TRANS", "COR"],
    },
    "Obstetrics": {
        "Structure": [
            *("Head", "Face", "Profile", "Heart", "Stomach", "Kidneys", "Bladder", "Spine", "Cord insertion", "Arm"),
            *("Leg", "Placenta", "Cervix", "Fluid"),
        ],
        "Measurement": ["CRL", "BPD", "HC", "AC", "FL"],
    },
    "Scrotum": {
        "Side": _SIDE,
        "Structure": ["Testis", "Epididymis", "Spermatic cord"],
        "Region": ["SUP", "MID", "INF"],
        "Plane": ["SAG", "TRANS"],
        "Maneuver": ["Rest", "Valsalva"],
    },
    "Joints": {
        "Side": _SIDE,
        "Joint": ["Shoulder", "Elbow", "Wrist", "Hand", "Hip", "Knee", "Ankle", "Foot"],
        "Aspect": ["ANT", "POST", "MED", "LAT"],
        "Plane": ["LONG", "TRANS"],
    },
}
# Of these groups, a picture has one label as a rule, so another one takes its place
ONE_OF = re.compile(
    r"\b(zone|view|side|laterality|vein|vessel|position|direction|orientation|plane|quality|diagnosis|site|region|joint"
    r"|aspect|approach)s?\b",
    re.IGNORECASE,
)
# Of these, an exam shows each label as a rule. That no image is coronal says nothing
ALL_OF = re.compile(r"\b(zone|view|vein|vessel)s?\b", re.IGNORECASE)


def tidy(text: str) -> str:
    """The form in which two labels are compared: r1, R 1, R-1 and R1 are the same."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\s._\-–/]+", "", text) or text.strip()


def neat(text: str) -> str:
    """A label as it is shown: single spaces, and short ones such as r1 or l 1 as R1 and L1."""
    text = " ".join(str(text).split())
    short = re.fullmatch(r"([a-z])[ ._-]?(\d\d?)", text, re.IGNORECASE)
    return short[1].upper() + short[2] if short else text


def takes_one(group: str) -> bool:
    """Whether a second label of this group takes the place of the first."""
    return bool(ONE_OF.search(group))


def is_standard(text: str) -> bool:
    """Whether a list of this program has this word."""
    return tidy(text) in _STANDARD


_STANDARD = {tidy(text) for groups in STARTERS.values() for group in groups for text in (group, *groups[group])}
_STANDARD |= {tidy(UNCLEAR), "label"}


def why_not(text: str, known: Iterable[str] = ()) -> str:
    """Why a text cannot be a label or a group, or "". `known`: names and numbers of the patients of the folder."""
    if not text or len(text) > LONGEST:
        return f"A label has 1 to {LONGEST} characters."
    # Excel would run a text such as =1+1 as a formula, and ; stands between two labels
    if not text.isprintable() or text[0] in "=+-@" or ";" in text or not re.search(r"\w", text):
        return "A label begins with a letter or a number and has no semicolon."
    if may_name_someone(text, known):
        return "This could identify a patient, so it cannot be a label: it holds a name, a date or a long number."
    return ""


def checked(groups: Groups, known: Sequence[str] = ()) -> Groups:
    """The same groups without empty ones and doubles. A DataError if one of the texts must not be a label."""
    result: Groups = {}
    for group, labels in groups.items():
        group = " ".join(str(group).split())
        there = next((each for each in result if tidy(each) == tidy(group)), group)
        for text in (group, *(texts := [neat(label) for label in labels])):
            if reason := why_not(text, known):
                raise DataError(f"The list of labels was not accepted. {reason}")
        kept = result.setdefault(there, [])
        for text in texts:
            if tidy(text) not in map(tidy, [*kept, UNCLEAR]):
                kept.append(text)
    if sum(map(len, result.values())) > MOST:
        raise DataError(f"The list of labels was not accepted: it has more than {MOST} labels.")
    return result


def read_list(text: str) -> Groups:
    """A list in the form of SlicerUltrasound: one label per line, as in `Zone,R1`. A line without a group is a label of
    the group OTHER, so a plain list works as well."""
    separator = max(",;\t", key=text.count)  # Excel writes ; in many countries
    groups: Groups = {}
    try:
        rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text), delimiter=separator)]
    except csv.Error:
        raise DataError("This file is not a table. Save it as CSV, with the columns category and label.") from None
    for n, (group, *labels) in enumerate(row for row in rows if any(row)):
        if n == 0 and group.casefold() in ("category", "group", "label", "class"):
            continue  # the names of the columns
        if not any(labels):
            group, labels = OTHER, [group]
        groups.setdefault(group or OTHER, []).extend(label for label in labels[:1] if label)
    if not groups:
        raise DataError("This file holds no labels. Each line has a category and a label, for example Zone,R1.")
    return checked(groups)


@dataclass
class Labels:
    """The labels of one folder: the list to choose from, and what was chosen for each file.

    A file is known by its content (SHA-256), so a file that was renamed keeps its labels.
    """

    groups: Groups
    known: tuple[str, ...] = field(default=(), repr=False)  # names and numbers of the patients
    chosen: dict[str, Groups] = field(default_factory=dict, repr=False)  # content of a file -> group -> labels
    place: Path | None = field(default=None, repr=False)  # the private folder, once there is one
    unsaved: bool = False
    _when: dict[str, float] = field(default_factory=dict, repr=False)  # of each file, so that the newest one counts

    def of(self, digest: str) -> Groups:
        """The labels of a file, in the order of the list."""
        mine = self.chosen.get(digest, {})
        return {
            group: [label for label in [*labels, UNCLEAR] if label in mine[group]]
            for group, labels in self.groups.items()
            if mine.get(group)
        }

    def add(self, group: str, label: str) -> tuple[str, str]:
        """One more label, which all files can have from now on. Returns the group and the label as they are in the
        list: of another spelling of one that is there, that one."""
        group, label = " ".join(group.split()), neat(label)
        for text in (group, label):
            if reason := why_not(text, self.known):
                raise DataError(reason)
        group = next((each for each in self.groups if tidy(each) == tidy(group)), group)
        there = [*self.groups.get(group, []), UNCLEAR]
        if same := [each for each in there if tidy(each) == tidy(label)]:
            return group, same[0]
        if sum(map(len, self.groups.values())) >= MOST:
            raise DataError(f"The list has {MOST} labels already.")
        self.groups.setdefault(group, []).append(label)
        self.save()
        return group, label

    def choose(self, digest: str, group: str, label: str, on: bool, also: bool = False) -> None:
        """Give a file a label, or take it away. `also`: keep the other one of a group that takes one."""
        if label not in (*self.groups.get(group, ()), UNCLEAR) or group not in self.groups:
            raise LookupError
        mine = {name: [*labels] for name, labels in self.chosen.get(digest, {}).items()}
        now = [each for each in mine.get(group, []) if each != label]
        if on:
            # "Unclear" beside a label would say two things at once
            alone = label == UNCLEAR or takes_one(group) and not also
            now = [label] if alone else [*(each for each in now if each != UNCLEAR), label]
        mine[group] = now
        self.chosen[digest] = {name: labels for name, labels in mine.items() if labels}
        self._when[digest] = time.time()
        self.save()

    def remember(self, private: Path) -> None:
        """From now on, save every change in the private folder, and take over what was chosen before. Labels that no
        file has are not taken over: they may have been taken out of the list since."""
        self.place = private
        self.save(begins=True)

    def save(self, begins: bool = False) -> None:
        """Another tab may have written since, so of each file the newest labels count, and no new label is lost."""
        if self.place is None:
            return
        try:
            with locked(self.place / CHOSEN_LOCK, patience=2) as is_mine:
                self.unsaved = not is_mine
                if not is_mine:
                    return
                self._take_over(self.place / CHOSEN_FILE, only_used=begins)
                files = {digest: [self._when.get(digest, 0), self.chosen[digest]] for digest in self.chosen}
                with whole_or_nothing(self.place / CHOSEN_FILE) as file:
                    json.dump({"groups": self.groups, "files": files}, file)
        except OSError:
            self.unsaved = True

    def _take_over(self, path: Path, only_used: bool) -> None:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            files = {str(digest): (float(when), _groups(labels)) for digest, (when, labels) in saved["files"].items()}
            groups = _groups(saved["groups"])
        except (FileNotFoundError, ValueError, TypeError, KeyError, AttributeError):
            return
        for digest, (when, labels) in files.items():
            if when > self._when.get(digest, -1):
                self.chosen[digest], self._when[digest] = labels, when
        # What a file has must be in the list, also if another list was chosen since
        used = [(group, label) for labels in self.chosen.values() for group in labels for label in labels[group]]
        saved = [(group, label) for group in groups for label in groups[group]]
        added = [each for each in saved if (each in used if only_used else each[0] in self.groups)]
        for group, label in [*added, *used]:
            there = self.groups.setdefault(group, [])
            if label not in (*there, UNCLEAR):
                there.append(label)


def _groups(saved: object) -> Groups:
    return {str(group): [str(label) for label in labels] for group, labels in saved.items()}


def in_words(labels: Groups) -> str:
    """The labels of one file in a line."""
    return ", ".join(
        f"{group}: {label.lower()}" if label == UNCLEAR else label for group in labels for label in labels[group]
    )


def look_through(groups: Groups, files: dict[int, Groups]) -> list[str]:
    """What looks forgotten in the files of one exam, number of the file -> its labels.

    Nobody can see in a single picture that its label is that of the picture before. In the whole exam it shows: one
    zone is there twice, and another one is missing. Only exceptions are named: where every view has three loops, or
    where few of the views are used, neither says anything.
    """
    says = []
    if without := [n for n, labels in files.items() if not any(labels.values())]:
        says.append(f"No label: {_files(without)}.")
    for group, there in groups.items():
        if not takes_one(group):
            continue
        used = Counter(label for labels in files.values() for label in labels.get(group, []) if label != UNCLEAR)
        twice = [label for label in there if used[label] > 1]
        missing = [label for label in there if not used[label]]
        if len(used) < 3:
            continue
        if twice and 2 * len(twice) <= len(used):
            says += [
                f"{label} is used {used[label]} times: "
                f"{_files(n for n, labels in files.items() if label in labels.get(group, []))}."
                for label in twice
            ]
        if ALL_OF.search(group) and missing and 2 * len(missing) <= len(there):
            says.append(f"No file has {_and(missing)}.")
    return says


def _files(numbers: Iterable[int]) -> str:
    numbers = sorted(numbers)
    shown = [str(n) for n in numbers[:6]] + [f"{len(numbers) - 6} more"] * (len(numbers) > 6)
    return f"file{'s' * (len(numbers) > 1)} {_and(shown)}"


def _and(words: Sequence[str]) -> str:
    return " and ".join([*filter(None, [", ".join(words[:-1])]), words[-1]])


def read_labels(out_dir: Path) -> tuple[Groups, dict[str, tuple[str, Groups]]]:
    """What labels.csv of an earlier export says: the groups, and what `write_labels` gets as `files`."""
    try:
        header, *rows = csv.reader(io.StringIO(read_text(out_dir / LABELS_FILE)))
        if header[:2] != ["file", "patient"]:
            return {}, {}
        return {group: [] for group in header[2:]}, {
            name: (patient, {group: cell.split(BETWEEN) for group, cell in zip(header[2:], cells) if cell})
            for name, patient, *cells in rows
        }
    except (OSError, ValueError, csv.Error, DataError):  # none, or changed by hand so that nobody can read it
        return {}, {}


def write_labels(out_dir: Path, groups: Groups, files: dict[str, tuple[str, Groups]]) -> None:
    """Write labels.csv. `files`: name of the new file -> its patient and its labels."""
    path = out_dir / LABELS_FILE
    if not any(labels for _, labels in files.values()):
        path.unlink(missing_ok=True)  # it would speak of labels that a person has taken away
        return
    write_table(
        path,
        ("file", "patient", *groups),
        [
            {"file": name, "patient": patient, **{group: BETWEEN.join(labels) for group, labels in mine.items()}}
            for name, (patient, mine) in sorted(files.items())
        ],
    )
