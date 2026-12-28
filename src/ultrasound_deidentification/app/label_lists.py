"""The lists of labels that a person has made or changed on the front page. They are kept in the settings folder of the
user, so that a list is made once and not for every folder of scans. They hold labels only, nothing about any scan."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.labels import LONGEST, STARTERS, Groups, checked, tidy
from ultrasound_deidentification.tables import whole_or_nothing

OWN = "My list"
EMPTY: Groups = {"Label": []}  # one group, because most people need no more
MANY = 12  # lists


def settings_file() -> Path:
    """Where programs keep their settings on this system."""
    home = Path.home()
    if sys.platform == "win32":
        folder = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        folder = home / "Library" / "Application Support"
    else:
        folder = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    return folder / "ultrasound-deidentification" / "labels.json"


class LabelLists:
    """All lists to choose from, by name: those that come with the program, `OWN`, and others that were imported."""

    def __init__(self) -> None:
        self._lock, self._changed, self.last = threading.Lock(), {}, OWN
        try:
            saved = json.loads(settings_file().read_text(encoding="utf-8"))
            self._changed = {str(name): _checked(groups) for name, groups in saved["lists"].items()}
            self.last = str(saved["last"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError, DataError):
            pass  # none yet, or changed by hand so that nobody can read it: the lists of the program are there
        if self.last not in self.names():
            self.last = OWN

    def names(self) -> list[str]:
        return [*STARTERS, OWN, *(name for name in self._changed if name not in (*STARTERS, OWN))]

    def get(self, name: str) -> Groups:
        """A copy of this list. A LookupError if there is none."""
        if name not in self.names():
            raise LookupError
        groups = self._changed.get(name) or STARTERS.get(name) or EMPTY
        return {group: [*labels] for group, labels in groups.items()}

    def as_shown(self) -> list[dict]:
        """For the page. `undo`: whether it can be set back to how it came with the program, or be taken away."""
        return [
            {
                "name": name,
                "groups": as_list(self.get(name)),
                "own": name not in STARTERS,
                "undo": "" if name not in self._changed or name == OWN else "reset" if name in STARTERS else "remove",
            }
            for name in self.names()
        ]

    def change(self, name: str, groups: Groups | None) -> None:
        """Save a list. None: as it came with the program, or gone if it did not come with it."""
        name = " ".join(name.split())[:LONGEST] or OWN
        with self._lock:
            if groups is None or groups == STARTERS.get(name):
                self._changed.pop(name, None)
            elif name not in self.names() and len(self._changed) >= MANY:
                raise DataError(f"There are {MANY} lists already. Remove one first.")
            else:
                self._changed[name] = _checked(groups)
            self.last = name if name in self.names() else OWN
            self._save()

    def choose(self, name: str) -> None:
        """Show this list first the next time."""
        if name not in self.names():
            raise LookupError
        with self._lock:
            self.last = name
            self._save()

    def learn(self, name: str, group: str, label: str) -> None:
        """A label was added during a review, so the next one has it as well."""
        if name not in self.names():
            return
        groups = self.get(name)
        there = groups.setdefault(next((each for each in groups if tidy(each) == tidy(group)), group), [])
        if tidy(label) not in map(tidy, there):
            there.append(label)
            self.change(name, groups)

    def _save(self) -> None:
        try:
            place = settings_file()
            place.parent.mkdir(parents=True, exist_ok=True)
            with whole_or_nothing(place) as file:
                json.dump({"last": self.last, "lists": self._changed}, file)
        except OSError:
            pass  # they are kept until the program ends


def _checked(groups: Groups) -> Groups:
    """A list needs a group, or nothing could be added to it."""
    return checked({str(group): [*labels] for group, labels in groups.items()}) or dict(EMPTY)


def as_list(groups: Groups) -> list[dict]:
    """For the page: JavaScript puts names such as 1 and 2 before all others."""
    return [{"name": name, "labels": labels} for name, labels in groups.items()]
