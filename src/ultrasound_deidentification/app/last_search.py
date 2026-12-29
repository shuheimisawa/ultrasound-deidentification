"""The residual-identifier check of the de-identified files, in the background while the user continues."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path

from ultrasound_deidentification import known_patients
from ultrasound_deidentification.originals import reason
from ultrasound_deidentification.privacy_check import Searched, find_patient_details
from ultrasound_deidentification.search import fingerprint
from ultrasound_deidentification.tables import whole_or_nothing
from ultrasound_deidentification.text_search import Stopped
from ultrasound_deidentification.who_is_who import as_recorded, recorded_place

CHECKED_FILE = "PRIVATE_checked.json"  # in the private folder
# Beside the known patients, what the checks of all input folders have found: with 20,000 copies of others in the output
# folder, searching them again for 20 new files takes five minutes on a graphics card, and hours without one
EVERY_CHECK = "PRIVATE_checked_copies.json"
AT_MOST = 200_000  # results in it, the newest, which are 15 MB
NOW_AND_THEN = 30  # seconds between two times that it is saved


class Checked:
    """What the checks have found in the images of the copies, and which check has not told its result yet.

    It is in the private folder of the input `folder`, so that it holds after the app was closed: a check that was cut
    off goes on where it was, and does not pass for one without findings.
    """

    def __init__(self, folder: Path, private: Path):
        self.folder, self.path = folder, private / CHECKED_FILE
        self.every = known_patients.known_patients_file().with_name(EVERY_CHECK)
        self._from_others = _found_in(self.every)[0]
        self.searched: Searched = {**self._from_others}
        self.open: dict | None = None  # the check without a result: the output folder, and whether it looks for text
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError, AttributeError):  # or it begins anew
            found, saved = _found_in(self.path)
            self.searched |= found
            if saved["open"]:
                self.open = {"folder": str(saved["open"]["folder"]), "text": saved["open"]["text"] is True}

    def begin(self, out_dir: Path, search_text: bool) -> None:
        self.open = {"folder": as_recorded(out_dir, self.folder), "text": search_text}
        self.save()

    def end(self) -> None:
        """A person has got the result."""
        self.open = None
        self.save()
        every = _found_in(self.every)[0] | self.searched
        _save_as(self.every, dict(list(every.items())[-AT_MOST:]), only_mine=True)

    def save(self) -> None:
        mine = {name: each for name, each in list(self.searched.items()) if name not in self._from_others}
        _save_as(self.path, mine, self.open)

    def unfinished(self) -> tuple[Path, bool] | None:
        """The output folder of the check without a result, if it is still there, and whether it looked for text."""
        place = recorded_place(self.open["folder"], self.folder) if self.open else None
        return (place, self.open["text"]) if place and place.is_dir() else None


def _found_in(path: Path) -> tuple[Searched, dict]:
    """What was found by the present search, and all that the file holds."""
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError, AttributeError):  # or it begins anew
        saved = json.loads(path.read_text("utf-8"))
        found = saved["found"].items() if saved["search"] == fingerprint() else ()
        return {
            tuple(name.split(" ", 1)): [(str(what), str(where)) for what, where in each] for name, each in found
        }, saved
    return {}, {}


def _save_as(path: Path, searched: Searched, unfinished: dict | None = None, only_mine: bool = False) -> None:
    found = {" ".join(name): each for name, each in searched.items()}
    with contextlib.suppress(OSError):  # the check itself does not depend on it
        with whole_or_nothing(path, only_mine=only_mine) as file:
            file.write(json.dumps({"search": fingerprint(), "found": found, "open": unfinished}))


class LastSearch:
    """Searches the de-identified files of a folder for residual identifiers, in the background. Starts immediately.

    `search_text`: whether it looks for text in the images, too. `checked`: where it remembers what it has found.
    `numbers`: see `find_patient_details`. `earlier`: a check of another folder that is not over. This one waits for it,
    and tells both results.
    """

    def __init__(
        self,
        folder: Path,
        search_text: bool = True,
        checked: Checked | None = None,
        numbers: dict[str, int] | None = None,
        earlier: LastSearch | None = None,
    ):
        self.folder, self.search_text, self.checked, self.numbers = folder, search_text, checked, numbers
        self.earlier = earlier
        self.was_told = False  # whether a page has got the result
        self._progress, self._result, self._stopped, self._saved_at = (0, 0), None, False, time.monotonic()
        if checked:
            checked.begin(folder, search_text)
        self._thread = threading.Thread(target=self._run, name="ultrasound_deidentification last search", daemon=True)
        self._thread.start()

    def state(self) -> dict:
        """How far it is, and at the end what it has found, in words. `clean`: nothing. `text`: whether it has looked
        for text in all images."""
        if self.earlier and not self.earlier._result:
            return self.earlier.state()
        done, total = self._progress
        if not self._result:
            return {"done": done, "total": total, "over": False, "clean": False, "found": "", "text": self.search_text}
        clean, found = self._result
        if self.earlier:
            before = self.earlier.state()
            clean, found = (
                clean and before["clean"],
                f"{self.earlier.folder}\n{before['found']}\n\n{self.folder}\n{found}",
            )
        if not self.was_told and self.checked:
            self.checked.end()
        self.was_told = True
        text = self.search_text and (not self.earlier or self.earlier.search_text)
        return {"done": done, "total": total, "over": True, "clean": clean, "found": found, "text": text}

    def stop(self, and_earlier: bool = True) -> None:
        """No more of it now, such as at the end of the app. What it has found so far is remembered."""
        if self.earlier and and_earlier:
            self.earlier.stop()
        self._stopped = True
        if self.checked and not self.was_told:
            self.checked.save()

    def _run(self) -> None:
        if self.earlier:
            self.earlier._thread.join()
        try:
            found = find_patient_details(
                self.folder,
                self._report,
                search_text=self.search_text,
                searched=self.checked.searched if self.checked else None,
                numbers=self.numbers,
            )
            self._result = not found, str(found)
        except Stopped:
            pass
        except Exception as error:  # otherwise it is not reported, and the page waits forever
            again = "Repeat it with: ultrasound-deidentification check"
            self._result = False, f"The check ended early: {reason(error)}. {again}"

    def _report(self, done: int, total: int) -> None:
        if self._stopped:
            raise Stopped
        self._progress = done, total
        if self.checked and time.monotonic() - self._saved_at > NOW_AND_THEN:
            self.checked.save()
            self._saved_at = time.monotonic()
