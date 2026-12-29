"""The residual-identifier check of the de-identified files, in the background while the user continues."""

from __future__ import annotations

import threading
from pathlib import Path

from ultrasound_deidentification.originals import reason
from ultrasound_deidentification.privacy_check import Searched, find_patient_details
from ultrasound_deidentification.text_search import Stopped


class LastSearch:
    """Searches the de-identified files of a folder for residual identifiers, in the background. Starts immediately.

    `search_text`: whether it looks for text in the images, too. `searched`: see `find_patient_details`.
    """

    def __init__(self, folder: Path, search_text: bool = True, searched: Searched | None = None):
        self.folder, self.search_text, self.searched = folder, search_text, searched
        self.was_told = False  # whether a page has got the result
        self._progress, self._result, self._stopped = (0, 0), None, False
        threading.Thread(target=self._run, name="ultrasound_deidentification last search", daemon=True).start()

    def state(self) -> dict:
        """How far it is, and at the end what it has found, in words. `clean`: nothing."""
        clean, found = self._result or (False, "")
        self.was_told = self._result is not None
        done, total = self._progress
        return {"done": done, "total": total, "over": self.was_told, "clean": clean, "found": found}

    def stop(self) -> None:
        """The result is no longer needed."""
        self._stopped = True

    def _run(self) -> None:
        try:
            found = find_patient_details(
                self.folder, self._report, search_text=self.search_text, searched=self.searched
            )
            self._result = not found, str(found)
        except Stopped:
            pass
        except Exception as error:  # noqa: BLE001 - otherwise it is not reported, and the page waits forever
            again = "Repeat it with: ultrasound-deidentification check"
            self._result = False, f"The check ended early: {reason(error)}. {again}"

    def _report(self, done: int, total: int) -> None:
        if self._stopped:
            raise Stopped
        self._progress = done, total
