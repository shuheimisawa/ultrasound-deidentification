"""Which DICOM fields the files of a folder hold, by name only, so that a person sees what is removed."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from ultrasound_deidentification._slicer.dicom_header import OPTION_OF
from ultrasound_deidentification.originals import header_of, kind_of, quiet
from ultrasound_deidentification.privacy_check import PRIVATE, field_names, plain_name, what_happens


class HeaderFields:
    """Reads the headers of all files, in the background. Starts immediately. No value of a field leaves it.

    `kinds`: what `kind_of` has said about some of the files already, so that they are not opened for it again.
    """

    def __init__(self, files: Iterable[Path], kinds: Mapping[Path, str] | None = None):
        self._kinds = kinds or {}
        self._done, self._over, self._stopped = 0, False, False
        self._dicom, self._unread = 0, 0
        self._files: Counter[str] = Counter()  # DICOM name -> number of files with that field
        self._private: set[int] = set()  # the different private fields, which have no names
        threading.Thread(
            target=self._run, args=(files,), name="ultrasound_deidentification headers", daemon=True
        ).start()

    def state(self) -> dict:
        """How far it is, and at the end the fields. `option`: the choice that keeps a field, if there is one.
        `what`: what happens to it without that choice."""
        fields = [
            {
                "label": plain_name(name),
                "count": len(self._private) if name == PRIVATE else 1,
                "option": OPTION_OF.get(name),
                "what": what_happens(name),
            }
            for name in (sorted(self._files) if self._over else ())
        ]
        return {
            "done": self._done,
            "over": self._over,
            "dicom": self._dicom,
            "unread": self._unread,
            "fields": sorted(fields, key=lambda field: field["label"].lower()),
        }

    def stop(self) -> None:
        """The result is no longer needed."""
        self._stopped = True

    def _run(self, files: Iterable[Path]) -> None:
        with quiet:
            for path in files:
                if self._stopped:
                    return
                self._read(path)
                self._done += 1
        self._over = True

    def _read(self, path: Path) -> None:
        try:
            if (self._kinds[path] if path in self._kinds else kind_of(path)) != "DICOM":
                return
            header = header_of(path)
            names = field_names(header)
            private = {int(tag) for tag in header.keys() if tag.is_private and not tag.is_private_creator}
        except Exception:  # noqa: BLE001 - damaged files fail in many ways, and the review names each of them
            self._unread += 1
            return
        self._dicom += 1
        self._files.update(names if private else names - {PRIVATE})
        self._private |= private
