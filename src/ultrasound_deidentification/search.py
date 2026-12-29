"""Automatic detection of the text and the scan region in a file, and the storage of its results.

Detection is most of the work when a folder is opened. Its results are therefore saved in the private folder, by the
checksum of the file.
"""

from __future__ import annotations

import base64
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ultrasound_deidentification import find_area, fit_area, geometry, text_search, whole_top
from ultrasound_deidentification._slicer import image_area
from ultrasound_deidentification._slicer.image_area import Corners, names_in
from ultrasound_deidentification.tables import Ledger
from ultrasound_deidentification.text_search import Box
from ultrasound_deidentification.who_is_who import digest_of

FOUND_FILE = "PRIVATE_found.json"


@dataclass
class Found:
    """What was found in a file."""

    # Every box with text, and the frames that show it, counted from 0. None if nobody has searched for text: that must
    # never pass for a file without any
    text: dict[Box, list[int]] | None
    area: Corners | None  # by the network of `find_area`
    marked: str = ""  # the pixels of the text itself inside the boxes, `packed`


def fingerprint() -> str:
    """Changes with everything that can change what is found in a file."""
    used = [module.__file__ for module in (text_search, find_area, fit_area, whole_top, image_area, geometry)]
    used += [text_search.MODEL, find_area.MODEL]
    used += [Path(__file__).with_name(name) for name in ("files.py", "reel.py", "decoder.py")]  # how a file is decoded
    return " ".join([cv2.__version__, *(digest_of(Path(path)) for path in used if Path(path).exists())])


def found_before(private: Path) -> dict[str, Found]:
    """What the same search found and saved in this private folder: SHA-256 of the file -> text and area."""
    try:
        saved, later = Ledger(private / FOUND_FILE).read()
        search, all_found = fingerprint(), {}
        if saved["search"] != search:
            return {}
        for each in (saved, *later):
            all_found |= each["found"] if each["search"] == search else {}  # another version may have added its own
        return {
            digest: Found(
                None if found["text"] is None else {tuple(box): frames for box, frames in found["text"]},
                corners_from(found["area"]),
                found["marked"],
            )
            for digest, found in all_found.items()
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}  # then everything is searched again


def remember(private: Path, found: dict[str, Found]) -> None:
    """Save what was found: SHA-256 of the file -> text, its pixels, and area. Nothing else stays saved."""
    Ledger(private / FOUND_FILE).write(_as_text(found))


def remember_more(private: Path, found: dict[str, Found]) -> None:
    """Save this beside what `remember` or an earlier session has saved with the same search."""
    Ledger(private / FOUND_FILE).add(_as_text(found))


def _as_text(found: dict[str, Found]) -> str:
    as_lists = {
        digest: {**vars(each), "text": None if each.text is None else list(each.text.items())}
        for digest, each in found.items()
    }
    return json.dumps({"search": fingerprint(), "found": as_lists})


def packed(pixels: np.ndarray) -> str:
    """Pixels, bool (H, W), as a short text: some hundred bytes for the lines of text on a screen."""
    return base64.b64encode(zlib.compress(np.packbits(pixels), 1)).decode()


def unpacked(text: str, shape: tuple[int, int]) -> np.ndarray:
    """The pixels again. None of them is True if there is no text."""
    if not text:
        return np.zeros(shape, bool)
    bits = np.frombuffer(zlib.decompress(base64.b64decode(text)), np.uint8)
    return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).view(bool)


def corners_from(saved: dict[str, list[float]] | None) -> Corners | None:
    """Corners as they are after they were saved as JSON."""
    if saved is None:
        return None
    corners = {name: tuple(map(float, saved[name])) for name in names_in(saved)}
    if any(len(point) != 2 or not all(map(math.isfinite, point)) for point in corners.values()):
        raise ValueError("a corner is not two numbers")  # the file is damaged
    return corners
