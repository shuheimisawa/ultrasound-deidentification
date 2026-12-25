"""The JSON file that SlicerUltrasound keeps beside a DICOM file: where the picture is, and what was drawn on it.

Read from the originals, so that an area that was already set in its module Anonymize Ultrasound does not have to be
set again.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from ultrasound_deidentification._slicer.image_area import Corners, fan_corners, is_pointed, rectangle_corners, with_tip
from ultrasound_deidentification.config import Fan
from ultrasound_deidentification.geometry import WIDEST

FIELDS = set(
    """SOPInstanceUID GrayscaleConversion mask_type angle1 angle2 center_rows_px center_cols_px radius1 radius2
    image_size_rows image_size_cols rectangle_left rectangle_right rectangle_top rectangle_bottom AnnotationLabels
    labels frame_annotations frame_number coordinate_space pleura_lines b_lines rater line points""".split()
)
# What a text may be without having been typed by a person. 2.25. begins the numbers that this package gives out.
FIXED = {
    "mask_type": "fan|rectangle",
    "coordinate_space": "LPS|RAS",
    "SOPInstanceUID": r"2\.25\.[0-9]{30,39}",
    "frame_number": "[0-9]{1,6}",
}


def _all_values(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # JSON allows a name twice, and Python would pass over the first value without a word
    fields: dict[str, object] = {}
    for name, value in pairs:
        fields[name] = [fields[name], value] if name in fields else value
    return fields


def texts_in(path: Path) -> list[str] | None:
    """Names of the fields that hold typed text, such as labels. None if this is another kind of file."""
    try:
        fields = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_all_values)
        if not isinstance(fields, dict) or "mask_type" not in fields and "frame_annotations" not in fields:
            return None
        found: list[str] = []
        waiting: list[tuple[str, object]] = [("", fields)]
        while waiting:
            name, value = waiting.pop()
            if isinstance(value, dict):
                # A name that is not known here is text, too
                found += ["other fields"] * (not value.keys() <= FIELDS)
                waiting += value.items()
            elif isinstance(value, list):
                waiting += [(name, each) for each in value]
            elif isinstance(value, str) and not re.fullmatch(FIXED.get(name, ""), value):
                found.append(name)
        return sorted(set(found))
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return None


def read_area(scan: Path, shape: tuple[int, int]) -> Corners | None:
    """The area that was set for a file in SlicerUltrasound, or None. The file beside it can also be about
    something else, so everything that does not fit the picture is passed over."""
    path = scan.with_suffix(".json")
    try:
        if path.stat().st_size > 50e6:
            return None
        fields = json.loads(path.read_text(encoding="utf-8"))
        if fields["mask_type"] == "rectangle":
            left, right, top, bottom = (
                float(fields[f"rectangle_{side}"]) for side in ("left", "right", "top", "bottom")
            )
            # Its right and bottom are the first column and row that no longer belong to the area
            fits = 0 <= left < right - 1 <= shape[1] and 0 <= top < bottom - 1 <= shape[0]
            return rectangle_corners(left, top, right - 1, bottom - 1) if fits else None
        if fields["mask_type"] != "fan" or (fields["image_size_rows"], fields["image_size_cols"]) != tuple(shape):
            return None
        right, left = sorted((float(fields["angle1"]), float(fields["angle2"])))
        fan = Fan(
            float(fields["center_cols_px"]),
            float(fields["center_rows_px"]),
            math.radians(90 - left),
            math.radians(90 - right),
            float(fields["radius1"]),
            float(fields["radius2"]),
        )
        numbers = (fan.apex_x, fan.apex_y, fan.r_max)
        fits = (
            0 < fan.opening < WIDEST and 0 <= fan.r_min < fan.r_max and all(abs(n) < 20 * max(shape) for n in numbers)
        )
        if not fits:
            return None
        corners = fan_corners(fan)
        return with_tip(corners) if is_pointed(corners, shape) else corners
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None
