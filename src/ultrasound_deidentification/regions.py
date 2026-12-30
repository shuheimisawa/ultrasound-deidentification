"""The table `regions.csv`: which part of each copy is ultrasound image, for annotation and for training models.

`fans.csv` holds only plain fans, as angles and radii. This table has a line for every copy, whatever the shape of its
region. In Python, a line becomes a mask, which says of each pixel whether it belongs to the region:

    from ultrasound_deidentification.regions import read_regions

    regions = read_regions("clean_files/regions.csv")
    mask = regions["patient482913_1f0c9a7e.png"].mask()  # bool (H, W)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ultrasound_deidentification._slicer.image_area import CORNERS, SECOND, STRETCH, WINDOW, Corners, area_pixels
from ultrasound_deidentification.tables import read_rows, write_table

REGIONS_FILE = "regions.csv"
SHAPES = ("fan", "pointed fan", "rectangle", "whole image")
WHOLE = SHAPES[-1]
# The points of a region, and the columns of their x and y. Those of the last two are empty in most lines
POINTS = {name: (f"{name}_x", f"{name}_y") for name in (*CORNERS, *WINDOW, SECOND)}
REGION_COLUMNS = ("file", "width", "height", "shape", *(column for pair in POINTS.values() for column in pair), STRETCH)


@dataclass(frozen=True)
class Region:
    """The region of one copy, as a person approved it."""

    width: int  # of the image, in pixels
    height: int
    shape: str  # one of SHAPES
    corners: Corners | None  # see `_slicer/image_area.py`. None for the whole image

    def mask(self) -> np.ndarray:
        """Whether each pixel belongs to the region, bool (H, W). Text inside the region counts as part of it, also
        where it was set to black, and so does what a person covered with a black box."""
        return area_pixels(self.corners, (self.height, self.width))


def write_regions(path: Path, regions: dict[str, Region]) -> None:
    """Write regions.csv: one line for each file, in pixels."""
    write_table(path, REGION_COLUMNS, [_as_row(file, region) for file, region in sorted(regions.items())])


def read_regions(path: str | Path) -> dict[str, Region]:
    """The regions of a folder: file as the table names it -> region. Lines without a usable region are passed over."""
    header, rows = read_rows(Path(path)) if Path(path).exists() else ([], [])
    regions = {}
    for row in rows if set(REGION_COLUMNS) <= set(header) else ():
        try:
            regions[row["file"]] = _from_row(row)
        except ValueError:
            continue
    return regions


def _as_row(file: str, region: Region) -> dict[str, object]:
    row = {"file": file, "width": region.width, "height": region.height, "shape": region.shape}
    for name, point in (region.corners or {}).items():
        if name == STRETCH:
            row[STRETCH] = f"{point[0]:.6f}"
        else:
            row |= {column: f"{value:.3f}" for column, value in zip(POINTS[name], point)}
    return row


def _from_row(row: dict[str, str]) -> Region:
    width, height, corners = int(row["width"]), int(row["height"]), {}
    for name, columns in POINTS.items():
        if any(cells := [row[column] for column in columns]):
            corners[name] = tuple(map(float, cells))
    if row[STRETCH]:
        corners[STRETCH] = float(row[STRETCH]), 1.0
    is_whole = row["shape"] == WHOLE
    if (
        row["shape"] not in SHAPES
        or min(width, height) < 1
        or not all(math.isfinite(value) for point in corners.values() for value in point)
        or corners.get(STRETCH, (1.0,))[0] <= 0
        or (bool(corners) if is_whole else not set(CORNERS) <= corners.keys())
        or len(corners.keys() & set(WINDOW)) == 1
    ):
        raise ValueError("not a region")
    return Region(width, height, row["shape"], None if is_whole else corners)
