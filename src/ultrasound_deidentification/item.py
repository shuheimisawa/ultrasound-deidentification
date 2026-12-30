"""One file under review: the retained region, the text in it, and the decision of the reviewer."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ultrasound_deidentification._slicer.image_area import (
    CORNERS,
    SECOND,
    STRETCH,
    Corners,
    area_pixels,
    corners_to_fan,
    is_pointed,
    is_upright,
    is_upside_down,
    on_one_fan,
    rectangle_corners,
    with_tip,
)
from ultrasound_deidentification.files import AT_ONCE, DEFAULT_FPS
from ultrasound_deidentification.geometry import Fan
from ultrasound_deidentification.regions import Region
from ultrasound_deidentification.search import Found, unpacked
from ultrasound_deidentification.text_search import Box, beside

if TYPE_CHECKING:
    from ultrasound_deidentification._slicer.dicom_header import Place

TO_REVIEW, APPROVED, SKIPPED = "to review", "approved", "skipped"
# How far the search for text in a file is. OFF: text stays, as selected in Setup, so nobody searches for it
SEARCHING, SEARCHED, FAILED, OFF = "searching", "searched", "failed", "off"
# The shapes of the area to keep. The picture of a curved probe is a fan with a wide top and four corners. With a phased
# array, as for hearts, all beams start at one point: a pointed fan with three corners.
FAN, POINTED, RECTANGLE, WHOLE = "Fan", "Pointed fan", "Rectangle", "Whole image"
FANS, SHAPES = (FAN, POINTED), (FAN, POINTED, RECTANGLE, WHOLE)
# A line of text in a single frame disappears in an average, and dark letters also in the brightest value of all frames
BRIGHTEST, DARKEST = "brightest", "darkest"
CHOOSE = (
    "No ultrasound image was detected. Choose the retained region manually: curvilinear, sector, rectangle or full "
    "image."
)
TEXT_STAYS = (
    "Text was not searched for, and it stays, as selected in Setup. Check that no text in the retained region "
    "identifies anyone."
)
GLANCE = 800  # pixels: the longer side of a picture for looking at several files at once
MOVING = 640  # the same for a video that plays there
SMOOTH = 15  # about how many pictures it shows per second


@dataclass
class Item:
    """One file under review. Change it through the Session, so that an approval never outlives its area."""

    source: Path = field(repr=False)
    name: str  # of the clean copy, without extension
    kind: str
    shape: tuple[int, int]  # (H, W)
    n_frames: int
    corners: Corners | None  # None keeps the whole image
    text: dict[Box, list[int]]  # every box with text, and the frames that show it, counted from 0
    dark_text: list[Box] = field(default_factory=list)  # text that is invisible on a screen. It is always removed
    number: int = 0  # of the file in its folder, the same in every message
    fps: float = DEFAULT_FPS
    status: str = TO_REVIEW
    search: str = SEARCHED  # one of the four above
    kept_text: frozenset[Box] = frozenset()  # the text that a person wants to keep. All other text becomes black
    black_boxes: frozenset[Box] = frozenset()  # drawn by a person, black in every frame, whatever is in them
    undecided: bool = False  # nothing was recognized, so a person has to choose the area
    # The settings for all files: the area around the scan stays unless a person decides otherwise, or text stays
    keeps_outside: bool = False
    keeps_text: bool = False
    folder: str = field(default="", repr=False)  # inside the output folder, chosen when the copies are written
    kept_name: str = field(default="", repr=False)  # original file name without extension, if it is to stay
    scanner: dict[str, str] = field(default_factory=dict, repr=False)  # maker and model, if they look like it
    _place: Place | None = field(default=None, repr=False)  # of a DICOM picture in its exam
    # SHA-256 of files that had its place before, and were no longer approved
    _withdrawn: list[str] = field(default_factory=list, repr=False)
    _patient: str = field(default="", repr=False)  # what identifies the patient in the source
    _person: str = field(default="", repr=False)  # name and birth date
    _born: str = field(default="", repr=False)  # the birth date alone, as the header has it
    _issuer: str = field(default="", repr=False)  # who gave out the patient ID
    _people: tuple[str, str] = field(default=("", ""), repr=False)  # see `dicom_header.people`
    _digest: str = field(default="", repr=False)
    _at: int | None = field(default=None, repr=False)  # its number in the session, once it is there
    # The pictures, as long as the search for text needs them. To show them, the file need not be opened a
    # second time
    _open: Callable[[], np.ndarray | None] = field(default=lambda: None, repr=False)
    _glance: bytes = field(default=b"", repr=False)  # see `at_a_glance`
    _stamp: tuple[int, ...] = field(default=(), repr=False)  # of the source, see `originals.stamp`
    _fan: Corners | None = field(default=None, repr=False)  # the last one, in case another shape is tried first
    _found: Found | None = field(default=None, repr=False)
    _found_is_saved: bool = field(default=False, repr=False)
    _notes: list[str] = field(default_factory=list, repr=False)
    _decided: float = field(default=0.0, repr=False)  # when, in seconds, so that the newer of two decisions counts
    _was_black: str = field(default="", repr=False)  # `black_text` when it was approved, `packed`
    _elsewhere: dict = field(default_factory=dict, repr=False)  # decisions under other settings, see `session.Setting`
    _colour: bool = field(default=False, repr=False)  # whether its frames are RGB
    _read: list = field(default_factory=list, repr=False)  # its places with text, see `label_reader.read`, for labels

    @property
    def notes(self) -> list[str]:
        """What a person cannot see in the picture, and what is missing before they can approve it."""
        return [CHOOSE] * self.undecided + [TEXT_STAYS] * self.keeps_text + self._notes

    @property
    def is_settled(self) -> bool:
        """Whether it is known which text becomes black: what a search has found, or none if nobody searches."""
        return self.search in (SEARCHED, OFF)

    @property
    def text_may_stay(self) -> bool:
        """Whether the copy must not say that its picture is free of names: text stays that was detected, or a setting
        leaves more in it than usual."""
        return self.keeps_text or self.keeps_outside and self.corners is None or bool(self.text_that_stays())

    @property
    def patient(self) -> str:
        """The new name of the patient."""
        return self.name.split("_")[0]

    @property
    def new_file(self) -> str:
        """Path of the clean copy inside the output folder."""
        ending = {"DICOM": ".dcm", "video": ".avi", "photo": ".png"}[self.kind]
        return f"{self.folder}/{self.kept_name or self.name}{ending}".lstrip("/")

    @property
    def keep(self) -> np.ndarray:
        """Pixels that stay, bool (H, W). Everything else becomes black in every frame."""
        return np.zeros(self.shape, bool) if self.undecided else self.kept_with(self.corners)

    @property
    def area(self) -> np.ndarray:
        """The pixels inside the corners, with their text, bool (H, W). Read only: the array is shared."""
        return _area(_fixed(self.corners), self.shape)

    def kept_with(self, corners: Corners | None) -> np.ndarray:
        """Pixels that would stay with these corners: the area without its text, unless a person wants to keep that, and
        without the boxes that a person has drawn."""
        area = _area(_fixed(corners), self.shape)
        return area & ~self._black_text(area)

    def black_text(self) -> np.ndarray:
        """Pixels of all text that becomes black, and of the boxes that a person has drawn, bool (H, W), inside the area
        or not."""
        return self._black_text(np.zeros(self.shape, bool) if self.undecided else self.area)

    def _black_text(self, area: np.ndarray) -> np.ndarray:
        black = np.zeros(self.shape, bool)
        marked = unpacked(self._found.marked if self._found else "", self.shape)
        for x0, y0, x1, y1 in self.text.keys() - self.kept_text:
            part = marked[y0:y1, x0:x1]
            # The whole box, if nothing says where its text is
            black[y0:y1, x0:x1] |= beside(part, area[y0:y1, x0:x1]) if part.any() else True
        for x0, y0, x1, y1 in (*self.dark_text, *self.black_boxes):  # also over text that a person keeps
            black[y0:y1, x0:x1] = True
        return black

    def shows_more(self) -> bool:
        """Whether text stays that was black when a person approved the file."""
        return bool((self.keep & unpacked(self._was_black, self.shape)).any())

    @property
    def area_shape(self) -> str | None:
        """One of SHAPES. None as long as none was chosen."""
        if self.undecided:
            return None
        if self.corners is None:
            return WHOLE
        if all(self.corners[up][0] == self.corners[low][0] for up, low in (CORNERS[::2], CORNERS[1::2])):
            return RECTANGLE
        return POINTED if self.corners["upper_left"] == self.corners["upper_right"] else FAN

    @property
    def has_two(self) -> bool:
        """Whether the area is that of two pictures beside each other."""
        return bool(self.corners) and SECOND in self.corners

    @property
    def upside_down(self) -> bool:
        """Whether it is a fan with the probe at the lower end."""
        return self.area_shape in FANS and is_upside_down(self.corners)

    @property
    def fan(self) -> Fan | None:
        """Where the beams start and end. None if there are none, if they are those of two pictures, if the file was
        stretched, so that the beams are not equally long, or if the fan is so narrow that a rectangle is kept."""
        is_plain = self.area_shape in FANS and not self.has_two and STRETCH not in self.corners
        return corners_to_fan(self.corners) if is_plain and not is_upright(self.corners) else None

    @property
    def region(self) -> Region:
        """The region for `regions.csv`. A fan so narrow that a rectangle is kept is called a rectangle there."""
        shape = RECTANGLE if self.corners and is_upright(self.corners) else self.area_shape or WHOLE
        return Region(self.shape[1], self.shape[0], shape.lower(), self.corners)

    def moved(self, corner: str, x: float, y: float) -> Corners:
        """The corners after one of them was moved. A rectangle stays a rectangle, and a fan a fan.

        The tip of a pointed fan has both upper names, and moves as one. Upper corners that meet become a tip. A second
        picture keeps its distance, and is moved by its upper right corner, which is called SECOND here.
        """
        if corner == SECOND:
            right, top = self.corners["upper_right"]
            return {**self.corners, SECOND: (x - right, y - top)}
        if self.area_shape == POINTED and corner.startswith("upper"):
            return on_one_fan({**self.corners, "upper_left": (x, y), "upper_right": (x, y)})
        if self.area_shape != RECTANGLE:
            corners = on_one_fan({**self.corners, corner: (x, y)}, corner.split("_")[1])
            return with_tip(corners) if is_pointed(corners, self.shape) else corners
        (left, top), (right, bottom) = self.corners["upper_left"], self.corners["lower_right"]
        left, right = (x, right) if corner.endswith("left") else (left, x)
        top, bottom = (y, bottom) if corner.startswith("upper") else (top, y)
        second = {SECOND: self.corners[SECOND]} if self.has_two else {}
        return rectangle_corners(left, top, right, bottom) | second

    def text_inside(self) -> list[Box]:
        """Boxes with text that lie in the area, or reach into it. A person can choose to keep them."""
        area = np.zeros(self.shape, bool) if self.undecided else self.area
        return [(x0, y0, x1, y1) for x0, y0, x1, y1 in self.text if area[y0:y1, x0:x1].any()]

    def text_that_stays(self) -> list[Box]:
        """Those of them that a person wants to keep."""
        return [box for box in self.text_inside() if box in self.kept_text]


def _fixed(corners: Corners | None) -> tuple | None:
    return None if corners is None else tuple((name, tuple(point)) for name, point in corners.items())


@lru_cache(maxsize=8)  # at most 8 pictures of one bit per pixel
def _area(corners: tuple | None, shape: tuple[int, int]) -> np.ndarray:
    # A fan takes 20 ms to draw, and one answer of the page asks for the same one up to three times
    area = area_pixels(None if corners is None else dict(corners), shape)
    area.flags.writeable = False
    return area


def borders(keep: np.ndarray) -> list[np.ndarray]:
    """The borders of the kept pixels, holes included, as closed lines (N, 2) of (x, y). Pixel 0 goes from 0 to 1."""
    # Enlarged first: the line then runs along the outer edge of the border pixels and not through their middle
    fine = np.pad(np.repeat(np.repeat(keep.astype(np.uint8), 2, 0), 2, 1), 1)
    lines, _ = cv2.findContours(fine, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [(cv2.approxPolyDP(line, 0.8, True)[:, 0] - 0.5) / 2 for line in lines if len(line) > 3]


def overview(frames: np.ndarray, view: str) -> np.ndarray:
    """All frames in one picture, so that text that shows for a moment can be seen: BRIGHTEST or DARKEST."""
    if view == BRIGHTEST:
        return frames.max(axis=0)
    # Bright letters of a single frame are in the brightest value of all frames, dark ones only in the darkest. That
    # picture is dim, so the contrast is raised in each part of it.
    darkest = frames.min(axis=0)
    darkest = darkest.max(axis=2) if darkest.ndim == 3 else darkest
    return cv2.createCLAHE(clipLimit=4, tileGridSize=(8, 8)).apply(darkest)


def at_a_glance(picture: np.ndarray, longest: int = GLANCE) -> bytes:
    """A small JPEG of a gray or RGB picture. It is made while the file is open anyway and stays in the memory, about
    50 KB each, so that several files can be on the screen at once without waiting."""
    scale = min(1, longest / max(picture.shape[:2]))
    size = [max(1, round(side * scale)) for side in picture.shape[1::-1]]
    small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR) if small.ndim == 3 else small
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def brightest_of(glance: bytes) -> np.ndarray:
    """The small picture that `at_a_glance` has made, as the search for the area wants it: uint8 (H, W)."""
    return cv2.imdecode(np.frombuffer(glance, np.uint8), cv2.IMREAD_COLOR).max(axis=2)


def small_video(frames: np.ndarray, fps: float) -> tuple[list[bytes], float]:
    """A video in small JPEGs, and how many of them to show per second. For looking at several files at once.

    A fast video gets fewer pictures than it has frames. Each then shows the brightest values of two or more frames that
    follow each other, so that no frame is left out: a name may be on one single frame.
    """
    each = max(1, round(fps / SMOOTH))
    with ThreadPoolExecutor(AT_ONCE) as pool:
        pictures = pool.map(
            lambda t: at_a_glance(frames[t : t + each].max(axis=0) if each > 1 else frames[t], MOVING),
            range(0, len(frames), each),
        )
        return list(pictures), fps / each
