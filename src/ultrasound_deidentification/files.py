"""Reads images and videos from single files: DICOM, NIfTI, and common image and video formats."""

from __future__ import annotations

import contextlib
import ctypes
import io
import math
import struct
from collections.abc import Callable, Generator, Iterable, Iterator, MutableSequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps, TiffImagePlugin

from ultrasound_deidentification.config import CORES
from ultrasound_deidentification.decoder import decoded_together

if TYPE_CHECKING:  # pydicom and nibabel are opened only when they are needed
    from nibabel.spatialimages import SpatialImage
    from pydicom.dataset import Dataset
    from pydicom.uid import UID


Came = Callable[[np.ndarray], None]  # see `read_dicom`
DICOM_TYPES = (".dcm", ".dicom")
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".nii", ".nii.gz", *DICOM_TYPES)
VIDEO_TYPES = (".mp4", ".avi", ".gif", ".mov", ".mkv", ".wmv", ".m4v", ".mpg", ".mpeg", ".webm")
AT_ONCE = min(8, math.ceil(CORES))  # files that are read or written at the same time
DEFAULT_FPS = 20.0  # used when a file does not say
SLOWEST, FASTEST = 0.1, 1000  # frames per second; outside of this, the entry in a DICOM file is wrong
PIXEL_MM = 0.0005, 10  # the smallest and largest size of a pixel in mm; any other number there means something else
LARGEST = 1 << 26  # pixels of a photo: far more than any scanner makes, but damaged files can claim billions
WHITE_LEVELS = (1, 255, 1023, 4095, 65535)  # fractions, 8, 10, 12 and 16 bits
FRAME_TIME, FRAME_TIME_VECTOR = 0x00181063, 0x00181065  # DICOM fields: one time between all frames, or one for each
# What the frames of a video count: these two or, against the standard, CineRate and RecommendedDisplayFrameRate
COUNT_TIME = {FRAME_TIME, FRAME_TIME_VECTOR, 0x00180040, 0x00082144}
CUT_OFF = (
    "The file should contain {} frames, but only {} could be read. It was probably truncated during copying: "
    "compare it with the original."
)
MORE_FRAMES = "The file contains {} frames, but its header specifies {}. The remaining frames are omitted."
SIZE_MARKS = {*range(0xC0, 0xD0), 0xF7} - {0xC4, 0xC8, 0xCC}  # of the part of a JPEG or JPEG-LS picture with its size
USUAL_NAMES = {"L": ([0], [1]), "RGB": ([0, 1, 2], [1, 2, 3])}  # of the parts of a JPEG picture, by Pillow's mode
# Programs that decode the frames of one file at the same time, where only GDCM can do it: each frame takes it long
PROGRAMS = min(4, max(1, int(CORES) // 4))
FEW = 8  # frames, for which a second program is not worth its start


# OpenCV's threads share the work on one picture, which is mostly that of the networks, while `text_search.NETWORKS`
# pictures are searched at the same time. With four threads, 20 scans are opened and searched in two thirds of the time
# on 4 and on 8 cores, for a quarter more processor time. Two cores are busy without them. More than four gain nothing,
# and with less processor time than threads they lose: under a limit of one core's time, 20 scans took 39 to 52 s in
# place of 30 s.
cv2.setNumThreads(4 if CORES >= 4 else 0)
# On Linux, the C library keeps memory that was given back, for later. After the first pictures, it does so with blocks
# of up to 32 MB, which held 0.5 GB more than was in use. With this fixed limit, those above 4 MB go back at once.
with contextlib.suppress(OSError, AttributeError):  # other systems have another library
    ctypes.CDLL("libc.so.6").mallopt(-3, 4 << 20)  # -3: M_MMAP_THRESHOLD


def give_back_memory() -> None:
    """Return to the system what earlier work has freed. After a few folders in one session, the C library of Linux
    held up to 400 MB more than was in use, in small blocks."""
    with contextlib.suppress(OSError, AttributeError):  # other systems have another library
        ctypes.CDLL("libc.so.6").malloc_trim(0)


class DataError(ValueError):
    """The data cannot be used as it is. The message tells the user what to change."""


class UnreadableDicom(DataError):
    """A DICOM picture that cannot be used. `reason` holds only numbers and names of fields, nothing else."""

    def __init__(
        self, path: Path, reason: str, advice: str = "Exporting it as PNG or MP4 from the viewer usually resolves this."
    ):
        super().__init__(f"{path.name} could not be opened as a DICOM image: {reason}. {advice}")
        self.reason = reason


@dataclass
class Pixels:
    """Content of a picture or video file."""

    frames: np.ndarray  # (T, H, W) grey, or (T, H, W, 3) red, green, blue if colour was asked for and the file has it
    fps: float = DEFAULT_FPS
    fps_known: bool = True
    finished: bool = False  # already 0..255; otherwise only the whole dataset can tell which value is white
    warning: str = ""  # that these are not all frames


def file_type(path: Path) -> str:
    """Lower-case file name ending, with .nii.gz as one ending."""
    return ".nii.gz" if path.name.lower().endswith(".nii.gz") else path.suffix.lower()


def content_type(path: Path) -> str:
    """Like `file_type`, but .dcm for DICOM files with an unknown ending or none, as scanners often write them."""
    kind = file_type(path)
    # Such as scan.ima, or 1.2.840.123. `originals.kind_of` goes by the same rule
    if kind not in (*IMAGE_TYPES, *VIDEO_TYPES) and path.name.upper() != "DICOMDIR" and path.is_file():
        with path.open("rb") as file:
            return ".dcm" if file.read(132)[128:] == b"DICM" else kind
    return kind


def file_stem(path: Path) -> str:
    """File name without its ending. A name such as 1.2.840.123 is kept whole."""
    kind = file_type(path)
    return path.name[: len(path.name) - len(kind)] if kind in (*IMAGE_TYPES, *VIDEO_TYPES) else path.name


def read_pixels(path: str | Path, colour: bool = False, came: Came | None = None) -> Pixels:
    """The content of any picture or video file, before its values are scaled to 0..255. `came`: see `read_dicom`."""
    path = Path(path)
    kind = content_type(path)
    if kind in DICOM_TYPES:
        return read_dicom(path, colour=colour, came=came)
    if kind.startswith(".nii"):
        pixels = _read_nifti(path)
    elif kind in VIDEO_TYPES:
        pixels = _read_video(path, colour, came)
    else:
        with _in_our_words(path):
            pixels = Pixels(_read_photo(path, colour))
    pixels.finished = pixels.frames.dtype == np.uint8
    if not pixels.finished:
        pixels.frames = np.nan_to_num(pixels.frames.astype(np.float32))
    return pixels


def as_shown(pixels: Pixels) -> np.ndarray:
    """The frames as whole numbers 0..255, as a screen shows them."""
    frames = pixels.frames
    if frames.dtype == np.uint8:
        return frames
    levels, shown = frames if pixels.finished else to_grey_levels(frames), np.empty(frames.shape, np.uint8)
    for at, frame in enumerate(levels):  # see `_scaled`
        shown[at] = np.rint(frame).clip(0, 255)
    return shown


@contextlib.contextmanager
def open_video(path: Path, way: int = cv2.CAP_FFMPEG) -> Iterator[cv2.VideoCapture]:
    """A video file for reading. `way`: which of OpenCV's readers opens it."""
    with contextlib.ExitStack() as held:
        try:
            str(path).encode()
            video = cv2.VideoCapture(str(path), way)
        except UnicodeEncodeError:  # such as a name from an old disk with accents. OpenCV ends the program on these
            video = cv2.VideoCapture(held.enter_context(path.open("rb")), cv2.CAP_FFMPEG, [])
        held.callback(video.release)
        yield video


def preview(path: Path) -> np.ndarray:
    """The middle frame of a file as `as_shown` gives it, without opening the other frames of a video."""
    kind = content_type(path)
    if kind in DICOM_TYPES:
        header = read_header(path)
        n_frames = int(header.get("NumberOfFrames") or 1)
        return as_shown(read_dicom(path, colour=True, only=n_frames // 2, header=header))[0]
    if kind in VIDEO_TYPES:
        with open_video(path) as video:
            video.set(cv2.CAP_PROP_POS_FRAMES, video.get(cv2.CAP_PROP_FRAME_COUNT) // 2)
            found, frame = video.read()
        if found:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frames = as_shown(read_pixels(path, colour=True))
    return frames[len(frames) // 2]


def common_range(low: float, high: float) -> tuple[float, float]:
    """Lowest and highest value of a dataset or file -> the values to show as black and white."""
    # The next usual bit depth rather than the brightest pixel, which may belong to a label on the screen. The 5 %
    # allow for overshoot where a program has resampled the picture.
    if low < -0.05 * abs(high):
        return low, max(high, low + 1e-6)  # normalised values, which follow no bit depth
    return 0.0, float(next((level for level in WHITE_LEVELS if high <= 1.05 * level), high))


def to_grey_levels(array: np.ndarray, grey_range: tuple[float, float] | None = None) -> np.ndarray:
    """Any numbers -> float32 in 0..255. 8-bit values are kept."""
    if array.dtype == np.uint8:
        return array.astype(np.float32)
    array = np.nan_to_num(array.astype(np.float32))
    black, white = grey_range or common_range(float(array.min()), float(array.max()))
    return np.clip((array - black) * (255 / (white - black)), 0, 255)


@contextlib.contextmanager
def _in_our_words(path: Path) -> Iterator[None]:
    # Damaged pictures fail in many ways, and people need one message that says what to do
    try:
        yield
    except (DataError, PermissionError, FileNotFoundError, MemoryError):
        raise
    except Exception as error:
        raise DataError(f"{path.name} could not be opened as an image. The file may be damaged.") from error


def _read_photo(path: Path, colour: bool) -> np.ndarray:
    """A PNG, JPG, BMP or TIFF file as (1, H, W) or (1, H, W, 3), or a stack of equal TIFF pages as (T, H, W)."""
    _refuse_giants(path)
    content = path.read_bytes()
    if _is_animation(content):
        raise DataError(f"{path.name} is an animation. Save each frame as a separate file.")
    if file_type(path) in (".tif", ".tiff"):
        with contextlib.suppress(Exception), Image.open(path) as file:
            if file.mode in ("F", "I"):  # 32 bits per pixel, which OpenCV cannot open
                return np.asarray(ImageOps.exif_transpose(file))[None]
        done, pages = cv2.imdecodemulti(np.frombuffer(content, np.uint8), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        # A second page of another size is a preview picture, and is left out
        if done and len(pages) > 1 and len({page.shape for page in pages}) == 1:
            return np.stack([page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) for page in pages])
    # Not cv2.imread: on Windows it cannot open paths with accents or Japanese characters
    picture = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if picture is None:
        raise ValueError("OpenCV cannot decode this image")
    if picture.ndim == 3:
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB if colour else cv2.COLOR_BGR2GRAY)
    return picture[None]


def _refuse_giants(path: Path) -> None:
    """Look at the size of a photo before it is unpacked: a damaged file of 2 kB could fill the memory of a computer."""
    with path.open("rb") as file:
        start = file.read(16)
        # TIFF, and its kind for large files: the sizes of all pages, also where Pillow knows no such picture
        if start[:4] in (b"II*\0", b"MM\0*", b"II+\0"):
            head = start[:16] if start[2:3] == b"+" else start[:8]
            page, sizes, seen = TiffImagePlugin.ImageFileDirectory_v2(head), [], set()
            while page.next and page.next not in seen:  # in a damaged file, the last page can point back to the first
                seen.add(page.next)
                file.seek(page.next)
                page.load(file)
                sizes.append(page[TiffImagePlugin.IMAGEWIDTH] * page[TiffImagePlugin.IMAGELENGTH])
        else:
            with Image.open(file) as picture:
                sizes = [math.prod(picture.size)]
    if max(sizes) > LARGEST:
        raise DataError(
            f"{path.name} specifies {max(sizes) / 1e6:,.0f} million pixels, which exceeds the supported size. "
            "The file is probably damaged."
        )


def _is_animation(content: bytes) -> bool:
    """Whether a PNG file holds several pictures. OpenCV ends the whole program on some damaged ones."""
    at = 8 if content.startswith(b"\x89PNG") else len(content)
    while at < len(content):  # a row of parts, each with its length and a name of four letters in front
        if content[at + 4 : at + 8] in (b"acTL", b"fcTL", b"fdAT"):
            return True
        at += 12 + int.from_bytes(content[at : at + 4], "big")
    return False


def _turn_to_screen(file: SpatialImage) -> np.ndarray | None:
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

    # Without a real affine (none, or the identity that scripts write) the file does not say where up is
    if not (file.header["sform_code"] or file.header["qform_code"]) or np.allclose(file.affine, np.eye(4)):
        return None
    axes = io_orientation(file.affine)
    if np.isnan(axes).any():
        return None
    # L, P: columns run to the patient's left and rows to the back, which puts the probe at the top
    turn = ornt_transform(axes, axcodes2ornt("LPS"))
    in_plane = turn[2, 0] == 2  # the third axis is time or a stack: it is never flipped or swapped
    unchanged = np.array_equal(turn[:2], [[0, 1], [1, 1]])
    return turn[:2] if in_plane and not unchanged else None


def _read_nifti(path: Path) -> Pixels:
    import nibabel as nib
    from nibabel.orientations import apply_orientation

    try:
        file = nib.load(path)
        array, turn = np.asarray(file.dataobj), _turn_to_screen(file)
    except Exception as error:
        raise DataError(f"{path.name} could not be opened as a NIfTI image. The file may be damaged.") from error
    while array.ndim > 2 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 4 and array.shape[2] == 1:  # the standard form of a video: (x, y, 1, time)
        array = array[:, :, 0]
    if array.ndim not in (2, 3):
        raise DataError(f"{path.name} has {array.ndim} dimensions. Only single images and videos are supported.")
    if turn is not None:
        array = apply_orientation(array, turn)
    # NIfTI stores (x, y, time); pictures are (row, column) = (y, x)
    frames = np.ascontiguousarray(array.T if array.ndim == 3 else array.T[None])
    return Pixels(frames, _nifti_rate(file))


def _nifti_rate(file: SpatialImage) -> float:
    # The time is the fourth value of (x, y, 1, time), or the third where a program left out the 1
    step, unit = float((*file.header.get_zooms(), 0)[3 if len(file.shape) == 4 else 2]), file.header.get_xyzt_units()[1]
    seconds = {"sec": step, "msec": step / 1000}.get(unit, 0.0)
    return 1 / seconds if 0.001 <= seconds < 1 else DEFAULT_FPS


def _gather(frames: Iterable[np.ndarray], expected: int, came: Came | None = None) -> np.ndarray:
    # Not a list and np.stack: for a moment, that needs twice the memory
    store, n = None, 0
    for frame in frames:
        if store is None:
            store = np.empty((expected if 0 < expected < 20_000 else 64, *frame.shape), frame.dtype)
        elif n == len(store):  # the file holds more frames than it says
            store = np.concatenate([store, np.empty_like(store)])
        store[n] = frame
        n += 1
        if came:
            came(store[:n])
    return store[:n] if n else np.empty((0, 0, 0), np.uint8)


def read_header(path: Path) -> Dataset:
    """The header of a DICOM file. Its attribute `pixels_at` says where in the file the field with the pictures begins.

    Whoever needs more of the file passes it on: with small images, most of the time to open them went into reading the
    same header up to seven times.
    """
    import pydicom

    with path.open("rb") as content:
        header = pydicom.dcmread(content, stop_before_pixels=True)
        header.pixels_at = content.tell()
    return header


def read_dicom(
    path: Path,
    colour: bool = False,
    only: int | None = None,
    came: Came | None = None,
    header: Dataset | None = None,
) -> Pixels:
    """A DICOM file, whatever its name. `only`: the number of a single frame, from 0, to open just this one. `header`:
    what `read_header` gives for it, if that is known already.

    `came` is called after each frame with those that are ready to be shown by then, from the first one on. None of
    them, as long as their brightness depends on what is still to come.
    """
    from pydicom.pixels import apply_color_lut

    try:
        file = read_header(path) if header is None else header
        _refuse_volume(path, file)
        shown_as = file.PhotometricInterpretation
        is_colour = getattr(file, "SamplesPerPixel", 1) == 3
        frames = _dicom_frames(path, file, only)
        if is_colour and not colour and file.BitsAllocated == 8:
            frames = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames)
            is_colour = False
        is_deep = _has_deep_palette(file) if shown_as == "PALETTE COLOR" else None
        if is_deep is not None:
            frames, is_colour = (_with_palette(frame, file, is_deep) for frame in frames), True
        expected = 1 if only is not None else int(file.get("NumberOfFrames") or 1)
        array = _gather(frames, expected, came and _ready_ones(came, file, is_colour))
        if not len(array):
            raise ValueError("no frames")
        if shown_as == "PALETTE COLOR" and is_deep is None:
            array, is_colour = apply_color_lut(array, file)[..., :3], True
            array = (array >> 8 if array.max() > 255 else array).astype(np.uint8)
    except (DataError, MemoryError):  # `came` can refuse a file, too
        raise
    except Exception as error:
        raise UnreadableDicom(path, _why_unreadable(path, error)) from error
    if shown_as != "PALETTE COLOR" and not (is_colour and array.dtype == np.uint8):
        black, white = _shown_range(file, float(array.min()), float(array.max()))
        if array.dtype != np.uint8 or (black, white) != (0, 255):
            array = _scaled(array, black, white)
    if shown_as == "MONOCHROME1":  # in this format a high value means dark
        np.subtract(255, array, out=array)
    if is_colour and not colour:
        array = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in array])
    rate = _dicom_rate(file)
    warning = _wrong_number(path, file, len(array)) if only is None else ""
    return Pixels(array, rate or DEFAULT_FPS, rate > 0, finished=True, warning=warning)


def _ready_ones(came: Came, file: Dataset, is_colour: bool) -> Came:
    """`came`, but only with frames that `read_dicom` leaves as they are."""
    shown_as, bits = file.PhotometricInterpretation, (file.BitsAllocated, file.BitsStored, file.PixelRepresentation)
    is_grey, is_sure = (
        shown_as == "MONOCHROME2" and bits == (8, 8, 0),
        is_colour and (file.BitsAllocated == 8 or shown_as == "PALETTE COLOR"),
    )

    def ready(so_far: np.ndarray) -> None:
        nonlocal is_sure
        # Once the values lie that far apart, `_shown_range` goes by the bit depth, whatever comes after them
        is_sure = is_sure or is_grey and int(so_far[-1].max()) - int(so_far[-1].min()) >= 256 / 8
        came(so_far if is_sure else so_far[:0])

    return ready


def _with_palette(frame: np.ndarray, file: Dataset, is_deep: bool) -> np.ndarray:
    from pydicom.pixels import apply_color_lut

    colours = apply_color_lut(frame, file)[..., :3]
    return (colours >> 8 if is_deep else colours).astype(np.uint8)


def _has_deep_palette(file: Dataset) -> bool | None:
    """Whether the colors of a palette have 16 bits, or None if only the picture can tell. The header can say 16 for
    colors of 8 bits, and a dark picture may use only the lowest ones of 16 bits. So this goes by the brightest color of
    the whole palette."""
    from pydicom.pixels import apply_color_lut

    n_colours, first = file.RedPaletteColorLookupTableDescriptor[:2]
    try:
        return bool(apply_color_lut(np.arange(first, first + (n_colours or 1 << 16)), file)[..., :3].max() > 255)
    except IndexError:  # fewer colors than the header says. The picture may do without the missing ones
        return None


def _scaled(array: np.ndarray, black: float, white: float) -> np.ndarray:
    """Stored values -> float32 in 0..255, where `black` becomes 0 and `white` 255.

    Frame by frame: all at once, a cine loop of 16 bits needs five times its own memory for a moment, in place of twice.
    """
    shown = np.empty(array.shape, np.float32)
    for at, frame in enumerate(array):
        shown[at] = np.clip((frame.astype(np.float32) - black) * (255 / (white - black)), 0, 255)
    return shown


def _wrong_number(path: Path, header: Dataset, opened: int) -> str:
    expected, may_differ = int(header.get("NumberOfFrames") or 1), holds_video(header.file_meta.TransferSyntaxUID)
    if opened + may_differ < expected:  # some programs count the frames of an MPEG video one too high
        return CUT_OFF.format(expected, opened)
    inside = _pictures_inside(path, header)
    return MORE_FRAMES.format(inside, opened) if inside > opened else ""


def _length_of_pixels(content: BinaryIO, header: Dataset) -> int | None:
    """How long the field with the pictures says it is. `content` is at its first picture then. None if something else
    is there, as in a file with the other order of bytes, or in one that is compressed as a whole."""
    content.seek(header.pixels_at)
    if content.read(4) != b"\xe0\x7f\x10\x00":  # PixelData
        return None
    return int.from_bytes(content.read(4 if header.file_meta.TransferSyntaxUID.is_implicit_VR else 8)[-4:], "little")


def _pictures_inside(path: Path, file: Dataset) -> int:
    """How many frames the picture data of a DICOM file hold, whatever its header says. 0 if they do not show it."""
    from pydicom.encaps import parse_basic_offsets, parse_fragments
    from pydicom.uid import RLELossless

    with path.open("rb") as content:
        syntax = file.file_meta.TransferSyntaxUID
        if holds_video(syntax) or (length := _length_of_pixels(content, file)) is None:
            return 0
        if not _is_compressed(syntax):
            return length // _expected_bytes(file, 1)
        try:
            parse_basic_offsets(content)
            _, starts = parse_fragments(content)
        except ValueError:  # the frames that the header speaks of could be read
            return 0
        if syntax == RLELossless:
            return len(starts)
        found = 0
        for start in starts:  # a frame can be spread over several parts, and only its first has the mark
            content.seek(start + 8)
            found += content.read(2) in (b"\xff\xd8", b"\xff\x4f")  # JPEG and JPEG 2000
        return found


def _dicom_frames(path: Path, header: Dataset, only: int | None) -> Iterator[np.ndarray]:
    # One frame after the other, colours as RGB
    import pydicom
    from pydicom.pixels import iter_pixels, pixel_array
    from pydicom.uid import DeflatedExplicitVRLittleEndian, RLELossless

    syntax, wanted = header.file_meta.TransferSyntaxUID, None if only is None else [only]
    first, last = only or 0, None if only is None else only + 1
    if holds_video(syntax):
        yield from islice(_dicom_video(path), first, last)
        return
    plain = not _is_compressed(syntax)
    if plain and (start := _where_plain(path, header)):
        yield from _plain_frames(path, header, start, first, last or int(header.get("NumberOfFrames") or 1))
        return
    if not plain and syntax != RLELossless:
        yield from _coded_frames(path, header, first, last or int(header.get("NumberOfFrames") or 1))
        return
    colour, done = header.PhotometricInterpretation, 0
    # Some scanners leave out how the colours are ordered. Pixel by pixel is the usual way.
    assume_order = plain and header.SamplesPerPixel == 3 and "PlanarConfiguration" not in header
    one_by_one = plain and colour == "YBR_FULL_422"  # pydicom 3.0 loses its place after the first of these frames
    if syntax == DeflatedExplicitVRLittleEndian or assume_order or one_by_one:
        source = pydicom.dcmread(path)
        if assume_order and len(source.PixelData) // 2 == (_expected_bytes(source) + 1) // 2:
            source.PlanarConfiguration = 0
    else:
        source = path  # from there, pydicom reads one frame after the other
    if one_by_one:
        for number in wanted or range(int(header.get("NumberOfFrames") or 1)):
            yield pixel_array(source, index=number)
        return
    try:
        for frame in iter_pixels(source, indices=wanted):
            yield frame
            done += 1
    except RuntimeError:
        if syntax != RLELossless or header.SamplesPerPixel != 1 or header.BitsAllocated != 8:
            raise
        yield from islice(_run_length_frames(path), first + done, last)


def _where_plain(path: Path, header: Dataset) -> int:
    """Where the first picture begins, if all of them lie in the file as they are shown: gray or RGB, 8 bits, whole. 0
    for all others, which pydicom opens."""
    from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

    kind = header.SamplesPerPixel, header.PhotometricInterpretation, header.get("PlanarConfiguration")
    is_usual = kind[:2] in ((1, "MONOCHROME1"), (1, "MONOCHROME2")) or kind == (3, "RGB", 0)
    bits = header.BitsAllocated, header.BitsStored, header.PixelRepresentation
    syntax = header.file_meta.TransferSyntaxUID
    if not is_usual or bits != (8, 8, 0) or syntax not in (ExplicitVRLittleEndian, ImplicitVRLittleEndian):
        return 0
    with path.open("rb") as content:
        length, expected = _length_of_pixels(content, header), _expected_bytes(header)
        # One more byte if the number is odd. A file that was cut off is shorter than it says
        is_whole = length in (expected, expected + expected % 2) and path.stat().st_size >= content.tell() + expected
        return content.tell() if is_whole and expected else 0


def _plain_frames(path: Path, header: Dataset, start: int, first: int, last: int) -> Iterator[np.ndarray]:
    size = _expected_bytes(header, 1)
    shape = (header.Rows, header.Columns, 3)[: 2 + (header.SamplesPerPixel == 3)]
    with path.open("rb") as content:
        content.seek(start + first * size)
        for _ in range(first, last):
            frame = np.empty(shape, np.uint8)
            if content.readinto(frame) != size:  # it has become shorter since
                raise ValueError("the pixel data is incomplete")
            yield frame


def _coded_frames(path: Path, header: Dataset, first: int, last: int) -> Iterator[np.ndarray]:
    # JPEG and its relatives. Pillow opens the usual kinds ten times as fast as pydicom, and several frames at once
    from pydicom.uid import JPEGLossless, JPEGLosslessSV1

    stopped_at = yield from _usual_frames(path, header, first, last)
    if stopped_at is not None:
        _refuse_other_size(path, header)
        # pydicom turns YBR colours into RGB. In lossless JPEG it trusts a mark in the picture that says YBR, although
        # the header is right there (PS3.5, 8.2.1).
        is_lossless = header.file_meta.TransferSyntaxUID in (JPEGLossless, JPEGLosslessSV1)
        is_raw = is_lossless and header.PhotometricInterpretation == "RGB"
        programs = PROGRAMS if last - stopped_at > FEW else 1
        yield from decoded_together(path, stopped_at, last, is_raw, programs)


def _refuse_other_size(path: Path, header: Dataset) -> None:
    """Refuse compressed pictures of another size than the header says. pydicom and GDCM fill the rows of the header
    with the pixels as they come: a slanted picture, in which neither a person nor a network can read a name."""
    from pydicom.encaps import parse_basic_offsets, parse_fragments

    said = header.Rows, header.Columns, header.SamplesPerPixel
    with path.open("rb") as content:
        content.seek(header.pixels_at + 12)  # after the number of the field, its type and its length
        try:
            parse_basic_offsets(content)
            starts = parse_fragments(content)[1]
        except ValueError:  # the decoding reports it, if it needs what is missing
            return
        for start in starts:
            rows, columns, samples = _coded_size(content, start) or said
            if rows < said[0] or (columns, samples) != said[1:]:  # some programs add rows, and those are left out
                raise UnreadableDicom(
                    path,
                    f"its compressed image has {columns} x {rows} pixels with {samples} values each, but its header "
                    f"specifies {said[1]} x {said[0]} with {said[2]}",
                )


def _coded_size(content: BinaryIO, start: int) -> tuple[int, int, int] | None:
    """Rows, columns and values per pixel as a compressed picture gives them itself. None if it begins elsewhere, or
    does not say it at its beginning."""
    content.seek(start + 4)
    data = content.read(min(4096, int.from_bytes(content.read(4), "little")))
    if data[:4] == b"\xff\x4f\xff\x51" and len(data) >= 42:  # JPEG 2000 (ISO 15444-1, A.5.1)
        right, bottom, left, top = struct.unpack(">4I", data[8:24])
        return bottom - top, right - left, int.from_bytes(data[40:42], "big")
    at = 2 if data[:2] == b"\xff\xd8" else len(data)
    while at + 10 <= len(data) and data[at] == 0xFF:  # JPEG and JPEG-LS: parts, each with a mark and its length
        if data[at + 1] in SIZE_MARKS:
            rows, columns, samples = struct.unpack(">HHB", data[at + 5 : at + 10])
            return (rows, columns, samples) if rows else None  # 0: only the end of the picture says it
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return None


def _usual_frames(path: Path, header: Dataset, first: int, last: int) -> Generator[np.ndarray, None, int | None]:
    """The frames that Pillow opens without a doubt. Returns the number of the first that is damaged or unusual."""
    from pydicom.encaps import generate_frames
    from pydicom.uid import JPEG2000, JPEG2000Lossless, JPEGBaseline8Bit, JPEGLossless, JPEGLosslessSV1

    colours = {
        JPEGBaseline8Bit: ("YBR_FULL", "YBR_FULL_422", "RGB"),
        JPEGLossless: ("RGB",),
        JPEGLosslessSV1: ("RGB",),
        JPEG2000Lossless: ("RGB", "YBR_RCT"),
        JPEG2000: ("RGB", "YBR_RCT", "YBR_ICT"),
    }.get(header.file_meta.TransferSyntaxUID, ())
    mode = {"MONOCHROME1": "L", "MONOCHROME2": "L"} | dict.fromkeys(colours, "RGB")
    mode = mode.get(header.PhotometricInterpretation) if colours else None
    bits = header.BitsAllocated, header.BitsStored, header.PixelRepresentation
    if mode is None or bits != (8, 8, 0) or "ExtendedOffsetTable" in header:
        return first
    if header.file_meta.TransferSyntaxUID in (JPEG2000, JPEG2000Lossless) and last - first > FEW and PROGRAMS > 1:
        return first  # Pillow opens only one of these at a time, however many threads ask it
    is_rgb = header.PhotometricInterpretation == "RGB"
    open_one = partial(_usual_picture, mode=mode, size=(header.Columns, header.Rows), is_rgb=is_rgb)
    with path.open("rb") as content, ThreadPoolExecutor(4) as pool:
        content.seek(header.pixels_at + 12)  # after the number of the field, its type and its length
        frames = generate_frames(content, number_of_frames=int(header.get("NumberOfFrames") or 1))
        frames = islice(frames, first, last)
        while some := list(islice(frames, 16)):  # all at once would take the memory of a second video
            for frame in pool.map(open_one, some):
                if frame is None:
                    return first
                yield frame
                first += 1
    return None


def _colours_agree(picture: Image.Image, mode: str, is_rgb: bool) -> bool:
    """Whether the marks and names in a JPEG say the same about its colours as the header, and Pillow goes by them.

    Without a mark, the parts called R, G and B are taken for RGB, and all others for YBR.
    """
    names, mark = [part[0] for part in picture.layer], picture.info.get("adobe_transform")
    if mode == "RGB" and is_rgb:
        # With a JFIF part, Pillow takes them for YBR, whatever else the picture says
        return "jfif" not in picture.info and (mark == 0 or "adobe" not in picture.info and names == [*b"RGB"])
    return names in USUAL_NAMES[mode] and ("adobe" not in picture.info or mode == "RGB" and mark == 1)


def _usual_picture(data: bytes, mode: str, size: tuple[int, int], is_rgb: bool = False) -> np.ndarray | None:
    is_jpeg = data[:2] == b"\xff\xd8"
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG" if is_jpeg else "JPEG2000"]) as picture:
            if picture.mode != mode or picture.size != size:
                return None
            if not is_jpeg and data[42] != 7:  # 8 bits without a sign (ISO 15444-1, A.5.1)
                return None
            if is_jpeg and not _colours_agree(picture, mode, is_rgb):
                return None
            return np.asarray(picture)
    except Exception:  # noqa: BLE001 - damaged pictures fail in many ways
        return None


def _run_length_frames(path: Path) -> Iterator[np.ndarray]:
    # Some old scanners leave out the last pixels of a run-length picture (PS3.5, Annex G), and pydicom refuses it
    import pydicom
    from pydicom.encaps import generate_frames

    file = pydicom.dcmread(path)
    size = file.Rows * file.Columns
    for data in generate_frames(file.PixelData, number_of_frames=int(file.get("NumberOfFrames") or 1)):
        pixels, at = bytearray(), int.from_bytes(data[4:8], "little")
        while at < len(data) and len(pixels) < size:
            count = data[at]
            if count < 128:  # so many different pixels, and one more
                pixels += data[at + 1 : at + 2 + count]
                at += 2 + count
            else:  # one pixel, repeated; 128 means nothing
                pixels += data[at + 1 : at + 2] * (257 - count) if count > 128 else b""
                at += 2 if count > 128 else 1
        if len(pixels) <= size - file.Columns:
            raise ValueError("more than a row of pixels is missing")
        yield np.frombuffer(pixels.ljust(size, b"\0")[:size], np.uint8).reshape(file.Rows, file.Columns)


def _shown_range(file: Dataset, lowest: float, highest: float) -> tuple[float, float]:
    # The stored values to show as black and white. `lowest` and `highest`: the values that the file really has.
    steps, used = 1 << file.BitsStored, highest - lowest
    if used >= steps / 8:
        # The header gives the bit depth, so the scale does not depend on the brightest pixel of this file
        black = -steps // 2 if file.PixelRepresentation else 0
        return black, black + steps - 1
    # On this scale, the picture would be all but black: some programs store 10 bits and call them 16. What a viewer
    # shows, stands in the header (PS3.3, C.11.2.1.2) ...
    slope, start = header_number(file, "RescaleSlope") or 1, header_number(file, "RescaleIntercept") or 0
    centre, width = (next(iter(header_numbers(file, f"Window{what}")), 0) for what in ("Center", "Width"))
    black, white = ((centre - 0.5 + side * (width - 1) / 2 - start) / slope for side in (-1, 1))
    if max(used / 4, 1e-6) <= white - black <= 4 * used and black < highest and lowest < white:
        return black, white
    return common_range(lowest, highest)  # ... or else, the next usual bit depth is meant


def _refuse_volume(path: Path, header: Dataset) -> None:
    from pydicom.uid import EnhancedUSVolumeStorage

    pointer = _values(header, "FrameIncrementPointer")  # what the frames count, if there are several
    if int(header_number(header, "NumberOfFrames") or 1) > 1 and (
        header.get("SOPClassUID") == EnhancedUSVolumeStorage
        or "VOLUME" in _values(header, "ImageType")
        or pointer
        and not COUNT_TIME.intersection(pointer)
    ):
        raise UnreadableDicom(
            path,
            "it is a 3D volume. Its frames are spatial slices, not time points of a cine loop",
            "Only images and cine loops are supported.",
        )


def compression_problem(syntax: UID) -> str:
    """Why pictures of this transfer syntax cannot be opened, "" if they can."""
    from pydicom.pixels import get_decoder
    from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, UID_dictionary

    if not _is_compressed(syntax) or holds_video(syntax):
        return ""
    name = UID_dictionary[syntax][0] if syntax in UID_dictionary else "unknown to the DICOM standard"
    try:
        if get_decoder(syntax).is_available:
            return ""
    except NotImplementedError:
        return f"its compression ({name}) is not supported"
    package = "pylibjpeg-openjpeg" if syntax in (HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL) else "python-gdcm"
    return (
        f"its compression ({name}) requires the Python package {package}, which is missing in the installation of this "
        f"program. Add it with  pip install {package}  or, if the program was installed with uv tool install, repeat "
        f"that command with  --with {package}  at its end, and start again"
    )


def _is_compressed(syntax: UID) -> bool:
    return not syntax.is_transfer_syntax or syntax.is_compressed  # pydicom has no answer for one it does not know


def holds_video(syntax: UID | None) -> bool:
    """True if a DICOM file of this transfer syntax holds one MPEG video in place of single frames."""
    from pydicom.uid import MPEGTransferSyntaxes

    return syntax in MPEGTransferSyntaxes


def _dicom_video(path: Path) -> Iterator[np.ndarray]:
    import pydicom
    from pydicom.encaps import generate_frames

    # Opened in memory: a copy in a temporary folder could be left behind, with the patient's name in the picture
    content = io.BytesIO(next(generate_frames(pydicom.dcmread(path).PixelData, number_of_frames=1)))
    video = cv2.VideoCapture(content, cv2.CAP_FFMPEG, [])
    while (read := video.read())[0]:
        yield cv2.cvtColor(read[1], cv2.COLOR_BGR2RGB)
    video.release()


def _values(header: Dataset, keyword: str) -> list:
    # Everything in a field of a DICOM header. Empty if the field is missing, empty or damaged: a wrong entry about a
    # picture is no reason to refuse the picture.
    try:
        value = header.get(keyword)
    except Exception:  # noqa: BLE001 - pydicom reads a field when it is asked for it, and wrong ones fail in many ways
        return []
    return list(value) if isinstance(value, MutableSequence) else [] if value in (None, "") else [value]


def header_words(header: Dataset, keyword: str) -> list[str]:
    """The texts in a field, in capitals and with single spaces. Empty if the field is missing or damaged."""
    return [" ".join(str(value).upper().split()) for value in _values(header, keyword)]


def header_numbers(header: Dataset, keyword: str) -> list[float]:
    """The numbers in a field. Empty if the field is missing or holds anything else."""
    try:
        numbers = [float(value) for value in _values(header, keyword)]
    except (TypeError, ValueError):
        return []
    return numbers if all(map(math.isfinite, numbers)) else []


def header_number(header: Dataset, keyword: str) -> float | None:
    """The number in a field that holds exactly one."""
    numbers = header_numbers(header, keyword)
    return numbers[0] if len(numbers) == 1 else None


def scales_on_screen(header: Dataset, shape: tuple[int, int]) -> dict[tuple[float, float], np.ndarray]:
    """Height and width of a pixel in mm -> where on the screen this holds, bool (H, W). Empty if the header is silent.

    A scanner can show several pictures side by side, each with a region and a scale of its own in the header.
    """
    scales = {}
    for region in _values(header, "SequenceOfUltrasoundRegions"):
        edges = [header_number(region, f"RegionLocation{edge}") for edge in ("MinY0", "MaxY1", "MinX0", "MaxX1")]
        in_cm = all(header_number(region, f"PhysicalUnits{axis}Direction") == 3 for axis in "XY")
        is_picture = header_number(region, "RegionSpatialFormat") in (None, 1)  # and not a curve or a strip over time
        size = _plausible_size(10 * abs(header_number(region, f"PhysicalDelta{axis}") or 0) for axis in "YX")
        if size and in_cm and is_picture and None not in edges:
            top, bottom, left, right = (max(0, int(edge) + last) for edge, last in zip(edges, (0, 1, 0, 1)))
            scales.setdefault(size, np.zeros(shape, bool))[top:bottom, left:right] = True
    if not scales and (size := _plausible_size(header_numbers(header, "PixelSpacing"))):
        scales[size] = np.ones(shape, bool)
    return scales


def _plausible_size(numbers: Iterable[float]) -> tuple[float, float] | None:
    # Four digits are enough for a size, and too few for the number of a patient
    size = tuple(float(f"{number:.4g}") for number in numbers)
    return size if len(size) == 2 and all(PIXEL_MM[0] <= mm <= PIXEL_MM[1] for mm in size) else None


def is_lossy(header: Dataset) -> bool:
    """True if a DICOM file says that its picture was compressed with loss, now or earlier."""
    from pydicom.uid import JPEGBaseline8Bit, JPEGExtended12Bit, JPEGLSNearLossless

    syntax = getattr(getattr(header, "file_meta", None), "TransferSyntaxUID", None)
    in_this_file = syntax in (JPEGBaseline8Bit, JPEGExtended12Bit, JPEGLSNearLossless) or holds_video(syntax)
    return in_this_file or header_words(header, "LossyImageCompression") == ["01"]


def _expected_bytes(file: Dataset, n_frames: int | None = None) -> int:
    # Of all frames that the header speaks of, or of `n_frames`
    pixels = file.Rows * file.Columns * (n_frames or int(file.get("NumberOfFrames") or 1))
    # In 4:2:2, two pixels that are side by side share their colour
    samples = 2 if file.PhotometricInterpretation == "YBR_FULL_422" else file.SamplesPerPixel
    return pixels * samples * file.BitsAllocated // 8


def _why_unreadable(path: Path, error: Exception) -> str:
    # In our own words, because pydicom quotes the file, and a terminal, a log or a notebook would keep that
    import pydicom

    try:
        with path.open("rb") as content:
            file = pydicom.dcmread(content, stop_before_pixels=True)
            goes_on = bool(content.read(1))
        pixels = pydicom.dcmread(path).get("PixelData")
    except Exception:  # noqa: BLE001 - damaged headers fail in many ways
        return "it has no DICOM header, or the header is damaged"
    needed = (
        "Rows",
        "Columns",
        "SamplesPerPixel",
        "BitsAllocated",
        "BitsStored",
        "PixelRepresentation",
        "PhotometricInterpretation",
    )
    if missing := [keyword for keyword in needed if file.get(keyword) in (None, "")]:
        return f"its header does not specify: {', '.join(missing)}"
    if not pixels:
        cut_off = "its pixel data is incomplete. The file was probably truncated during copying"
        return cut_off if goes_on else "it contains no pixel data"
    compressed = _is_compressed(file.file_meta.TransferSyntaxUID)
    if not compressed and len(pixels) < (size := _expected_bytes(file)):
        return (
            f"it contains {len(pixels)} bytes of pixel data, but the header specifies {size}. The file was probably "
            "truncated during copying"
        )
    if problem := compression_problem(file.file_meta.TransferSyntaxUID):
        return problem
    return f"its {'compressed ' * compressed}pixel data could not be decoded ({type(error).__name__})"


def _dicom_rate(file: Dataset) -> float:
    # Frames per second, 0 if the file does not say, or says something impossible
    if steps := _frame_steps(file):
        return 1000 * len(steps) / sum(steps)
    rates = (header_number(file, keyword) or 0 for keyword in ("CineRate", "RecommendedDisplayFrameRate"))
    return next((rate for rate in rates if SLOWEST <= rate <= FASTEST), 0.0)


def _frame_steps(file: Dataset) -> list[float]:
    # Milliseconds from each frame to the next, or a single number for all. Empty as in `_dicom_rate`.
    always = header_numbers(file, "FrameTime")[:1]
    each = header_numbers(file, "FrameTimeVector")[1:]  # the first is 0: nothing comes before the first frame
    by_vector = FRAME_TIME_VECTOR in _values(file, "FrameIncrementPointer")
    for steps in (each, always) if by_vector else (always, each):
        if steps and min(steps) >= 0 and sum(steps) and SLOWEST <= 1000 * len(steps) / sum(steps) <= FASTEST:
            return steps
    return []


def runs_unevenly(header: Dataset) -> bool:
    """True if the time between the frames of a DICOM video changes by more than rounding."""
    steps = _frame_steps(header)
    return len(steps) > 1 and max(steps) - min(steps) > max(1, 0.1 * sum(steps) / len(steps))


def _read_video(path: Path, colour: bool = False, came: Came | None = None) -> Pixels:
    # FFMPEG by name during de-identification: OpenCV's other readers print the file name when they fail
    with open_video(path, cv2.CAP_FFMPEG if colour else cv2.CAP_ANY) as video:
        fps, expected = video.get(cv2.CAP_PROP_FPS), int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        def play() -> Iterator[np.ndarray]:
            to = cv2.COLOR_BGR2RGB if colour else cv2.COLOR_BGR2GRAY
            while (read := video.read())[0]:
                yield cv2.cvtColor(read[1], to) if read[1].ndim == 3 else read[1]

        frames = _gather(play(), expected, came)
    if not len(frames):
        raise DataError(
            f"{path.name} could not be opened as a video. Converting it to MP4 (H.264) usually resolves this."
        )
    known = 1 <= fps <= 1000
    # One frame less is a matter of counting in some formats
    warning = CUT_OFF.format(expected, len(frames)) if expected > len(frames) + 1 else ""
    return Pixels(frames, fps if known else DEFAULT_FPS, known, warning=warning)
