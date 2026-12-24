"""Synthetic scans of synthetic patients for the tests, with identifiers in the image, the header and the file name.

The images are simulated: random scatterers, blurred by the beam and displayed on a logarithmic scale, which is how real
speckle arises.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ultrasound_deidentification.files import AT_ONCE
from ultrasound_deidentification.geometry import Fan, render_fan

SCREEN = (768, 1024)  # (H, W) in pixels
RANGE = 58.0  # dB between black and white
PIXEL_MM = 0.24
FPS = 25.0

# x, y: positions in pixels -> echo strength in dB, of the same shape
Anatomy = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Scan:
    """A synthetic recording, and where the ultrasound image is in it."""

    frames: np.ndarray  # uint8 (T, H, W): what the scanner's screen shows, with the names on it
    picture: np.ndarray  # bool (H, W): the ultrasound picture itself, without the rest of the screen


def heart(n_frames: int = 32, name: str = "TESTCASE, ANNA", number: str = "MRN 4711-0815") -> Scan:
    """A beating heart seen from its tip, phased-array probe."""
    fan = Fan(512, 74, -math.radians(38), math.radians(38), 0, 640)
    return _record(
        _heart,
        fan,
        n_frames,
        seed=1,
        beating=(556, 330),
        texts=(
            f"{name}   {number}",
            "GENERAL HOSPITAL   14.03.2024  10:22",
            "Adult Echo\nS5-1\n41 Hz\n16 cm\n\n2D\n62%\nC 50",
        ),
    )


def gallbladder(name: str = "SAMPLE, ROBERT", number: str = "ID 20011987") -> Scan:
    """A still image of liver, gallbladder and kidney, curved probe."""
    fan = Fan(512, -70, -math.radians(33), math.radians(33), 160, 790)
    return _record(
        _belly,
        fan,
        1,
        seed=2,
        texts=(
            f"{name}   {number}",
            "GENERAL HOSPITAL   02.05.2024  08:47",
            "Abdomen\nC5-1\n28 Hz\n15 cm\n\n2D\n55%\nC 56",
        ),
    )


def breast_lesion(name: str = "EXAMPLE, MARIA", number: str = "Pat. 000123") -> Scan:
    """A still image of a dark lesion with a shadow behind it, straight probe."""
    return _record(
        _breast,
        None,
        1,
        seed=3,
        texts=(
            f"{name}   {number}",
            "GENERAL HOSPITAL   21.06.2024  15:05",
            "Breast\nL12-3\n35 Hz\n4 cm\n\n2D\n48%\nC 60",
        ),
    )


def make_scans(folder: str | Path) -> Path:
    """Fill a folder with files as they come from scanners, names included, and return it. Replaces existing files."""
    folder = Path(folder)
    (folder / "Testcase_Anna_1950").mkdir(parents=True, exist_ok=True)
    beating = heart()
    write_dicom(
        folder / "Testcase_Anna_1950" / "echo_a4c.dcm", beating.frames, "Testcase^Anna", "4711-0815", "19500201", "F"
    )
    # Without an ending, as many scanners write them
    write_dicom(folder / "IM_0001", gallbladder().frames, "Sample^Robert", "20011987", "19310820", "M")
    Image.fromarray(breast_lesion().frames[0]).save(folder / "maria_example_breast.png")
    video = cv2.VideoWriter(
        str(folder / "second_visit_anna.avi"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), FPS, SCREEN[::-1]
    )
    for frame in heart(24).frames[::-1]:
        video.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    video.release()
    return folder


def _record(
    anatomy: Anatomy,
    fan: Fan | None,
    n_frames: int,
    seed: int,
    texts: tuple[str, str, str],
    beating: tuple[float, float] | None = None,
) -> Scan:
    scatterers = np.random.default_rng(seed).standard_normal((2, *SCREEN), dtype=np.float32)
    beams, to_beams, picture = _probe(fan)
    screen = _screen(texts, fan)

    def shoot(t: int) -> np.ndarray:
        squeeze = 0.34 * (0.5 - 0.5 * math.cos(2 * math.pi * t / n_frames))  # one heartbeat over the whole video
        # A generator for every frame: the frames are made side by side and still come out the same every time
        x, y = _at_rest(*beams, beating, squeeze)
        echo = _echo(_in_strips(anatomy, x, y), x, y, scatterers, np.random.default_rng((seed, t)))
        return np.where(picture, cv2.remap(echo, *to_beams, cv2.INTER_LINEAR), screen).astype(np.uint8)

    with ThreadPoolExecutor(AT_ONCE) as pool:
        return Scan(np.stack(list(pool.map(shoot, range(n_frames)))), picture)


def _probe(fan: Fan | None) -> tuple[tuple, tuple, np.ndarray]:
    # Where every sample of every beam lies on the screen, the way back from the screen, and the outline of the picture
    n_depth, n_beams = 640, 360
    ys, xs = np.mgrid[: SCREEN[0], : SCREEN[1]].astype(np.float32)
    depth, beam = np.mgrid[:n_depth, :n_beams].astype(np.float32)
    if fan is None:
        left, right, top, bottom = 212, 812, 84, 704
        beams = left + beam / n_beams * (right - left), top + depth / n_depth * (bottom - top)
        back = (xs - left) / (right - left) * n_beams, (ys - top) / (bottom - top) * n_depth
        return beams, back, (xs >= left) & (xs < right) & (ys >= top) & (ys < bottom)
    angle = fan.angle_min + beam / n_beams * fan.opening
    radius = fan.r_min + depth / n_depth * (fan.r_max - fan.r_min)
    beams = fan.apex_x + radius * np.sin(angle), fan.apex_y + radius * np.cos(angle)
    dx, dy = xs - fan.apex_x, ys - fan.apex_y
    back = (
        (np.arctan2(dx, dy) - fan.angle_min) / fan.opening * n_beams,
        (np.hypot(dx, dy) - fan.r_min) / (fan.r_max - fan.r_min) * n_depth,
    )
    return beams, tuple(part.astype(np.float32) for part in back), render_fan(fan, SCREEN)


def _at_rest(
    x: np.ndarray, y: np.ndarray, centre: tuple[float, float] | None, squeeze: float
) -> tuple[np.ndarray, np.ndarray]:
    # Where the tissue that is now at (x, y) lies when the heart is relaxed. The pull fades out with the distance.
    if centre is None or not squeeze:
        return x, y
    dx, dy = x - centre[0], y - centre[1]
    pull = squeeze * np.exp(-(dx**2 + (dy / 1.5) ** 2) / (2 * 120**2))
    return (x + pull * dx).astype(np.float32), (y + 0.55 * pull * dy).astype(np.float32)


def _in_strips(anatomy: Anatomy, x: np.ndarray, y: np.ndarray, rows: int = 64) -> np.ndarray:
    # A strip fits into the cache of the processor, the whole screen does not and takes more than twice as long
    return np.concatenate([anatomy(x[k : k + rows], y[k : k + rows]) for k in range(0, len(x), rows)])


def _echo(db: np.ndarray, x: np.ndarray, y: np.ndarray, scatterers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Grey picture, one column per beam. The sum of many scatterers inside one beam width is what makes speckle.
    x, y = x.astype(np.float32), y.astype(np.float32)
    strength = 10 ** (db / 20)
    waves = [
        cv2.GaussianBlur(
            cv2.remap(part, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * strength,
            (0, 0),
            sigmaX=1.5,
            sigmaY=1.1,
        )
        for part in scatterers
    ]
    noise = rng.normal(0, 0.0011, (2, *x.shape)).astype(np.float32)
    level = 20 * np.log10(np.hypot(waves[0] + noise[0], waves[1] + noise[1]) + 1e-6)
    deep = np.linspace(0, 1, len(x), dtype=np.float32)[:, None]
    level += 3 - 9 * deep**2  # the scanner makes up for most of what is lost on the way, but not for all of it
    return np.clip(255 * (level + RANGE + 3) / RANGE, 0, 255).astype(np.uint8)


def _oval(x: np.ndarray, y: np.ndarray, cx: float, cy: float, rx: float, ry: float, tilt: float = 0) -> np.ndarray:
    # Distance from the centre, 1 on the border
    turn = math.radians(tilt)
    dx, dy = x - cx, y - cy
    return np.hypot((dx * math.cos(turn) + dy * math.sin(turn)) / rx, (dy * math.cos(turn) - dx * math.sin(turn)) / ry)


def _wall(oval: np.ndarray, width: float = 0.07) -> np.ndarray:
    return np.exp(-(((oval - 1) / width) ** 2))


def _heart(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    db = np.full(x.shape, -31, np.float32)
    sac = _oval(x, y, 505, 420, 212, 292)
    db = np.where(sac < 1, -23, db) + 9 * _wall(sac, 0.025)
    ventricle, muscle = _oval(x, y, 556, 330, 62, 150, 6), _oval(x, y, 554, 322, 98, 184, 6)
    atrium, right_ventricle, right_atrium = (
        _oval(x, y, *place) for place in ((560, 568, 74, 72), (424, 350, 52, 138, -9), (418, 562, 66, 74))
    )
    db = np.where(muscle < 1, -18, db)
    for cavity in (right_ventricle, right_atrium, atrium, ventricle):
        db = np.where(cavity < 1, -58, db) + 8 * _wall(cavity)
    valve = np.abs(y - 484 - 0.10 * np.abs(x - 558)) < 4
    return np.where(valve & (np.abs(x - 558) < 58), -9, db)


def _belly(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    db = np.full(x.shape, -24, np.float32)
    db += 7 * np.exp(-(((y - 118 - 12 * np.sin(x / 60)) / 6) ** 2)) + 5 * np.exp(
        -(((y - 142 - 6 * np.sin(x / 45)) / 5) ** 2)
    )
    for place in (
        (330, 330, 15, 26, 30),
        (640, 300, 24, 12, -15),
        (560, 230, 12, 16),
        (300, 480, 26, 14, 20),
        (700, 420, 13, 20),
    ):
        vessel = _oval(x, y, *place)
        db = np.where(vessel < 1, -52, db) + 7 * _wall(vessel, 0.16)
    bladder = _oval(x, y, 452, 372, 58, 98, 24)
    behind = (np.abs(x - 470 - 0.12 * (y - 372)) < 52) & (y > 440)
    db = np.where(behind, db + 6, db)  # sound is hardly weakened by fluid, so the tissue behind it looks brighter
    db = np.where(bladder < 1, -60, db) + 9 * _wall(bladder, 0.06)
    kidney, centre = _oval(x, y, 636, 548, 104, 56, 14), _oval(x, y, 636, 548, 60, 20, 14)
    db = np.where(kidney < 1, -29, db) + 8 * _wall(kidney, 0.05)
    db = np.where(centre < 1, -13, db)
    diaphragm = np.hypot(x - 470, y - 190) - 470
    db = np.where(diaphragm > 0, -33, db) + 20 * np.exp(-((diaphragm / 6) ** 2))
    return db.astype(np.float32)


def _breast(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    db = np.full(x.shape, -21, np.float32)
    fat = 208 + 22 * np.sin(x / 70) + 9 * np.sin(x / 23)
    db = np.where(y < fat, -32 + 9 * np.exp(-((np.sin(x / 48 + y / 60) / 0.13) ** 2)), db)
    db = np.where(y < 104, -13, db)
    muscle = 566 + 10 * np.sin(x / 110)
    db = np.where(y > muscle, -29 + 9 * np.exp(-((np.sin(y / 7 + x / 160) / 0.35) ** 2)), db) + 14 * np.exp(
        -(((y - muscle) / 5) ** 2)
    )
    angle = np.arctan2(y - 372, x - 520)
    lesion = _oval(x, y, 520, 372, 104, 68, -9) / (1 + 0.07 * np.sin(5 * angle) + 0.04 * np.sin(9 * angle + 1))
    db = np.where((np.abs(x - 520) < 82) & (y > 390), db - 13, db)
    db = np.where(lesion < 1, -47, db) + 6 * _wall(lesion, 0.09)
    return db.astype(np.float32)


def _screen(texts: tuple[str, str, str], fan: Fan | None = None) -> np.ndarray:
    """The screen of a scanner without the picture: who and where, settings, a grey scale and depth marks."""
    screen = Image.new("L", SCREEN[::-1], 0)
    draw = ImageDraw.Draw(screen)
    person, place, settings = texts
    draw.text((18, 12), person, 235, font=ImageFont.load_default(21))
    draw.text((SCREEN[1] - 18, 14), place, 205, font=ImageFont.load_default(17), anchor="ra")
    draw.multiline_text((18, 92), settings, 165, font=ImageFont.load_default(16), spacing=5)
    draw.text((SCREEN[1] - 18, 734), "TIS 0.8   MI 1.1", 165, font=ImageFont.load_default(16), anchor="ra")
    for k in range(9):
        y = 100 + 75 * k
        draw.line((SCREEN[1] - 34, y, SCREEN[1] - (18 if k % 2 == 0 else 26), y), 150)
    if fan:
        top = fan.apex_y + fan.r_min * math.cos(fan.angle_min)
        draw.ellipse((fan.apex_x - fan.r_min * 0.6 - 40, top - 8, fan.apex_x - fan.r_min * 0.6 - 26, top + 6), 200)
    array = np.array(screen)
    array[110:300, SCREEN[1] - 66 : SCREEN[1] - 52] = np.linspace(255, 0, 190).astype(np.uint8)[:, None]
    return array


def write_dicom(
    path: Path,
    frames: np.ndarray,
    name: str,
    number: str,
    born: str,
    sex: str,
) -> None:
    """A DICOM file as a scanner writes it: the patient in many fields, staff, hospital, private fields.

    `frames`: uint8 (T, H, W)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import (
        ExplicitVRLittleEndian,
        UltrasoundImageStorage,
        UltrasoundMultiFrameImageStorage,
        generate_uid,
    )

    ds = Dataset()
    ds.SOPClassUID = UltrasoundMultiFrameImageStorage if len(frames) > 1 else UltrasoundImageStorage
    ds.SOPInstanceUID, ds.StudyInstanceUID, ds.SeriesInstanceUID = (generate_uid() for _ in range(3))
    ds.PatientName, ds.PatientID, ds.PatientBirthDate, ds.PatientSex = name, number, born, sex
    ds.PatientAge = f"{2024 - int(born[:4]):03d}Y"
    ds.StudyDate = ds.AcquisitionDate = ds.ContentDate = "20240314"
    ds.StudyTime, ds.AccessionNumber, ds.StudyID = "102233", "A-99812", "1"
    ds.InstitutionName, ds.StationName = "General Hospital", "ECHO-ROOM-3"
    ds.ReferringPhysicianName, ds.OperatorsName = "Miller^Carol", "Jones^Peter"
    ds.Manufacturer, ds.ManufacturerModelName = "Made-up Scanners", "Model 7"
    ds.StudyDescription = f"Follow-up of {name.replace('^', ' ')}"
    ds.add_new((0x0011, 0x0010), "LO", "MADE-UP PRIVATE")
    ds.add_new((0x0011, 0x1001), "LO", f"copy of {name}")
    region = Dataset()
    region.RegionSpatialFormat, region.RegionDataType, region.RegionFlags = 1, 1, 0
    region.PhysicalUnitsXDirection = region.PhysicalUnitsYDirection = 3
    region.PhysicalDeltaX = region.PhysicalDeltaY = PIXEL_MM / 10  # cm
    region.RegionLocationMinX0, region.RegionLocationMinY0 = 0, 0
    region.RegionLocationMaxX1, region.RegionLocationMaxY1 = SCREEN[1] - 1, SCREEN[0] - 1
    ds.SequenceOfUltrasoundRegions = Sequence([region])
    ds.Modality, ds.SeriesNumber, ds.InstanceNumber, ds.ImageType = "US", 1, 1, ["ORIGINAL", "PRIMARY"]
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = *frames.shape[1:], 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit, ds.PixelRepresentation = 7, 0
    if len(frames) > 1:
        ds.NumberOfFrames, ds.FrameTime, ds.FrameIncrementPointer = len(frames), f"{1000 / FPS:g}", 0x00181063
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.PixelData = frames.tobytes()
    ds["PixelData"].VR = "OB"
    ds.save_as(path, enforce_file_format=True)
