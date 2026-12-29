"""The quick look into a header has to agree with the opened file, whatever program wrote it."""

from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
import time
import tracemalloc
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.datadict import tag_for_keyword
from pydicom.encaps import encapsulate, generate_frames
from pydicom.pixels import iter_pixels
from pydicom.uid import (
    DeflatedExplicitVRLittleEndian,
    EnhancedUSVolumeStorage,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    HTJ2KLossless,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    JPEGLosslessSV1,
    RLELossless,
)

import synthetic
from synthetic import write_dicom
from ultrasound_deidentification import decoder, files
from ultrasound_deidentification._slicer.dicom_header import MAKER, MODEL
from ultrasound_deidentification.clean_copies import write_video
from ultrasound_deidentification.config import usable_cores, usable_memory
from ultrasound_deidentification.deidentify import load_files
from ultrasound_deidentification.files import (
    DEFAULT_FPS,
    DataError,
    Pixels,
    as_shown,
    content_type,
    file_stem,
    file_type,
    preview,
    read_dicom,
    read_pixels,
)
from ultrasound_deidentification.originals import kind_of, opened, size_when_open
from ultrasound_deidentification.tables import whole_or_nothing


def _write_all_kinds(folder: Path) -> list[Path]:
    rng = np.random.default_rng(0)
    grey = rng.integers(0, 255, (40, 60), np.uint8)
    Image.fromarray(grey).save(folder / "grey.png")
    Image.fromarray(np.dstack([grey] * 3)).save(folder / "colour.bmp")
    Image.fromarray(grey.astype(np.uint16) * 200).save(folder / "sixteen_bits.png")
    Image.fromarray(grey.astype(np.float32) / 255).save(folder / "fractions.tif")
    turned = Image.Exif()
    turned[0x0112] = 6  # stored lying on its side
    Image.fromarray(grey).save(folder / "photo.jpg", exif=turned)
    for name, frames in (("still.dcm", synthetic.gallbladder().frames), ("cine.dcm", synthetic.heart(3).frames)):
        synthetic.write_dicom(folder / name, frames, "Doe^Jane", "1", "19500101", "F")
    film = cv2.VideoWriter(str(folder / "film.avi"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), 30, (60, 40))
    for _ in range(5):
        film.write(np.dstack([grey] * 3))
    film.release()
    volume = rng.integers(0, 255, (60, 40, 4), np.uint8)
    # Columns run to the patient's back: `read_pixels` swaps the axes to show the picture upright
    for name, affine in (
        ("plain.nii.gz", np.eye(4)),
        ("swapped.nii", np.array([[0, -0.3, 0, 0], [-0.2, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])),
    ):
        file = nib.Nifti1Image(volume, affine)
        file.header.set_xyzt_units("mm", "sec")
        file.header.set_zooms((*file.header.get_zooms()[:2], 0.04))
        nib.save(file, folder / name)
    return sorted(folder.iterdir())


def test_every_kind_of_file_is_opened_and_its_preview_is_its_middle_frame(tmp_path: Path) -> None:
    files = _write_all_kinds(tmp_path)
    assert len(files) == 10
    for path in files:
        frames = as_shown(read_pixels(path, colour=True))
        assert frames.dtype == np.uint8 and frames.any(), path.name
        assert np.array_equal(preview(path), frames[len(frames) // 2]), path.name


def test_deep_grey_levels_are_rounded_not_cut() -> None:
    assert as_shown(Pixels(np.array([[[0.0, 127.6, 255.0]]], np.float32), finished=True)).tolist() == [[[0, 128, 255]]]
    assert as_shown(Pixels(np.array([[[0, 32768, 65535]]], np.uint16))).tolist() == [[[0, 128, 255]]]


# Pictures from other programs


@pytest.mark.parametrize("shape", ["(x, y, 1, time)", "(x, y, time)"])
def test_a_nifti_video(tmp_path, shape):
    frames = np.random.default_rng(0).integers(0, 255, (5, 30, 40), np.uint8)
    array = frames.T[:, :, None] if "1" in shape else frames.T
    image = nib.Nifti1Image(array, np.diag([-0.2, -0.2, 1, 1]))
    image.header.set_zooms((0.2, 0.2, 1, 0.05) if "1" in shape else (0.2, 0.2, 0.05))
    image.header.set_xyzt_units("mm", "sec")
    nib.save(image, tmp_path / "clip.nii.gz")
    pixels = read_pixels(tmp_path / "clip.nii.gz")
    assert pixels.frames.shape == (5, 30, 40) and pixels.fps == pytest.approx(20)
    assert np.array_equal(pixels.frames, frames)


def test_a_tiff_stack_is_a_video_and_a_preview_page_is_not(tmp_path):
    frames = [np.random.default_rng(k).integers(0, 255, (30, 40), np.uint8) for k in range(4)]
    cv2.imwritemulti(str(tmp_path / "stack.tif"), frames)
    assert np.array_equal(read_pixels(tmp_path / "stack.tif").frames, frames)
    small = Image.fromarray(frames[1][::4, ::4])
    Image.fromarray(frames[0]).save(tmp_path / "preview.tif", save_all=True, append_images=[small])
    assert np.array_equal(read_pixels(tmp_path / "preview.tif").frames, frames[:1])


@pytest.mark.parametrize(("name", "codec"), [("a.mpg", "mpg1"), ("a.mpeg", "MPG2"), ("a.webm", "VP80")])
def test_videos_of_older_scanners_and_of_browsers(name, codec, tmp_path):
    video = cv2.VideoWriter(str(tmp_path / name), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*codec), 25, (64, 48))
    for value in range(0, 240, 20):
        video.write(np.full((48, 64, 3), value, np.uint8))
    video.release()
    pixels = read_pixels(tmp_path / name)
    assert pixels.frames.shape == (12, 48, 64) and pixels.fps == 25 and not pixels.warning
    assert np.abs(pixels.frames.mean((1, 2)) - np.arange(0, 240, 20)).max() < 6


@pytest.mark.skipif(sys.platform in ("win32", "darwin"), reason="these systems allow no such name")
def test_a_video_whose_name_is_no_text(tmp_path):
    """OpenCV ended the whole program: the name comes from an old disk, where an accent is a single byte."""
    folder = tmp_path / os.fsdecode(b"clinique g\xe9n\xe9rale")
    folder.mkdir()
    write_video(tmp_path / "a.avi", np.repeat(synthetic.heart(6).frames[..., None], 3, -1), 25)
    expected, path = read_pixels(tmp_path / "a.avi", colour=True), folder / os.fsdecode(b"caf\xe9.avi")
    shutil.copy(tmp_path / "a.avi", path)
    opened_files = len(os.listdir("/proc/self/fd")) if sys.platform == "linux" else 0
    pixels = read_pixels(path, colour=True)
    assert np.array_equal(pixels.frames, expected.frames) and pixels.fps == expected.fps and not pixels.warning
    assert np.array_equal(preview(path), expected.frames[3])
    assert size_when_open(path, "video") == expected.frames.nbytes
    if sys.platform == "linux":
        assert len(os.listdir("/proc/self/fd")) == opened_files


def test_a_dicom_file_that_was_cut_off_is_named_without_its_content(tmp_path):
    path = tmp_path / "cut.dcm"
    write_dicom(path, np.full((2, 40, 60), 90, np.uint8), "Doe^Jane", "77123", "19700102", "F")
    file = pydicom.dcmread(path)
    file.PixelData = file.PixelData[:1000]
    file.save_as(path)
    with pytest.raises(DataError, match="contains 1000 bytes of pixel data, but the header specifies 4800") as error:
        read_pixels(path)
    assert "Jane" not in str(error.value)


@pytest.mark.parametrize("syntax", [ExplicitVRLittleEndian, ImplicitVRLittleEndian], ids=["explicit", "implicit"])
@pytest.mark.parametrize(
    "fields",
    [
        {"PixelSpacing": "0.1"},
        {"PixelSpacing": "Mustermann\\0.1"},
        {"PixelSpacing": "0.1\\0.1\\0.1"},
        {"FrameTime": "Mustermann"},
        {"FrameTime": "-5"},
        {"FrameTime": "19770309"},
        {"FrameTimeVector": "0\\Mustermann"},
        {"FrameTimeVector": "0", "CineRate": "Mustermann"},
        {"SequenceOfUltrasoundRegions": "Muster"},  # too short for an entry of a sequence, so it cannot be read
    ],
    ids=lambda fields: ", ".join(f"{key} {value}" for key, value in fields.items()),
)
def test_a_wrong_entry_in_the_header_does_not_block_a_good_picture(fields, syntax, tmp_path):
    folder, path = tmp_path / "scans", tmp_path / "scans/scan.dcm"
    folder.mkdir()
    write_dicom(path, synthetic.heart(3).frames, "Doe^Jane", "1", "19500101", "F")
    file = pydicom.dcmread(path)
    for keyword in ("FrameTime", "SequenceOfUltrasoundRegions"):
        del file[keyword]
    for keyword, value in fields.items():
        file.add_new(tag_for_keyword(keyword), "LO", value.split("\\"))  # in any other field, pydicom would refuse it
    file.file_meta.TransferSyntaxUID = syntax
    file.save_as(path, enforce_file_format=True)

    pixels = read_pixels(path)
    assert pixels.fps == DEFAULT_FPS and not pixels.fps_known
    session = load_files(folder)
    session.approve(0)
    summary = session.export(options=(MAKER, MODEL))
    clean = pydicom.dcmread(next(summary.out_dir.glob("*.dcm")))
    assert (
        summary.exported == 1 and "SequenceOfUltrasoundRegions" not in clean and clean.FrameTime == 1000 / DEFAULT_FPS
    )
    assert b"Muster" not in Path(clean.filename).read_bytes()
    # Where a part of the header cannot be read, the name of the scanner cannot be compared with all names in it
    damaged = "SequenceOfUltrasoundRegions" in fields and syntax == ImplicitVRLittleEndian
    assert clean.Manufacturer == ("" if damaged else "Made-up Scanners")


def test_the_time_between_frames_is_found_wherever_it_stands(tmp_path):
    path = tmp_path / "scan.dcm"
    write_dicom(path, synthetic.heart(3).frames, "Doe^Jane", "1", "19500101", "F")
    for fields, fps in (
        ({"FrameTime": 25}, 40),
        ({"FrameTime": 5000}, 0.2),  # one picture every five seconds
        ({"FrameTimeVector": [0, 20, 30]}, 40),
        # The pointer says which of the two counts
        ({"FrameTime": 25, "FrameTimeVector": [0, 100, 100], "FrameIncrementPointer": 0x00181065}, 10),
        ({"FrameTime": 25, "FrameTimeVector": [0, 100, 100], "FrameIncrementPointer": 0x00181063}, 40),
        ({"FrameTime": 25, "FrameTimeVector": [0, -100, 300], "FrameIncrementPointer": 0x00181065}, 40),
        ({"FrameTime": 0, "CineRate": 33}, 33),
        ({"RecommendedDisplayFrameRate": 12}, 12),
    ):
        file = pydicom.dcmread(path)
        del file.FrameTime
        for keyword, value in fields.items():
            setattr(file, keyword, value)
        file.save_as(tmp_path / "changed.dcm")
        assert read_pixels(tmp_path / "changed.dcm").fps == pytest.approx(fps), fields


def _scan(path: Path, frames: np.ndarray | None = None, **changes) -> Path:
    """A DICOM file as a scanner writes it, with some fields changed. None takes a field away."""
    frames = synthetic.heart(3).frames if frames is None else frames
    grey = frames if frames.ndim == 3 else frames[..., 0]
    write_dicom(path, grey, "Doe^Jane", "1", "19500101", "F")
    file = pydicom.dcmread(path)
    file.PixelData = frames.tobytes()
    if frames.ndim == 4:
        file.SamplesPerPixel, file.PhotometricInterpretation, file.PlanarConfiguration = 3, "RGB", 0
    file.BitsAllocated = file.BitsStored = 8 * frames.dtype.itemsize
    file.HighBit, file.PixelRepresentation = file.BitsStored - 1, int(frames.dtype.kind == "i")
    for keyword, value in changes.items():
        if value is None:
            del file[keyword]
        else:
            setattr(file, keyword, value)
    file.save_as(path)
    return path


def _jpeg(frame: np.ndarray, **options) -> bytes:
    content = io.BytesIO()
    Image.fromarray(frame).save(content, "JPEG", quality=85, **options)
    return content.getvalue()


def _jpeg_scan(path: Path, coded: list[bytes], pieces: int = 1, **changes) -> Path:
    file = pydicom.dcmread(_scan(path, **changes))
    file.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    file.PixelData = encapsulate(coded, fragments_per_frame=pieces)
    file["PixelData"].is_undefined_length = True
    file.save_as(path)
    return path


@pytest.mark.parametrize("kind", ["colour", "grey", "turned", "marked as RGB", "odd size", "in pieces"])
def test_jpeg_frames_are_the_same_as_with_pydicom(kind, tmp_path):
    size = (97, 131) if kind == "odd size" else (96, 128)
    noise = np.random.default_rng(0).integers(0, 255, (20, *size, 3), np.uint8)  # more frames than are opened at once
    frames = np.stack([cv2.GaussianBlur(frame, (0, 0), 2) for frame in noise])
    frames = frames[..., 0] if kind == "grey" else frames
    turned = Image.Exif()
    turned[0x0112] = 6  # says that the picture lies on its side. DICOM knows no such mark
    # RGB: colours as they are, with Adobe's mark for that
    options = {"turned": {"exif": turned}, "marked as RGB": {"keep_rgb": True}}.get(kind, {})
    path = _jpeg_scan(
        tmp_path / "scan.dcm",
        [_jpeg(frame, **options) for frame in frames],
        pieces=3 if kind == "in pieces" else 1,
        frames=frames,
        PhotometricInterpretation={"grey": "MONOCHROME2", "marked as RGB": "RGB"}.get(kind, "YBR_FULL_422"),
    )
    expected = np.stack(list(iter_pixels(path))).astype(int)
    opened = read_dicom(path, colour=True)
    assert opened.frames.shape == expected.shape and not opened.warning
    assert np.abs(opened.frames - expected).max() <= 1
    assert np.array_equal(read_dicom(path, colour=True, only=18).frames[0], opened.frames[18])


def test_jpeg_frames_that_are_damaged_or_missing(tmp_path):
    first, second, third = (_jpeg(frame) for frame in synthetic.heart(3).frames)
    for damaged in (second[:900], b"no picture "):
        with pytest.raises(DataError, match="compressed pixel data could not be decoded"):
            read_dicom(_jpeg_scan(tmp_path / "scan.dcm", [first, damaged, third]))
    opened = read_dicom(_jpeg_scan(tmp_path / "scan.dcm", [first, second]))
    assert len(opened.frames) == 2 and "should contain 3 frames, but only 2 could be read" in opened.warning
    opened = read_dicom(_jpeg_scan(tmp_path / "scan.dcm", [first, second, third], NumberOfFrames=2))
    assert len(opened.frames) == 2 and "contains 3 frames, but its header specifies 2" in opened.warning


COMPRESSIONS = [
    "JPEGBaselineProcess1",
    "JPEGExtendedProcess2_4",
    "JPEGLosslessProcess14",
    "JPEGLosslessProcess14_1",
    "JPEGLSLossless",
    "JPEGLSNearLossless",
    "JPEG2000Lossless",
    "JPEG2000",
]


def _compress(path: Path, kind: str) -> Path:
    gdcm = pytest.importorskip("gdcm")
    reader, change, writer = gdcm.ImageReader(), gdcm.ImageChangeTransferSyntax(), gdcm.ImageWriter()
    reader.SetFileName(str(path))
    assert reader.Read()
    change.SetTransferSyntax(gdcm.TransferSyntax(getattr(gdcm.TransferSyntax, kind)))
    change.SetInput(reader.GetImage())
    assert change.Change()
    writer.SetFileName(str(path))
    writer.SetFile(reader.GetFile())
    writer.SetImage(change.GetOutput())
    assert writer.Write()
    return path


@pytest.mark.parametrize("colour", [False, True], ids=["grey", "colour"])
@pytest.mark.parametrize("kind", COMPRESSIONS)
def test_every_kind_of_compression(kind, colour, tmp_path):
    frames = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8), (0, 0), 2)[None]
    path = _compress(_scan(tmp_path / "scan.dcm", frames if colour else frames[..., 0]), kind)
    expected = np.stack(list(iter_pixels(path, raw="Lossless" in kind)))
    opened = read_dicom(path, colour=True).frames
    assert opened.shape == expected.shape and np.abs(opened.astype(int) - expected).max() <= 1
    assert "Lossless" not in kind or np.array_equal(opened, frames if colour else frames[..., 0])


@pytest.mark.parametrize("kind", COMPRESSIONS)
def test_a_compressed_picture_of_another_size_than_its_header_says(kind, tmp_path):
    """The rows were filled with the pixels as they came, and the slanted picture passed for a good one."""
    frames = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8), (0, 0), 2)[None]
    path = _compress(_scan(tmp_path / "scan.dcm", frames), kind)
    file, reason = pydicom.dcmread(path), "compressed image has 64 x 48 pixels with 3 values each"
    for rows, columns in ((64, 48), (24, 128), (48, 63), (49, 64)):
        file.Rows, file.Columns = rows, columns
        file.save_as(path)
        with pytest.raises(DataError, match=f"{reason}, but its header specifies {columns} x {rows} with 3"):
            read_dicom(path, colour=True)
    file.Rows, file.Columns, file.SamplesPerPixel, file.PhotometricInterpretation = 48, 64, 1, "MONOCHROME2"
    file.save_as(path)
    with pytest.raises(DataError, match=f"{reason}, but its header specifies 64 x 48 with 1"):
        read_dicom(path)


def test_rows_that_a_program_added_before_compression_are_left_out(tmp_path):
    frames = np.random.default_rng(0).integers(0, 255, (1, 48, 64), np.uint8)
    file = pydicom.dcmread(_compress(_scan(tmp_path / "scan.dcm", frames), "JPEGLSLossless"))
    file.Rows = 44
    file.save_as(tmp_path / "scan.dcm")
    assert np.array_equal(read_dicom(tmp_path / "scan.dcm").frames, frames[:, :44])


def test_a_picture_that_ends_gdcm_does_not_end_this_program(tmp_path, monkeypatch):
    commands, start = [], subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda words, **options: commands.append(words) or start(words, **options))
    # GDCM 3.2 ends the whole program if a header says 7 bits and the picture has 8
    path = _jpeg_scan(tmp_path / "Doe_Jane.dcm", [_jpeg(frame) for frame in synthetic.heart(3).frames], BitsStored=7)
    with contextlib.suppress(DataError):
        read_dicom(path)
    path = _compress(_scan(tmp_path / "Doe_Jane.dcm", synthetic.gallbladder().frames), "JPEGLSLossless")
    assert len(read_dicom(path).frames) == 1
    file = pydicom.dcmread(path)
    file.Rows += 2
    file.save_as(path)
    with pytest.raises(DataError, match="its header specifies"):  # GDCM would end on this one, and never sees it
        read_dicom(path)
    assert len(commands) == 2 and "Doe" not in str(commands)  # other people can see the commands that run


def _stand_in(monkeypatch, code: str) -> None:
    """Another program in the place of the one that opens pictures with GDCM."""
    start = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda words, **options: start([sys.executable, "-c", code], **options))


def test_the_program_that_opens_pictures_runs_nothing_from_the_folder_of_the_user(monkeypatch, tmp_path):
    """Python 3.10 knows no PYTHONSAFEPATH, and took a json.py in the current folder for its own module."""
    path = _compress(_scan(tmp_path / "scan.dcm", synthetic.gallbladder().frames), "JPEGLSLossless")
    (tmp_path / "json.py").write_text("import pathlib\npathlib.Path(__file__).with_name('was_run').touch()\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    assert len(list(decoder.decoded_apart(path, 0, 1))) == 1 and not (tmp_path / "was_run").exists()


def test_a_picture_on_which_gdcm_never_comes_back_is_given_up(monkeypatch, tmp_path):
    monkeypatch.setattr(decoder, "PATIENCE", 1)
    monkeypatch.setattr(decoder, "TICK", 0.1)
    path = _compress(_scan(tmp_path / "scan.dcm", synthetic.gallbladder().frames), "JPEGLSLossless")
    _stand_in(monkeypatch, "import time; time.sleep(20)")
    began = time.monotonic()
    with pytest.raises(DataError, match="could not be decoded"):
        read_dicom(path)
    assert time.monotonic() - began < 15


def test_several_programs_that_never_come_back_are_given_up_together(monkeypatch, tmp_path):
    """Another program then started over and waited as long again: ten minutes in place of five."""
    monkeypatch.setattr(decoder, "PATIENCE", 1)
    monkeypatch.setattr(decoder, "TICK", 0.1)
    started, start = [], subprocess.Popen
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda words, **options: (
            started.append(words) or start([sys.executable, "-c", "import time; time.sleep(20)"], **options)
        ),
    )
    with pytest.raises(TimeoutError):
        list(decoder.decoded_together(tmp_path / "scan.dcm", 0, 12, False, 4))
    assert len(started) == 4


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such alarm")
def test_a_stuck_program_ends_even_if_nobody_is_left_to_end_it(tmp_path):
    """After the app was killed, it stayed, and kept a processor core busy until the computer was shut down."""
    # PyDLL keeps the lock of the interpreter while it runs, as GDCM does. So no other thread could end the program
    code = """
import ctypes
import pydicom.pixels
from ultrasound_deidentification import decoder
pydicom.pixels.iter_pixels = lambda *_, **__: (ctypes.PyDLL(None).sleep(60) for _ in range(1))
decoder.PATIENCE = 1
decoder._main()
"""
    order = json.dumps([str(tmp_path / "scan.dcm"), 0, 1, False, 1])
    ended = subprocess.run([sys.executable, "-c", code], input=order, text=True, timeout=30, stdout=subprocess.PIPE)
    assert ended.returncode == -signal.SIGALRM


def test_only_the_time_without_a_new_frame_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(decoder, "PATIENCE", 2)
    monkeypatch.setattr(decoder, "TICK", 0.1)
    frame = 'print(\'["|u1", [1, 2]]\\nab\', end="", flush=True)'
    as_sent = "import sys, time\nsys.stdout.reconfigure(newline='\\n')"  # Windows would end the lines in another way
    _stand_in(monkeypatch, f"{as_sent}\nfor _ in range(8): time.sleep(0.4); {frame}\nprint('end')")
    frames = decoder.decoded_apart(tmp_path / "scan.dcm", 0, 8)
    first = next(frames)
    time.sleep(3)  # the program waits for nothing meanwhile
    assert first.tolist() == [[97, 98]] and len(list(frames)) == 7


@pytest.mark.parametrize(
    "changes",
    [
        {"SOPClassUID": EnhancedUSVolumeStorage},
        {"ImageType": ["DERIVED", "PRIMARY", "VOLUME", "NONE"]},
        {"FrameIncrementPointer": 0x00540080},  # the slice vector
    ],
    ids=["enhanced volume", "called a volume", "counts slices"],
)
def test_the_slices_of_a_volume_are_no_video(changes, tmp_path):
    (tmp_path / "scans").mkdir()
    path = _scan(tmp_path / "scans/scan.dcm", **changes)
    with pytest.raises(DataError, match="scan.dcm could not be opened as a DICOM image: it is a 3D volume"):
        read_pixels(path)
    assert "it is a 3D volume" in str(load_files(tmp_path / "scans").problems)


def test_what_only_looks_like_a_volume_is_opened(tmp_path):
    still = _scan(tmp_path / "still.dcm", synthetic.gallbladder().frames, ImageType=["DERIVED", "PRIMARY", "VOLUME"])
    assert len(read_pixels(still).frames) == 1
    no_pointer = _scan(tmp_path / "video.dcm", FrameIncrementPointer=None)  # as some scanners write it
    assert len(read_pixels(no_pointer).frames) == 3


def _colours() -> np.ndarray:
    # Three frames with a red and a grey field, of even width: in 4:2:2, two neighbours share their colour
    frames = np.full((3, 40, 60, 3), 90, np.uint8)
    frames[:, 10:30, 10:30] = 220, 30, 30
    frames[1:, :5] = 30, 30, 220
    return frames


def test_two_pixels_that_share_their_colour_without_compression(tmp_path):
    rgb = _colours()
    y, blue, red = np.moveaxis(
        np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb) for frame in rgb])[..., [0, 2, 1]], -1, 0
    )
    shared = np.stack([y[..., ::2], y[..., 1::2], blue[..., ::2], red[..., ::2]], -1)
    for order in (0, None):  # some scanners do not say in which order the colours stand
        path = _scan(
            tmp_path / "scan.dcm",
            rgb,
            PixelData=shared.tobytes(),
            PhotometricInterpretation="YBR_FULL_422",
            PlanarConfiguration=order,
        )
        frames = read_pixels(path, colour=True).frames
        assert frames.shape == rgb.shape and np.abs(frames.astype(int) - rgb).max() <= 3
        assert np.array_equal(preview(path), frames[1])


def test_lossless_jpeg_has_the_colours_that_its_header_says(tmp_path):
    rgb = _colours()[1:2]
    file = pydicom.dcmread(_compress(_scan(tmp_path / "lossless.dcm", rgb), "JPEGLosslessProcess14_1"))
    assert file.file_meta.TransferSyntaxUID == JPEGLosslessSV1 and file.PhotometricInterpretation == "RGB"
    # The mark that most programs put into a JPEG picture. By its own rules, the colours would be YBR.
    picture = next(generate_frames(file.PixelData, number_of_frames=1))
    mark = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    file.PixelData = encapsulate([picture[:2] + mark + picture[2:]])
    file.save_as(tmp_path / "marked.dcm")
    for name in ("lossless.dcm", "marked.dcm"):
        assert np.array_equal(read_pixels(tmp_path / name, colour=True).frames, rgb), name


def _run_lengths(pixels: bytes) -> bytes:
    # One segment without any repeated pixel: always a count, and then up to 128 pixels (PS3.5, Annex G)
    parts = [pixels[k : k + 128] for k in range(0, len(pixels), 128)]
    content = b"".join(bytes([len(part) - 1]) + part for part in parts)
    return b"".join(n.to_bytes(4, "little") for n in (1, 64, *[0] * 14)) + content


def _palette_scan(path: Path, frames: np.ndarray, colours: np.ndarray, first: int = 0, segmented: bool = False) -> Path:
    file = pydicom.dcmread(_scan(path, frames, PhotometricInterpretation="PALETTE COLOR"))
    for name, table in zip(("Red", "Green", "Blue"), colours.T):
        field = f"{name}PaletteColorLookupTableDescriptor"
        file.add_new(tag_for_keyword(field), "US", [len(table), first, 16])
        if segmented:  # one part, with every color in it
            table = np.array([0, len(table), *table])
        field = f"{'Segmented' * segmented}{name}PaletteColorLookupTableData"
        setattr(file, field, table.astype("<u2").tobytes())
    file.save_as(path)
    return path


@pytest.mark.parametrize("segmented", [False, True], ids=["table", "segments"])
@pytest.mark.parametrize("first", [0, 3])
@pytest.mark.parametrize("deep", [True, False], ids=["16 bits", "8 bits in 16"])
def test_the_palette_and_not_the_picture_says_how_bright_its_colours_are(deep, first, segmented, tmp_path):
    """A dark picture with a palette of 16 bits came out up to 256 times too bright."""
    grey = np.arange(256)
    colours = np.column_stack([grey, grey // 2, grey // 4])
    stored = colours * 257 // 2 if deep else colours
    expected = stored >> 8 if deep else stored
    dark = np.full((2, 24, 32), 1 + first, np.uint8)
    frames = dark.copy()
    frames[1, 4:20, 4:20] = 200
    path = _palette_scan(tmp_path / "scan.dcm", frames, stored, first, segmented)
    opened = read_dicom(path, colour=True).frames
    assert np.array_equal(opened, expected[frames.astype(int) - first])
    for number in range(2):
        assert np.array_equal(read_dicom(path, colour=True, only=number).frames[0], opened[number])
    path = _palette_scan(tmp_path / "scan.dcm", dark, stored, first, segmented)
    assert np.array_equal(read_dicom(path, colour=True).frames, expected[dark.astype(int) - first])


def test_the_colours_of_a_palette_count_for_the_memory(tmp_path):
    """Each pixel is one number in the file, and three when it is open."""
    path = _palette_scan(
        tmp_path / "scan.dcm", np.full((2, 24, 32), 9, np.uint8), np.column_stack([np.arange(256)] * 3)
    )
    with opened(path, "DICOM") as picture:
        assert size_when_open(path, "DICOM") == picture.frames.nbytes == 2 * 24 * 32 * 3


@pytest.mark.parametrize("wrong", ["descriptor", "one number", "colours"])
def test_a_damaged_palette_gives_the_usual_message(wrong, tmp_path):
    grey = np.arange(256)
    path = _palette_scan(tmp_path / "scan.dcm", np.full((1, 24, 32), 9, np.uint8), np.column_stack([grey] * 3))
    file = pydicom.dcmread(path)
    if wrong == "descriptor":
        del file.RedPaletteColorLookupTableDescriptor
    elif wrong == "one number":
        file.RedPaletteColorLookupTableDescriptor = 256
    else:
        del file.GreenPaletteColorLookupTableData
    file.save_as(path)
    with pytest.raises(DataError, match="could not be"):
        read_dicom(path)


@pytest.mark.parametrize("name", ["scan.ima", "1.2.840.113", "IM_0001", "1.2.840.a7"])
def test_a_dicom_file_is_recognised_whatever_its_ending(name, tmp_path):
    path = _scan(tmp_path / name)
    assert kind_of(path) == "DICOM" and content_type(path) == ".dcm" and file_stem(path) == name
    assert np.array_equal(preview(path), as_shown(read_pixels(path, colour=True))[1])


def test_other_files_keep_their_kind(tmp_path):
    for name, kind in (("notes.txt", ".txt"), ("notes", ""), ("a.123", ".123"), ("a.nii.gz", ".nii.gz"), ("a.B", ".b")):
        (tmp_path / name).write_bytes(b"nothing")
        assert content_type(tmp_path / name) == kind
    for name in ("scan.png", "scan.nii.gz", "DICOMDIR"):  # a known ending counts, and a directory holds no picture
        assert content_type(_scan(tmp_path / name)) == file_type(tmp_path / name)
    assert content_type(tmp_path / "missing.ima") == ".ima"


def test_a_run_length_picture_without_its_last_pixels(tmp_path):
    frames = np.zeros((3, 40, 60), np.uint8)
    frames[:, :30] = np.random.default_rng(0).integers(0, 255, (3, 30, 60))
    file = pydicom.dcmread(_scan(tmp_path / "scan.dcm", frames))
    file.file_meta.TransferSyntaxUID = RLELossless
    for missing in (0, 1, 80):  # an old scanner leaves out one pixel; more than a row is a damaged file
        file.PixelData = encapsulate([_run_lengths(frame.tobytes()[: 2400 - missing]) for frame in frames])
        file.save_as(tmp_path / "short.dcm")
        if missing < 60:
            assert np.array_equal(read_pixels(tmp_path / "short.dcm").frames, frames)
            assert np.array_equal(preview(tmp_path / "short.dcm"), frames[1])
        else:
            with pytest.raises(DataError, match="compressed pixel data could not be decoded"):
                read_pixels(tmp_path / "short.dcm")


@pytest.mark.parametrize(
    "dtype, factor, changes, brightest",
    [
        (np.uint16, 257, {}, 255),  # all 16 bits
        (np.uint16, 4, {}, 255),  # 10 bits that are called 16
        (np.uint16, 4, {"WindowCenter": 512, "WindowWidth": 1024}, 255),  # and the header says so
        (np.uint16, 4, {"WindowCenter": [1024, 40], "WindowWidth": [2048, 80]}, 127),  # the first of two counts
        (np.uint16, 4, {"WindowCenter": 1, "WindowWidth": 1}, 255),  # nonsense
        (np.uint16, 4, {"WindowCenter": 512, "WindowWidth": 1024, "RescaleSlope": 2, "RescaleIntercept": 0}, 255),
        (np.uint8, 0.1, {"WindowCenter": 13, "WindowWidth": 26}, 255),
        (np.uint8, 0.1, {}, 25),  # a dark picture is no other bit depth
        (np.uint8, 1, {"WindowCenter": 10, "WindowWidth": 20}, 255),  # a picture that needs no help stays as it is
        (np.int16, 4, {"WindowCenter": 512, "WindowWidth": 1024}, 255),
    ],
)
def test_a_picture_is_as_bright_as_a_viewer_shows_it(dtype, factor, changes, brightest, tmp_path):
    grey = np.tile(np.arange(256), (3, 40, 1))  # a wedge from black to white
    path = _scan(tmp_path / "scan.dcm", (grey * factor).astype(dtype), **changes)
    if "RescaleSlope" in changes:  # the window is meant for the values after this step
        brightest = 255
    shown = as_shown(read_pixels(path))
    assert shown.min() == 0 and abs(int(shown.max()) - brightest) <= 2
    assert np.abs(shown.astype(int) - grey * brightest / 255).max() <= 0.02 * 255 + (6 if factor < 1 else 0) or (
        "RescaleSlope" in changes
    )


@pytest.mark.parametrize(
    "files, cores",
    [
        ({}, 64),  # no Linux, or no limit
        ({"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/cpu.max": "150000 100000\n"}, 1.5),  # inside a container
        ({"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/cpu.max": "max 100000\n"}, 64),
        (  # both versions at the same time
            {"proc/self/cgroup": "0::/run\n1:name=systemd:/other\n", "sys/fs/cgroup/run/cpu.max": "150000 100000\n"},
            1.5,
        ),
        ({"proc/self/cgroup": "1:cpu:/\n", "sys/fs/cgroup/cpu.max": "150000 100000\n"}, 64),
        (
            {  # a service of the system: the limit of the group above counts as well, and one level sets none
                "proc/self/cgroup": "0::/user.slice/app.slice/run.scope\n",
                "sys/fs/cgroup/user.slice/cpu.max": "200000 100000\n",
                "sys/fs/cgroup/user.slice/app.slice/run.scope/cpu.max": "max 100000\n",
            },
            2,
        ),
        ({"sys/fs/cgroup/cpu/cpu.cfs_quota_us": "25000\n", "sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n"}, 0.25),
        ({"sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1\n", "sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n"}, 64),
        ({"proc/self/cgroup": "nonsense", "sys/fs/cgroup/cpu.max": "many\n"}, 64),
    ],
)
def test_a_limit_on_processor_time_counts_as_fewer_cores(files, cores, monkeypatch, tmp_path):
    """OpenCV sees all cores of the computer. With four threads on one core's worth of time, a folder took 39 to 52 s
    in place of 30 s."""
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.sched_getaffinity", lambda _: range(64), raising=False)
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content, encoding="ascii")
    assert usable_cores(tmp_path) == cores


@pytest.mark.parametrize(
    "files, gigabytes",
    [
        ({}, 16),
        ({"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.max": f"{2 << 30}\n"}, 2),  # inside a container
        ({"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.max": "max\n"}, 16),
        (
            {  # the limit of the group above counts as well
                "proc/self/cgroup": "0::/user.slice/run.scope\n",
                "sys/fs/cgroup/user.slice/memory.max": f"{4 << 30}\n",
                "sys/fs/cgroup/user.slice/run.scope/memory.max": "max\n",
            },
            4,
        ),
        ({"sys/fs/cgroup/memory/memory.limit_in_bytes": f"{3 << 30}\n"}, 3),
        ({"sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n"}, 16),  # no limit, in version 1
        ({"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.max": "a lot\n"}, 16),
    ],
)
def test_a_limit_on_memory_counts_as_a_smaller_computer(files, gigabytes, monkeypatch, tmp_path):
    monkeypatch.setattr("os.sysconf", {"SC_PHYS_PAGES": 4 << 20, "SC_PAGE_SIZE": 4096}.get, raising=False)
    monkeypatch.delattr("ctypes.windll", raising=False)
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content, encoding="ascii")
    assert usable_memory(tmp_path) == gigabytes << 30


@pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="the memory of other systems works in another way")
def test_memory_goes_back_to_the_system_when_pictures_are_closed():
    """The program held 1.6 GB where 1.1 GB were in use, and 0.9 GB after the last file."""
    code = """
import os
import numpy as np
from ultrasound_deidentification import files
used = lambda: int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") >> 20
first = np.ones(30 << 20, np.uint8)
del first  # from now on, the C library would keep blocks of this size
before, pictures, small = used(), [], []
for _ in range(40):
    pictures.append(np.ones(8 << 20, np.uint8))
    small.append(bytearray(100_000))  # it lies above the picture, whose place the C library would keep therefore
full = used()
pictures.clear()
print(full - before, used() - before)
"""
    full, left = map(int, subprocess.check_output([sys.executable, "-c", code], text=True).split())
    assert full > 300 and left < 40


def test_every_system_says_how_much_memory_it_has():
    assert 1 << 28 < usable_memory() < 1 << 44


@pytest.mark.parametrize("dark_is_high", [False, True], ids=["MONOCHROME2", "MONOCHROME1"])
def test_a_deep_cine_loop_never_takes_many_times_its_memory(dark_is_high, tmp_path):
    """Scaled all at once, a loop of 16 bits took twelve times the memory of its opened frames for a moment: 1.4 GB
    for 150 frames of 1024 x 768, which a computer with 4 GB does not have to spare."""
    levels = np.random.default_rng(0).integers(0, 256, (40, 120, 160))
    path = _scan(
        tmp_path / "loop.dcm",
        (levels * 257).astype(np.uint16),
        PhotometricInterpretation="MONOCHROME1" if dark_is_high else "MONOCHROME2",
    )
    tracemalloc.start()
    try:
        shown = as_shown(read_pixels(path))
        highest = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert np.array_equal(shown, 255 - levels if dark_is_high else levels)
    assert highest < 8 * shown.nbytes  # the stored 16 bits, their 32 bits for `read_frames`, and the 8 that are shown


def test_a_compression_that_needs_another_package_is_named(tmp_path):
    (tmp_path / "scans").mkdir()
    path = _scan(tmp_path / "scan.dcm")
    file = pydicom.dcmread(path)
    file.PixelData = encapsulate([b"not really compressed"] * 3)
    file.file_meta.TransferSyntaxUID = HTJ2KLossless
    file.save_as(path)
    for ending, said in (
        ("201", "pip install pylibjpeg-openjpeg .* --with pylibjpeg-openjpeg"),
        ("110", "unknown to the DICOM standard"),
        ("205", "JPIP HTJ2K Referenced Deflate"),
    ):
        other = tmp_path / f"scans/scan_{ending}.dcm"
        other.write_bytes(path.read_bytes().replace(HTJ2KLossless.encode(), f"{HTJ2KLossless[:-3]}{ending}".encode()))
        with pytest.raises(DataError, match=f"{other.name} .*its compression .*{said}"):
            read_pixels(other)
    problems = load_files(tmp_path / "scans").problems
    assert len(problems) == 3 and all("its compression (" in problem.what for problem in problems)


def png(width: int, height: int, *parts: tuple[bytes, bytes]) -> bytes:
    """A PNG file with a header and these parts, each with a correct checksum."""
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    row = b""
    for name, content in ((b"IHDR", header), *parts, (b"IEND", b"")):
        row += struct.pack(">I", len(content)) + name + content + struct.pack(">I", zlib.crc32(name + content))
    return b"\x89PNG\r\n\x1a\n" + row


def big_tiff(*sizes: tuple[int, int]) -> bytes:
    """The kind of TIFF for files above 4 GB, with a page of each width and height, but without their pixels."""
    content = b"II+\0" + struct.pack("<HHQ", 8, 0, 16)
    for width, height in sizes:
        fields = ((256, width), (257, height), (258, 8), (259, 1), (262, 1), (273, 16), (278, height), (279, 1))
        page = struct.pack("<Q", len(fields)) + b"".join(struct.pack("<HHQQ", tag, 4, 1, n) for tag, n in fields)
        is_last = (width, height) == sizes[-1]
        content += page + struct.pack("<Q", 0 if is_last else len(content) + len(page) + 8)
    return content


def test_a_small_file_that_claims_to_be_gigantic_is_refused(tmp_path):
    path = tmp_path / "scan.png"
    for side, message in ((9_000, "81 million pixels"), (60_000, "could not be opened")):  # Pillow refuses the second
        path.write_bytes(png(side, side, (b"IDAT", zlib.compress(b"\0" * 1000))))
        with pytest.raises(DataError, match=message):
            read_pixels(path)
    stack = [Image.fromarray(np.zeros((20, 30), np.uint8))] * 3
    stack[0].save(tmp_path / "scan.tif", save_all=True, append_images=stack[1:])
    content = bytearray((tmp_path / "scan.tif").read_bytes())
    at = content.rindex(struct.pack("<HHI", 256, 4, 1) + struct.pack("<I", 30))  # the width of the last page
    content[at + 8 : at + 12] = struct.pack("<I", 100_000_000)
    (tmp_path / "scan.tif").write_bytes(content)
    with pytest.raises(DataError, match="2,000 million pixels"):
        read_pixels(tmp_path / "scan.tif")
    (tmp_path / "scan.tif").write_bytes(big_tiff((30, 20), (60_000, 30_000)))
    with pytest.raises(DataError, match="1,800 million pixels"):
        read_pixels(tmp_path / "scan.tif")


def test_animations_are_refused_before_they_are_decoded(tmp_path):
    # OpenCV 5.1 and earlier ends the whole program on some damaged ones, whatever the ending of their name
    frame = Image.fromarray(np.zeros((20, 30), np.uint8))
    other = Image.fromarray(np.full((20, 30), 200, np.uint8))
    for name in ("scan.png", "scan.tif"):
        frame.save(tmp_path / name, "PNG", save_all=True, append_images=[other])
        with pytest.raises(DataError, match="is an animation"):
            read_pixels(tmp_path / name)


@pytest.mark.parametrize("name", ["scan.png", "scan.jpg", "scan.bmp", "scan.tif"])
def test_damaged_photos_give_one_clear_message(tmp_path, name):
    path = tmp_path / name
    Image.fromarray(np.arange(600, dtype=np.uint8).reshape(20, 30)).save(path)
    whole = path.read_bytes()
    for content in (b"", whole[:2], whole[:20], b"x" * 300):
        path.write_bytes(content)
        with pytest.raises(DataError, match=f"{name} could not be opened as an image"):
            read_pixels(path)


def test_two_threads_can_write_the_same_file_at_the_same_time(tmp_path):
    path = tmp_path / "table.csv"

    def write(letter: str) -> None:
        for _ in range(50):
            with whole_or_nothing(path) as file:
                file.write(letter * 5000)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, "abcd"))  # raises what went wrong in a thread
    content = path.read_text()
    assert len(content) == 5000 and len({*content}) == 1 and [*tmp_path.iterdir()] == [path]


@pytest.mark.parametrize("syntax", ["implicit", "explicit"])
@pytest.mark.parametrize(
    ("colour", "n_frames", "order"), [(False, 1, None), (False, 5, None), (True, 3, 0), (True, 3, 1)]
)
def test_uncompressed_frames_are_those_of_pydicom(tmp_path, syntax, colour, n_frames, order):
    rows, columns = 21, 33  # an odd number of bytes
    shape = (n_frames, rows, columns, 3) if colour else (n_frames, rows, columns)
    shown = np.random.default_rng(3).integers(0, 256, shape, np.uint8)
    file = pydicom.Dataset()
    file.file_meta = pydicom.dataset.FileMetaDataset()
    file.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian if syntax == "implicit" else ExplicitVRLittleEndian
    file.SOPClassUID, file.SOPInstanceUID = "1.2.840.10008.5.1.4.1.1.3.1", pydicom.uid.generate_uid()
    file.Rows, file.Columns, file.NumberOfFrames = rows, columns, n_frames
    file.SamplesPerPixel, file.PhotometricInterpretation = (3, "RGB") if colour else (1, "MONOCHROME2")
    file.BitsAllocated = file.BitsStored = 8
    file.HighBit, file.PixelRepresentation = 7, 0
    if order is not None:
        file.PlanarConfiguration = order
    stored = np.moveaxis(shown, -1, 1) if order else shown
    file.PixelData = stored.tobytes() + b"\0" * (stored.size % 2)
    file.save_as(path := tmp_path / "scan.dcm", enforce_file_format=True)

    assert np.array_equal(read_dicom(path, colour=colour).frames, shown)
    assert np.array_equal(read_dicom(path, colour=colour, only=n_frames - 1).frames, shown[-1:])
    assert np.array_equal(pydicom.dcmread(path).pixel_array.reshape(shape), shown)


def test_the_header_is_not_read_again_for_every_step(tmp_path, monkeypatch):
    """With small images, that took half of the time to open a folder. Once for the plan, once for the work."""
    from test_cleaning import dicom

    dicom(tmp_path / "scans" / "a.dcm", 1)
    read, real = [], pydicom.dcmread
    monkeypatch.setattr(pydicom, "dcmread", lambda file, *more, **how: read.append(file) or real(file, *more, **how))
    session = load_files(tmp_path / "scans", remove_text=False)
    assert len(session.items) == 1
    assert len(read) <= 2


@pytest.mark.parametrize("syntax", ["implicit", "explicit"])
@pytest.mark.parametrize(
    "what",
    [
        {},
        {"PhotometricInterpretation": "MONOCHROME1"},
        {"PixelRepresentation": 1},
        {"BitsStored": 7, "HighBit": 6},
        {"NumberOfFrames": 0},
        {"NumberOfFrames": 2},
        {"NumberOfFrames": 4},
        {"PlanarConfiguration": 1},
        {"PhotometricInterpretation": "RGB", "SamplesPerPixel": 3, "NumberOfFrames": 1},
        {"PhotometricInterpretation": "YBR_FULL", "SamplesPerPixel": 3, "NumberOfFrames": 1, "PlanarConfiguration": 0},
    ],
)
def test_frames_read_directly_are_those_of_pydicom_in_odd_files_too(tmp_path, monkeypatch, syntax, what):
    path = plain_file(tmp_path / "scan.dcm", ImplicitVRLittleEndian if syntax == "implicit" else ExplicitVRLittleEndian)
    file = pydicom.dcmread(path)
    for keyword, value in what.items():
        setattr(file, keyword, value)
    file.save_as(path)

    def result(only=None):
        try:
            pixels = read_dicom(path, colour=True, only=only)
            return pixels.frames.shape, pixels.frames.tobytes(), pixels.warning
        except files.UnreadableDicom as error:
            return error.reason

    direct = [result(only) for only in (None, 0, 1)]
    monkeypatch.setattr(files, "_where_plain", lambda *_: 0)  # pydicom opens it
    assert direct == [result(only) for only in (None, 0, 1)]


@pytest.mark.parametrize("syntax", [ExplicitVRBigEndian, DeflatedExplicitVRLittleEndian])
def test_a_field_in_another_order_is_not_taken_for_more_frames(tmp_path, syntax):
    assert read_dicom(plain_file(tmp_path / "scan.dcm", syntax)).warning == ""


def test_a_file_that_becomes_shorter_while_it_is_read_is_refused(tmp_path, monkeypatch):
    """Otherwise, its last frames would show what was in the memory before."""
    path, real = plain_file(tmp_path / "scan.dcm", ExplicitVRLittleEndian), files._where_plain

    def then_cut_off(path, header):
        start = real(path, header)
        assert start, "it is not read directly"
        path.write_bytes(path.read_bytes()[: start + 1000])
        return start

    monkeypatch.setattr(files, "_where_plain", then_cut_off)
    with pytest.raises(files.UnreadableDicom):
        read_dicom(path)


def plain_file(path, syntax):
    """Three gray frames, uncompressed."""
    file = pydicom.Dataset()
    file.file_meta = pydicom.dataset.FileMetaDataset()
    file.file_meta.TransferSyntaxUID = syntax
    file.SOPClassUID, file.SOPInstanceUID = "1.2.840.10008.5.1.4.1.1.3.1", pydicom.uid.generate_uid()
    file.Rows, file.Columns, file.NumberOfFrames, file.SamplesPerPixel = 21, 33, 3, 1
    file.PhotometricInterpretation = "MONOCHROME2"
    file.BitsAllocated, file.BitsStored, file.HighBit, file.PixelRepresentation = 8, 8, 7, 0
    pixels = np.random.default_rng(3).integers(0, 256, 3 * 21 * 33, np.uint8).tobytes()
    file.add_new("PixelData", "OW" if syntax.is_implicit_VR else "OB", pixels + b"\0")
    file.save_as(path, enforce_file_format=True)
    return path
