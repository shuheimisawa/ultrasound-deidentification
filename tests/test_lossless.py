"""DICOM copies without loss: the same pixels as in the original, and nothing hidden beside them."""

import struct
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest
from pydicom.encaps import encapsulate, generate_frames
from pydicom.pixels import iter_pixels
from pydicom.uid import JPEG2000Lossless, JPEGBaseline8Bit

import synthetic
from ultrasound_deidentification._slicer.dicom_header import (
    LOSS_BEFORE,
    LOSSLESS,
    STANDARD,
    WITHOUT_LOSS,
    Copy,
    write_clean_dicom,
)
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.clean_copies import _verify
from ultrasound_deidentification.deidentify import load_files
from ultrasound_deidentification.files import read_pixels
from ultrasound_deidentification.hidden_parts import AFTER_THE_END, BETWEEN, DAMAGED, OTHER_KIND, dicom_parts
from ultrasound_deidentification.originals import FileProblem
from ultrasound_deidentification.privacy_check import find_patient_details

COPY = Copy("patient000001", "0" * 64, b"secret", options=frozenset({*STANDARD, LOSSLESS}))
NAME = b"Mustermann Erika"


def saved(path: Path, frames: np.ndarray, source: pydicom.Dataset | None = None, about: Copy = COPY) -> Path:
    write_clean_dicom(path, frames, source or pydicom.Dataset(), np.ones(frames.shape[1:3], bool), 25.0, about)
    return path


def noise(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, shape, np.uint8)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 97, 131),
        (40, 97, 131),
        (1, 97, 131, 3),
        (40, 97, 131, 3),
        (2, 32, 32),
        (2, 31, 300),
        (1, 5, 5),
        (1, 1, 1, 3),
    ],
)
def test_every_pixel_stays_as_it_is(shape, tmp_path):
    frames = noise(*shape)
    path = saved(tmp_path / "patient000001_0123abcd.dcm", frames)
    ds = pydicom.dcmread(path)
    assert ds.file_meta.TransferSyntaxUID == JPEG2000Lossless
    assert np.array_equal(read_pixels(path, colour=True).frames, frames)
    assert np.array_equal(np.stack([*iter_pixels(path)]), frames)  # as other programs open it
    assert b"OpenJPEG" not in path.read_bytes()
    assert not [*dicom_parts(path, ds)]


def test_the_header_says_what_was_lost(tmp_path):
    path, frames, source = tmp_path / "patient000001_0123abcd.dcm", noise(2, 64, 64), pydicom.Dataset()
    ds = pydicom.dcmread(saved(path, frames, source))
    assert ds.LossyImageCompression == "00" and WITHOUT_LOSS in ds.DerivationDescription
    assert "LossyImageCompressionMethod" not in ds and "LossyImageCompressionRatio" not in ds
    assert not find_patient_details(tmp_path)
    source.LossyImageCompression = "01"
    ds = pydicom.dcmread(saved(path, frames, source))
    assert ds.LossyImageCompression == "01" and LOSS_BEFORE in ds.DerivationDescription
    assert not find_patient_details(tmp_path)
    other = pydicom.dcmread(saved(path, frames, source, replace(COPY, options=frozenset(STANDARD))))
    assert other.file_meta.TransferSyntaxUID == JPEGBaseline8Bit and other.SOPInstanceUID != ds.SOPInstanceUID


@pytest.mark.parametrize("colour", [False, True])
def test_one_pixel_left_outside_the_region_is_refused(colour, tmp_path):
    keep = np.zeros((120, 160), bool)
    keep[30:90, 40:120] = True
    frames = np.where(keep, 200, 0).astype(np.uint8)[None].repeat(2, 0)
    frames = np.repeat(frames[..., None], 3, -1) if colour else frames
    _verify(saved(tmp_path / "good.dcm", frames), frames.shape, keep, lossless=True)
    frames[1, 29, 40, ...] = (0, 0, 1) if colour else 1
    with pytest.raises(FileProblem, match="not completely black"):
        _verify(saved(tmp_path / "left.dcm", frames), frames.shape, keep, lossless=True)


def test_a_whole_export_keeps_the_pixels_of_the_region(tmp_path):
    frames = synthetic.gallbladder().frames
    (tmp_path / "scans").mkdir()
    synthetic.write_dicom(tmp_path / "scans" / "a.dcm", frames, "A", "1", "19500101", "F")
    session = load_files(tmp_path / "scans")
    session.approve(0)
    before = read_pixels(tmp_path / "scans" / "a.dcm").frames
    done, item = session.export(options=[*STANDARD, LOSSLESS]), session.items[0]
    after = read_pixels(done.out_dir / item.new_file).frames
    assert item.keep.any() and np.array_equal(after, np.where(item.keep, before, 0))
    assert not find_patient_details(done.out_dir)


def test_it_is_not_the_usual_choice():
    assert LOSSLESS not in STANDARD and StartPage().state()["lossless"] is False


def longer(frame: bytes, more: bytes) -> bytes:
    """More bytes behind the pixels, with a length that says that they belong to them."""
    at = frame.index(b"\xff\x90\0\x0a")
    size = struct.unpack(">I", frame[at + 6 : at + 10])[0]
    return frame[: at + 6] + struct.pack(">I", size + len(more)) + frame[at + 10 : -2] + more + b"\xff\xd9"


def part(mark: bytes, content: bytes) -> bytes:
    return mark + struct.pack(">H", 2 + len(content)) + content


def behind_the_size(frame: bytes, more: bytes) -> bytes:
    at = 4 + struct.unpack(">H", frame[4:6])[0]
    return frame[:at] + more + frame[at:]


@pytest.mark.parametrize("colour", [False, True])
@pytest.mark.parametrize(
    "change, where",
    [
        (lambda frame: frame, None),
        (lambda frame: behind_the_size(frame, part(b"\xff\x64", b"\0\1Created by OpenJPEG version 2.5.4")), None),
        (lambda frame: behind_the_size(frame, part(b"\xff\x64", b"\0\1" + NAME)), "comment"),
        (lambda frame: behind_the_size(frame, part(b"\xff\x63", NAME)), OTHER_KIND),
        (lambda frame: longer(frame, NAME), BETWEEN),
        (lambda frame: frame + NAME, AFTER_THE_END),
        (lambda frame: frame[:-40], DAMAGED),
        (lambda frame: longer(frame[:-42] + frame[-2:], b"")[:-60], DAMAGED),
    ],
    ids=["as written", "program", "name in a comment", "other part", "behind the pixels", "at the end", "cut", "short"],
)
def test_names_hidden_beside_the_pixels(change, where, colour, tmp_path):
    speckle = cv2.GaussianBlur(noise(90, 120, 3) if colour else noise(90, 120), (0, 0), 2)
    path = saved(tmp_path / "patient000001_0123abcd.dcm", speckle[None])
    ds = pydicom.dcmread(path)
    (frame,) = generate_frames(ds.PixelData, number_of_frames=1)
    # An even length is made with a zero behind the picture
    ds.PixelData = encapsulate([change(frame[: frame.rindex(b"\xff\xd9") + 2])])
    ds.save_as(path)
    found = str([*dicom_parts(path, pydicom.dcmread(path))])
    assert found == "[]" if where is None else where in found, found


def test_a_black_picture_has_nothing_beside_it(tmp_path):
    path = saved(tmp_path / "patient000001_0123abcd.dcm", np.zeros((2, 64, 64), np.uint8))
    assert not [*dicom_parts(path, pydicom.dcmread(path))]
