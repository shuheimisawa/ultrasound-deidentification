"""A made-up name in every hiding place of a file or folder has to be reported, and nothing in ordinary files."""

import gzip
import io
import os
import re
import struct
import zlib
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataelem import DataElement
from pydicom.encaps import encapsulate
from pydicom.uid import DeflatedExplicitVRLittleEndian, ExplicitVRLittleEndian, JPEG2000Lossless, JPEGLSLossless

from ultrasound_deidentification._slicer.annotation_file import texts_in
from ultrasound_deidentification.clean_copies import write_video
from ultrasound_deidentification.hidden_parts import (
    AFTER_THE_END,
    BETWEEN,
    DAMAGED,
    OTHER_KIND,
    nifti_parts,
    photo_parts,
    video_parts,
)
from ultrasound_deidentification.privacy_check import HARMLESS_VALUES, find_patient_details

NAME = b"MUSTERMANN ERIKA"
GREY = cv2.blur(np.pad(np.full((60, 200), 80, np.uint8), 20), (9, 9))  # JPEG leaves traces at a sharp corner
PICTURE = Image.fromarray(GREY)
OURS = "patient000001_aaaaaaaa"


def saved(kind: str, picture: Image.Image = PICTURE, **options: object) -> bytes:
    file = io.BytesIO()
    picture.save(file, kind, **options)
    return file.getvalue()


def with_bytes(content: bytes, at: int, new: bytes) -> bytes:
    return content[:at] + new + content[at + len(new) :]


def found_in(content: bytes, ending: str, folder: Path) -> list[tuple[str, str]]:
    path = folder / f"scan_1{ending}"
    path.write_bytes(content)
    parts = video_parts if ending in (".avi", ".gif", ".mp4") else nifti_parts if ".nii" in ending else photo_parts
    return list(parts(path))


def jpeg_part(mark: int, content: bytes) -> bytes:
    base = saved("JPEG")
    return base[:2] + struct.pack(">BBH", 0xFF, mark, len(content) + 2) + content + base[2:]


def jpeg_with_more_rows() -> bytes:
    """What is left if somebody makes a picture smaller only in its header."""
    content = saved("JPEG", Image.fromarray(np.vstack([GREY, GREY + 40])))
    return with_bytes(content, content.index(b"\xff\xc0") + 5, struct.pack(">H", len(GREY)))


def chunk(name: bytes, content: bytes) -> bytes:
    return struct.pack(">I", len(content)) + name + content + struct.pack(">I", zlib.crc32(name + content))


def png_part(name: bytes, content: bytes) -> bytes:
    base = saved("PNG")
    return base[:33] + chunk(name, content) + base[33:]


def png(rows: np.ndarray, behind: bytes = b"") -> bytes:
    """A PNG file of the usual size with these rows of pixels, even if there are too many of them."""
    packed = zlib.compress(b"".join(b"\0" + row.tobytes() for row in rows)) + behind
    return saved("PNG")[:33] + chunk(b"IDAT", packed) + chunk(b"IEND", b"")


def nifti(pixels: np.ndarray = GREY[..., None], **fields: object) -> bytes:
    image = nib.Nifti1Image(pixels, np.eye(4))
    for name, value in fields.items():
        image.header[name] = value
    return image.to_bytes()


def packed(flag: int, field: bytes) -> bytes:
    """A gzip file with one of the fields that can stand in front of the packed data."""
    plain = gzip.compress(nifti(), mtime=0)
    return plain[:3] + bytes([flag]) + plain[4:10] + field + plain[10:]


@pytest.mark.parametrize(
    ("content", "ending", "where"),
    [
        (jpeg_part(0xE0, b"JFXX\0\x10" + saved("JPEG")), ".jpg", "preview image"),
        (jpeg_part(0xE1, b"Exif\0\0" + NAME), ".jpg", "camera metadata"),
        (jpeg_part(0xE2, b"ICC_PROFILE\0" + NAME), ".jpg", "color profile"),
        (jpeg_part(0xFE, NAME), ".jpg", "comment"),
        *((jpeg_part(mark, NAME), ".jpg", "unknown field") for mark in (0xC0, 0xDC, 0xDD, 0xEB, 0xED, 0xEE)),
        (jpeg_part(0xDB, b"\x03" + NAME * 4), ".jpg", "coding tables of the image"),
        (jpeg_part(0xC4, b"\x13" + bytes((0, 0, 0, 0, 16)) + bytes(11) + NAME), ".jpg", "coding tables of the image"),
        (saved("JPEG")[:2] + NAME + saved("JPEG")[2:], ".jpg", BETWEEN),
        (saved("JPEG")[:-2] + NAME + b"\xff\xd9", ".jpg", BETWEEN),
        (jpeg_with_more_rows(), ".jpg", BETWEEN),
        (saved("JPEG") + NAME, ".jpg", AFTER_THE_END),
        (png_part(b"tEXt", b"Title\0" + NAME), ".png", "text field"),
        (png_part(b"eXIf", NAME), ".png", "camera metadata"),
        (png_part(b"iCCP", NAME), ".png", "color profile"),
        *((png_part(name, NAME), ".png", "unknown field") for name in (b"naMe", b"gAMA", b"pHYs", b"PLTE")),
        (png_part(b"IHDR", b"JOESMITH\x08" + bytes(4)), ".png", "unknown field"),  # a second size
        (png(np.vstack([GREY, GREY])), ".png", BETWEEN),
        (png(GREY, behind=NAME), ".png", BETWEEN),
        (saved("PNG") + NAME, ".png", AFTER_THE_END),
        *((nifti(**{field: NAME}), ".nii", field) for field in ("descrip", "aux_file", "intent_name")),
        *((nifti(**{field: NAME[:9]}), ".nii", field) for field in ("data_type", "db_name")),
        (with_bytes(nifti(), 280, NAME), ".nii", "numeric header fields"),
        (with_bytes(nifti(), 348, b"ZEBR"), ".nii", "extensions"),
        (nifti() + NAME, ".nii", AFTER_THE_END),
        (packed(4, struct.pack("<H", len(NAME)) + NAME), ".nii.gz", "extra field of the gzip header"),
        (packed(8, b"mustermann_erika.nii\0"), ".nii.gz", "original file name in the gzip header"),
        (packed(8, b"/data/mustermann_erika/scan_1.nii\0"), ".nii.gz", "original file name in the gzip header"),
        (packed(8, b"C:\\mustermann_erika\\scan_1.nii\0"), ".nii.gz", "original file name in the gzip header"),
        (packed(8, b"scan77/scan03/scan_1.nii\0"), ".nii.gz", "original file name in the gzip header"),
        (packed(16, NAME + b"\0"), ".nii.gz", "comment in the gzip header"),
        (gzip.compress(nifti() + NAME), ".nii.gz", AFTER_THE_END),
        (gzip.compress(nifti()) + gzip.compress(NAME), ".nii.gz", AFTER_THE_END),
        (gzip.compress(nifti()) + NAME, ".nii.gz", AFTER_THE_END),
    ],
)
def test_picture_with_a_name(content, ending, where, tmp_path):
    assert [found for _, found in found_in(content, ending, tmp_path)] == [where]


def test_other_kinds_are_reported_as_a_whole(tmp_path):
    files = [(saved(kind), ending) for kind, ending in (("TIFF", ".tif"), ("BMP", ".bmp"), ("GIF", ".gif"))]
    files += [(saved("PNG", PICTURE.convert(mode)), ".png") for mode in ("RGBA", "P", "1", "I;16")]
    files += [(saved("JPEG", progressive=True), ".jpg"), (saved("TIFF"), ".jpg")]
    files += [(b"\0\0\0\x18ftypisom" + NAME, ".mp4")]
    for content, ending in files:
        assert [what for what, _ in found_in(content, ending, tmp_path)] == [OTHER_KIND], ending


def test_nifti_with_a_name_that_is_too_dark_to_be_seen(tmp_path):
    letters = cv2.putText(np.zeros_like(GREY), NAME[:9].decode(), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    pixels = np.where(letters > 100, 6, 0).astype(np.int16)  # of 4095, so that a screen shows 0 of 255
    pixels[80:] = 3000
    (tmp_path / f"{OURS}.nii").write_bytes(nifti(pixels[..., None]))
    assert [finding.what for finding in find_patient_details(tmp_path)] == [
        "burned-in text that is too dark to be visible"
    ]


@pytest.fixture(scope="module")
def avi(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("videos") / "a.avi"
    write_video(path, np.random.default_rng(0).integers(0, 255, (6, 48, 64, 3), np.uint8), 25)
    assert not list(video_parts(path))  # as written, there is nothing to report
    return path.read_bytes()


def part(name: bytes, content: bytes) -> bytes:
    return name + struct.pack("<I", len(content)) + content + b"\0" * (len(content) % 2)


def longer(content: bytes, name: bytes, more: bytes = NAME) -> bytes:
    at = content.index(name)
    size = int.from_bytes(content[at + 4 : at + 8], "little")
    return content[:at] + part(name, content[at + 8 : at + 8 + size] + more) + content[at + 8 + size + size % 2 :]


def before(content: bytes, name: bytes, new: bytes) -> bytes:
    return content.replace(name, new + name, 1)


@pytest.mark.parametrize(
    ("change", "where"),
    [
        *((lambda avi, name=name: longer(avi, name), "unknown field") for name in (b"strh", b"strf", b"JUNK", b"idx1")),
        (lambda avi: avi.replace(b"Lavf", b"JOHN"), "unknown field"),  # the name of the program
        (lambda avi: before(avi, b"ISFT", part(b"INAM", NAME)), "unknown field"),
        (lambda avi: before(avi, b"00dc", part(b"JUNK", NAME)), "unknown field"),
        (lambda avi: with_bytes(avi, avi.index(b"strh") + 28, b"JOESMITH"), "unknown field"),  # in place of numbers
        (lambda avi: avi + part(b"JUNK", NAME), "unknown field"),
        (lambda avi: with_bytes(avi, avi.index(b"avih") + 8, b"MUS\0TER\1MAN\0NER\0"), "unknown field"),
        (lambda avi: avi + part(b"JUNK", b"\0")[:-1] + b"M", BETWEEN),  # behind a part of odd length
        (lambda avi: avi.replace(b"Lavc", b"JOHN", 1), "comment"),  # in the first frame
        (lambda avi: avi + NAME, "damaged, so not all segments could be searched"),
        (lambda avi: avi[: avi.index(b"idx1")], "damaged, so not all segments could be searched"),
        (lambda avi: avi.replace(b"MJPG", b"H264"), "AVI with audio, or with frames that are not JPEG"),
    ],
)
def test_avi_with_a_name(change, where, avi, tmp_path):
    assert [found for _, found in found_in(change(avi), ".avi", tmp_path)] == [where]


def test_a_film_above_1_gb(avi, tmp_path):
    """FFmpeg writes its later frames into a second part, with a list of frames of another form."""
    frame, base = saved("JPEG"), len(avi) + 20
    place = struct.pack("<HBBI4sQI2I", 2, 0, 1, 1, b"00dc", base, 0, 12, len(frame))
    for more, count in ((b"", 0), (NAME, 1)):
        movi = b"movi" + part(b"00dc", frame) + part(b"ix00", place + more)
        content = avi + part(b"RIFF", b"AVIX" + part(b"LIST", movi))
        assert len(found_in(content, ".avi", tmp_path)) == count


def test_the_list_of_lists_in_a_film_above_1_gb(avi, tmp_path):
    frame, base = saved("JPEG"), len(avi) + 20
    place = struct.pack("<HBBI4sQI2I", 2, 0, 1, 1, b"00dc", base, 0, 12, len(frame))
    first = b"movi" + part(b"00dc", frame)
    more = part(b"RIFF", b"AVIX" + part(b"LIST", first + part(b"ix00", place)))

    def film(count: int, entries: bytes) -> bytes:
        # In the place of the empty part, so that nothing behind it moves
        at = avi.index(b"JUNK")
        size = int.from_bytes(avi[at + 4 : at + 8], "little")
        head = struct.pack("<HBBI4s12x", 4, 0, 0, count, b"00dc")
        return with_bytes(avi, at, part(b"indx", (head + entries).ljust(size, b"\0"))) + more

    start = len(avi) + 20 + len(first)
    for size in (len(place), len(place) + 8):  # programs differ in whether they count the first eight bytes
        assert not found_in(film(1, struct.pack("<Q2I", start, size, 1)), ".avi", tmp_path)
    assert not found_in(film(0, b""), ".avi", tmp_path)
    for count, entries in (
        (2, b"Erika Musterman\0born 1977-03-09\0"),
        (0, b"Erika Musterman\0"),
        (1, struct.pack("<Q2I", start, len(place), 19770309)),
        (1, struct.pack("<Q2I", start, len(place), 1) + b"Erika Musterman\0"),
        (19770309, struct.pack("<Q2I", start, len(place), 1)),
    ):
        assert [where for _, where in found_in(film(count, entries), ".avi", tmp_path)] == ["unknown field"]


@pytest.mark.parametrize("shape", [(48, 64), (47, 63), (33, 50)])
def test_films_of_this_program_are_clean(shape, tmp_path):
    for seed in range(4):  # the frames have odd and even lengths
        frames = np.random.default_rng(seed).integers(0, 255, (5, *shape, 3), np.uint8)
        write_video(tmp_path / "a.avi", frames, 12.5 + seed)
        assert not list(video_parts(tmp_path / "a.avi"))


@pytest.mark.parametrize("ending", [".avi", ".nii", ".nii.gz"])
def test_empty_files_are_damaged(ending, tmp_path):
    assert [where for _, where in found_in(b"", ending, tmp_path)] == [DAMAGED]


@pytest.fixture(scope="module")
def small_dicom(clean_scans, tmp_path_factory) -> Path:
    """A clean file with two small frames, in which there is nothing to report."""
    ds = pydicom.dcmread(next(clean_scans.glob("*.dcm")))
    ds.Rows, ds.Columns, ds.NumberOfFrames = *GREY.shape, 2
    del ds.SequenceOfUltrasoundRegions  # which are those of the larger picture
    frames_of(ds, [saved("JPEG")] * 2)
    ds.save_as(path := tmp_path_factory.mktemp("small") / f"{OURS}.dcm")
    assert not find_patient_details(path.parent)
    return path


def frames_of(ds: pydicom.Dataset, frames: list[bytes]) -> None:
    ds.PixelData = encapsulate([frame + b"\0" * (len(frame) % 2) for frame in frames])


def not_packed(ds: pydicom.Dataset, pixels: np.ndarray = GREY, behind: bytes = b"", as_a_whole: bool = False) -> None:
    ds.file_meta.TransferSyntaxUID = DeflatedExplicitVRLittleEndian if as_a_whole else ExplicitVRLittleEndian
    ds.NumberOfFrames = 1
    ds.BitsAllocated = ds.BitsStored = 8 * pixels.itemsize
    ds.HighBit, ds.PixelData = ds.BitsStored - 1, pixels.tobytes() + behind


def codes(ds: pydicom.Dataset) -> pydicom.Sequence:
    return ds.DeidentificationMethodCodeSequence


def replaced_by_a_name(code: pydicom.Dataset) -> None:
    del code.CodingSchemeDesignator, code.CodeMeaning  # so that there are three fields again
    code.PatientName, code.PatientID = "Mustermann^Erika", "4711-0815"


FIELDS = "DICOM fields that may identify the patient"
MODALITY = b"\x08\0\x60\0CS"  # the start of this field
NUMBER = "1.2.840.10008.19770309"  # an identity number that ends like a date


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (not_packed, None),
        (lambda ds: frames_of(ds, [saved("JPEG"), jpeg_part(0xFE, NAME)]), "comment"),
        (
            lambda ds: setattr(ds, "PixelData", longer(ds.PixelData, b"\xfe\xff\0\xe0")),
            "unknown field",
        ),  # list of frames
        (lambda ds: setattr(ds, "NumberOfFrames", 1), "more frames than the header specifies"),
        (lambda ds: setattr(ds, "NumberOfFrames", 770309), "fewer frames than the header specifies"),
        (lambda ds: not_packed(ds, behind=NAME), AFTER_THE_END),
        (lambda ds: not_packed(ds, GREY.astype("<u2")), OTHER_KIND),
        (lambda ds: setattr(ds.file_meta, "TransferSyntaxUID", JPEG2000Lossless), DAMAGED),
        (lambda ds: setattr(ds.file_meta, "TransferSyntaxUID", JPEGLSLossless), OTHER_KIND),
        (lambda ds: not_packed(ds, as_a_whole=True), OTHER_KIND),
        (lambda ds: setattr(ds.file_meta, "FileMetaInformationVersion", NAME), FIELDS),
        (lambda ds: setattr(ds.file_meta, "ImplementationClassUID", NUMBER), FIELDS),
        (lambda ds: setattr(ds, "SOPClassUID", NUMBER), FIELDS),
        *(
            (lambda ds, keyword=keyword: ds.add_new(keyword, "CS", "MUSTERMANN"), FIELDS)
            for keyword in ("Modality", "SpecificCharacterSet", "LossyImageCompression", "ImageType")
        ),
        (lambda ds: ds.add(DataElement("FrameTime", "LT", NAME.decode())), "Frame Time"),
        (lambda ds: setattr(ds, "FrameTime", "19770309"), "Frame Time"),
        (lambda ds: ds.add(DataElement("PlanarConfiguration", "LT", NAME.decode())), "Planar Configuration"),
        (
            lambda ds: setattr(ds, "FrameIncrementPointer", [0x00181063, *struct.unpack("<4I", NAME)]),
            "Frame Increment Pointer",
        ),
        (lambda ds: setattr(ds, "FrameIncrementPointer", [0x00181063, 0x00181065]), None),
        # Our own files say what stands where, and nothing else may stand there
        *(
            (lambda ds, name=name, value=value: setattr(codes(ds)[0], name, value), "Method Code Sequence")
            for name, value in (("CodeMeaning", "Erika Mustermann"), ("CodingSchemeDesignator", "MUSTERMANN"))
        ),
        (lambda ds: replaced_by_a_name(codes(ds)[0]), "Method Code Sequence"),
        *(
            (lambda ds, value=value: setattr(ds, "InstanceNumber", value), said)
            for value, said in (
                (1, None),
                (9999, None),
                ("19770309", "Instance Number"),
                ("770309", "Instance Number"),
                ("0309", "Instance Number"),
                ("-1", "Instance Number"),
            )
        ),
        (lambda ds: ds.add(DataElement("SeriesNumber", "LO", "Erika Mustermann")), "Series Number"),
        (lambda ds: ds.add(DataElement("SeriesNumber", "LO", "1")), "Series Number"),
        (lambda ds: setattr(ds, "LossyImageCompressionMethod", "ISO_19770309_4711"), "Compression Method"),
        *(
            (lambda ds, value=value: setattr(ds, "LossyImageCompressionMethod", value), None)
            for value in ("ISO_14495_1", "ISO_15444_1", "ISO_13818_2", "ISO_14496_10", "ISO_23008_2")
        ),
        (lambda ds: setattr(ds, "SpecificCharacterSet", "ISO_IR 19770309"), FIELDS),
        (lambda ds: setattr(ds, "SpecificCharacterSet", ["", "ISO 2022 IR 87"]), None),
        (lambda ds: setattr(ds, "SpecificCharacterSet", "ISO_IR 192"), None),
        (lambda ds: setattr(ds, "ImageType", ["DERIVED", "PRIMARY", "0309", "0017", "0077"]), "Image Type"),
        (lambda ds: setattr(ds, "ImageType", ["DERIVED", "PRIMARY", "", "0011"]), None),
        (lambda ds: setattr(ds, "PlanarConfiguration", 7715), "Planar Configuration"),
        (lambda ds: setattr(ds, "FrameTime", "770309"), "Frame Time"),
        (lambda ds: setattr(ds, "FrameTime", "010277"), "Frame Time"),
        (lambda ds: setattr(ds, "FrameTime", "33.366700"), None),
        (lambda ds: setattr(ds, "FrameTime", "33.19770309"), "Frame Time"),  # more digits than this program writes
        (lambda ds: setattr(ds, "PixelSpacing", ["0.200019770309", "0.2"]), "Pixel Spacing"),
        (lambda ds: setattr(ds, "PixelSpacing", ["0.2917", "0.30"]), None),
        (lambda ds: setattr(ds.file_meta, "ImplementationVersionName", "PYDICOM 19770309"), "Version Name"),
        (lambda ds: setattr(ds.file_meta, "ImplementationVersionName", "PYDICOM 3.0.1"), None),
        (
            lambda ds: setattr(
                ds,
                "DeidentificationMethod",
                [ds.DeidentificationMethod[0].replace(" 0.", " 19770309."), *ds.DeidentificationMethod[1:]],
            ),
            "De-identification Method",
        ),
    ],
)
def test_dicom_with_a_name(change, said, small_dicom, tmp_path):
    ds = pydicom.dcmread(small_dicom)
    change(ds)
    ds.save_as(tmp_path / small_dicom.name)
    found = find_patient_details(tmp_path)
    assert said in str(found) if said else not found


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda content: before(content, MODALITY, MODALITY + b"\x10\0" + NAME), "a duplicate field"),
        (lambda content: content + NAME[:6], AFTER_THE_END),
        (lambda content: content[:-8], "damaged"),  # the mark behind the last frame
    ],
)
def test_dicom_with_bytes_that_pydicom_passes_over(change, said, small_dicom, tmp_path):
    (tmp_path / small_dicom.name).write_bytes(change(small_dicom.read_bytes()))
    assert said in str(find_patient_details(tmp_path))


def test_pictures_with_the_colours_of_the_standard():
    for word in ("RGB", "YBR_FULL_422", "YBR_PARTIAL_422", "YBR_PARTIAL_420", "YBR_ICT", "YBR_RCT"):
        assert re.fullmatch(HARMLESS_VALUES["PhotometricInterpretation"], word)
    assert not re.fullmatch(HARMLESS_VALUES["PhotometricInterpretation"], "YBR_MUSTERMANN")


@pytest.mark.parametrize("is_open", [False, True])  # with a mark at the end, or with a length
def test_a_field_that_stands_twice_inside_a_sequence(is_open, small_dicom, tmp_path):
    ds, path = pydicom.dcmread(small_dicom), tmp_path / small_dicom.name
    ds["DeidentificationMethodCodeSequence"].is_undefined_length = is_open
    for code in codes(ds):
        code.is_undefined_length_sequence_item = is_open
    ds.save_as(path)
    assert not find_patient_details(tmp_path)

    # The last of two equal fields is the one that pydicom gives, so the name has to come first
    whole = path.read_bytes()
    meaning = b"\x08\0\x04\x01LO"
    first = whole.index(meaning)
    name = meaning + struct.pack("<H", len(NAME)) + NAME
    changed = whole[:first] + name + whole[first:]
    if not is_open:  # the sequence and its first entry become longer
        item = whole.rindex(b"\xfe\xff\0\xe0", 0, first) + 4
        for at in (item, item - 8):
            size = int.from_bytes(whole[at : at + 4], "little") + len(name)
            changed = with_bytes(changed, at, struct.pack("<I", size))
    path.write_bytes(changed)
    assert b"MUSTERMANN" not in str(pydicom.dcmread(path)).encode()
    assert "unknown data inside a sequence" in str(find_patient_details(tmp_path))


@pytest.mark.parametrize(
    ("table", "said"),
    [
        (f"file,patient\n{OURS}.png,patient000001", None),
        ("file,patient\nmustermann_erika.png,patient000001", "lists files that are not in the folder"),
        (f"file,patient\n{OURS}.png,patient000001,mustermann", "contains cells outside its columns"),
        (f"file,patient,patient\n{OURS}.png,mustermann,patient000001", "contains cells outside its columns"),
    ],
)
def test_names_in_the_table_of_patients(table, said, tmp_path):
    (tmp_path / f"{OURS}.png").write_bytes(saved("PNG"))
    (tmp_path / "patients.csv").write_text(table + "\n")
    found = find_patient_details(tmp_path)
    assert said in str(found) if said else not found


def test_file_names_that_end_like_a_date(tmp_path):
    for ending in ("1a2b3c4d", "19540312", "12031954", "03121954"):  # only the first one is none
        (tmp_path / f"patient000123_{ending}.png").write_bytes(saved("PNG"))
    assert len(find_patient_details(tmp_path)) == 3


@pytest.mark.skipif(os.name == "nt", reason="links need special rights there, and no folder is closed to its owner")
def test_names_and_links_beside_the_files(tmp_path):
    folder, elsewhere = tmp_path / "shared", tmp_path / "elsewhere"
    (folder / "images").mkdir(parents=True)
    elsewhere.mkdir()
    assert not find_patient_details(folder)
    (folder / "images" / "scan 1").symlink_to(elsewhere)
    (folder / "images" / "scan 2.png").symlink_to(elsewhere / "mustermann.png")  # which is not there
    os.mkfifo(folder / "scan 3")
    (folder / "mustermann").mkdir()
    (folder / "mustermann").chmod(0)
    said = str(find_patient_details(folder))
    (folder / "mustermann").chmod(0o755)
    assert "links to other locations. A link contains the name of its target, which may identify a patient: 2" in said
    assert "entries that are neither files nor folders. They were not searched: 1" in said
    assert "folder names with words or numbers that may identify a patient: 1" in said
    assert ("folders that could not be opened" in said) == (os.geteuid() != 0)  # nothing is closed to root


@pytest.mark.skipif(not hasattr(os, "setxattr"), reason="only Linux tells what is kept beside a file")
def test_notes_that_the_computer_keeps_beside_a_file(tmp_path):
    path = tmp_path / f"{OURS}.png"
    path.write_bytes(saved("PNG"))
    try:
        os.setxattr(path, "user.com.apple.provenance", NAME)  # comes with many files from Mac computers
        assert not find_patient_details(tmp_path)
        os.setxattr(path, "user.xdg.origin.url", NAME)
    except OSError:
        pytest.skip("this disk keeps no notes")
    assert "attributes that the operating system stores" in str(find_patient_details(tmp_path))


def test_copies_of_the_private_lists_are_known_by_their_content(raw_scans, tmp_path):
    from ultrasound_deidentification.deidentify import load_files
    from ultrasound_deidentification.tables import Ledger
    from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

    session = load_files(raw_scans)
    session._decisions = Ledger(tmp_path / "x" / "decisions.json")
    session.keep_whole_image(0)
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "list (1).json").write_bytes(session._decisions.path.read_bytes())
    columns = "new_file,patient,original_file,original_patient,sha256\n"
    (tmp_path / "shared" / "table (1).csv").write_text(columns, encoding="utf-8-sig")
    (tmp_path / "shared" / "table (2).txt").write_text(columns.replace(",", "\t"), encoding="utf-16")
    said = str(find_patient_details(tmp_path / "shared"))
    assert said.count("PRIVATE LINKAGE TABLE with the original names. Never share it: 2") == 1
    assert "LIST OF REVIEW DECISIONS" in said
    assert not (raw_scans / PRIVATE_FOLDER).exists()  # the shared originals stay as they are


def test_ordinary_files_are_clean(avi, tmp_path):
    colour = np.dstack([GREY, GREY // 2, np.random.default_rng(0).integers(0, 255, GREY.shape, np.uint8)])
    for number, picture in enumerate((GREY, colour)):
        files = [(saved("PNG", Image.fromarray(picture), dpi=(96, 96)), ".png")]
        files += [(saved("JPEG", Image.fromarray(picture), quality=n, optimize=n % 2), ".jpg") for n in range(1, 101)]
        files += [(cv2.imencode(ending, picture)[1].tobytes(), ending) for ending in (".png", ".jpg")]
        files += [(png_part(b"cICP", bytes((1, 13, 0, 1))), ".png")]  # the colors, as FFmpeg says them
        for content, ending in files:
            assert not found_in(content, ending, tmp_path), (number, ending)
    # FFmpeg can also say the shape of a film, in a place that is empty in ours
    shape = part(b"vprp", bytes(68)) + b"JUNK" + struct.pack("<I", 4120 - 76)
    assert not found_in(with_bytes(avi, avi.index(b"JUNK"), shape), ".avi", tmp_path)
    for kind in (np.uint8, np.int16, np.float32):
        nib.save(nib.Nifti1Image(GREY.astype(kind), np.eye(4)), tmp_path / "scan_1.nii.gz")
        assert not list(nifti_parts(tmp_path / "scan_1.nii.gz")), kind
        assert not found_in(nifti(GREY.astype(kind)), ".nii", tmp_path), kind


@pytest.mark.parametrize("ending", [".jpg", ".png", ".avi", ".nii", ".nii.gz", ".dcm"])
def test_damaged_files(ending, avi, small_dicom, tmp_path):
    """A file that ends too early is always reported, and nothing in a changed one stops the search."""
    files = {".jpg": saved("JPEG"), ".png": saved("PNG"), ".avi": avi, ".dcm": small_dicom.read_bytes()}
    content = (files | {".nii": nifti(), ".nii.gz": gzip.compress(nifti())})[ending]
    names, numbers = [f"patient000001_{number:07x}a{ending}" for number in range(12)], np.random.default_rng(0)
    for name, size in zip(names, np.linspace(1, len(content) - 1, len(names), dtype=int)):
        (tmp_path / name).write_bytes(content[:size])
    assert {finding.path.name for finding in find_patient_details(tmp_path)} == {*names}
    for name in names:
        changed = bytearray(content)
        for at in numbers.integers(0, len(content), 5):
            changed[at] = numbers.integers(256)
        (tmp_path / name).write_bytes(changed)
    find_patient_details(tmp_path)


def test_both_values_of_a_name_that_stands_twice_in_a_label_file_are_looked_at(tmp_path):
    path = tmp_path / "scan.json"
    number = "2.25." + "1" * 35
    path.write_text(f'{{"mask_type": "fan", "SOPInstanceUID": "Jane Doe", "SOPInstanceUID": "{number}"}}')
    assert texts_in(path) == ["SOPInstanceUID"]


def test_a_list_in_a_json_file_is_no_label_file(tmp_path):
    path = tmp_path / "scan_1.json"
    path.write_text('["mask_type", "Erika Mustermann"]')
    assert texts_in(path) is None
    assert "files that are not images" in str(find_patient_details(tmp_path))
