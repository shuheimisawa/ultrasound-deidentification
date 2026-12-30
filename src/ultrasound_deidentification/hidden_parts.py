"""Parts of files that no viewer displays: descriptions, thumbnails, data after the end.

This module covers the formats that this program writes and that are common in training: PNG, JPEG, AVI with JPEG
images, DICOM with JPEG or lossless JPEG 2000 images, and NIfTI. Every byte of these must be accounted for: a list
states what may occur where, and in which form. Everything else is reported, whether this module recognizes it or not,
so no hiding place is ignored silently.

Other formats, such as TIFF, GIF or MP4, are not searched but reported as a whole, as are other compression methods, and
PNG and DICOM images whose pixels can conceal text. This is safer than a list of hiding places for each of them, and
the app creates a de-identified copy of any file that it can open.

Not detected:
* Data deliberately hidden in the pixel values or in the way they were compressed.
* Words of fewer than ten letters in tables of numbers, because numbers resemble short words by chance.
* A few bytes at the end of a compressed image, and the time at which a file was compressed with gzip.
* Fewer than 16 rows or columns at the lower and right edge. JPEG stores an image in squares of this size, and viewers
  cut off the excess.

Every function yields (what, where) and never a value from the file.
"""

from __future__ import annotations

import io
import math
import mmap
import re
import struct
import zlib
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from ultrasound_deidentification.files import file_stem, file_type
from ultrasound_deidentification.names import is_harmless

if TYPE_CHECKING:
    from pydicom.dataset import Dataset
    from pydicom.tag import BaseTag

Content = bytes | mmap.mmap
Found = Iterator[tuple[str, str]]

OTHER_KIND = "file formats that were not searched for hidden metadata. Create de-identified copies of these files"
AFTER_THE_END = "unknown data after the end"
BETWEEN = "unknown data between the segments of the file"
UNKNOWN = "unknown field"
DAMAGED = "damaged, so not all segments could be searched"
NO_FORM = rb"(?!)"  # of parts that have no place in a file
SOFTWARE = rb"Lav[cf][0-9]{2}\.[0-9]{1,3}\.[0-9]{3}\0?"  # what FFmpeg writes about itself

# PNG: the parts with a few numbers for the picture, and their form. No name has room in them.
PLAIN = rb".{8}\x08[\0\x02]\0{3}"  # width, height, 8 bits, gray or color
PNG_FORMS = {
    b"gAMA": rb"\0[\0-\x0f]..",
    b"cHRM": rb"(?:\0[\0\x01]..){8}",
    b"sRGB": rb"[\0-\x03]",
    b"cICP": rb"[\0-\x16]{3}[\0\x01]",
    b"sBIT": rb"[\x01-\x08]{1,3}",
    b"bKGD": rb"(?:\0.){1,3}",
    b"pHYs": rb"(?:\0[\0-\x0f]..){2}[\0\x01]",
    b"IEND": rb"",
}
PNG_NAMES = dict.fromkeys((b"tEXt", b"zTXt", b"iTXt"), "text field")
PNG_NAMES |= {b"tIME": "date", b"eXIf": "camera metadata", b"iCCP": "color profile"}
CAN_HIDE = {b"tRNS", b"acTL"}  # see-through parts, and an animation

# JPEG: the marks of the parts, and the form of those that belong to the picture
END, SCAN, TABLES = 0xD9, 0xDA, (0xC4, 0xDB)
OTHER_WAYS = {*range(0xC2, 0xD0)} - {0xC4}  # of packing: in several passes, or without loss
SIZE = rb"\x08.{4}(?:\x01.{3}|\x03.{9})"
JPEG_FORMS = {
    0xC0: SIZE,
    0xC1: SIZE,
    SCAN: rb"(?:\x01.{2}|\x03.{6})\0\x3f\0",
    0xDD: rb"..",
    0xE0: rb"JFIF\0\x01[\0-\x02][\0-\x02](?:[\0-\x0f].){2}\0\0",  # the resolution, and no preview picture
    0xEE: rb"Adobe\0[\x64\x65](?:[\0\x40\x80\xc0]\0){2}[\0-\x02]",
    0xFE: SOFTWARE,
}
JPEG_NAMES = {0xE0: "preview image", 0xE1: "camera metadata", 0xE2: "color profile", 0xFE: "comment"}
# JPEG 2000 (ISO 15444-1, annex A), one picture without tiles: the marks in front of it, and their form
PIXELS, PICTURE_END = b"\xff\x90", b"\xff\xd9"
JPEG_2000_FORMS = {
    b"\xff\x51": rb"\0\0(.{8})\0{8}\1\0{8}(?:\0\x01\x07\x01\x01|\0\x03(?:\x07\x01\x01){3})",
    b"\xff\x52": rb"\0[\0-\x04]\0\x01[\0\x01][\0-\x20][\0-\x08]{2}\0[\0\x01]",
    b"\xff\x5c": rb"[\x20\x40\x60].{1,97}",
    b"\xff\x64": rb"\0\x01Created by OpenJPEG version [0-9]\.[0-9]{1,2}\.[0-9]{1,2}",
}
JPEG_2000_NAMES = {b"\xff\x64": "comment"}
FILLING = b"\0\x80"  # what stands for the empty layers at the end of a picture
LEAD = re.compile(rb"\xff+")  # in front of every mark
NEXT_MARK = re.compile(rb"\xff[^\0\xd0-\xd7\xff]", re.DOTALL)  # behind the packed picture

# AVI: a number has four bytes, and the last one is the highest. In real numbers that is no letter.
NUMBER = rb"(?:...[\0-\x1f])"
AVI_LISTS = {b"RIFFAVI ", b"RIFFAVIX", b"LISThdrl", b"LISTstrl", b"LISTodml", b"LISTINFO", b"LISTmovi"}
AVI_FORMS = {
    b"avih": NUMBER * 10 + rb"\0{16}",
    b"strh": rb"vidsMJPG\0{12}" + NUMBER * 5 + rb"\xff{4}" + NUMBER * 3,
    b"strf": rb"\x28\0{3}" + NUMBER * 3 + rb"MJPG" + NUMBER + rb"\0{16}",
    b"dmlh": NUMBER + rb"\0*",
    b"vprp": NUMBER * 17,
    b"JUNK": rb"(?:\x04\0{7}00dc|odmldmlh\xf8\0{3})?\0*",  # empty, but for what FFmpeg leaves there
    b"ISFT": SOFTWARE,
}

# NIfTI: the texts of the header, and the fields that a gzip file can have in front of the packed data
TEXTS = {"data_type", "db_name", "descrip", "aux_file", "intent_name", "unused_str"}
GZIP = b"\x1f\x8b"
EXTRA, NAME, COMMENT = 4, 8, 16
PIECE = 1 << 20  # bytes that are unpacked at once

# DICOM: the only sequences that `privacy_check` can pass over. It reports every other one as a whole
SEQUENCES = {"SequenceOfUltrasoundRegions", "DeidentificationMethodCodeSequence"}

# Words in a table of numbers
LETTERS = 10
WORD = rb"(?:[A-Z][a-z]{2,}|[a-z]{3,}|[A-Z]{3,})"
LINE = re.compile(WORD + rb"(?:[ ^,._-]{1,2}" + WORD + rb")*")
# What no name looks like: too many consonants or vowels in a row, and the alphabet, which stands in the tables of JPEG
UNSPOKEN = re.compile(rb"[^aeiouy]{5}|[aeiouy]{4}|(.)\1\1|^[^aeiouy]+$|tuvw", re.IGNORECASE)


class _OtherKind(Exception):
    """A kind of file, or of picture in it, that this module does not know."""


class _Damaged(Exception):
    """A file that ends before a part that it announces."""


def photo_parts(path: Path) -> Found:
    """What a photo holds beside its picture."""
    content, what = path.read_bytes(), "hidden metadata in the image file"
    if content.startswith(b"\x89PNG"):
        yield from _told(_png_parts(content), what)
    elif content.startswith(b"\xff\xd8"):
        yield from _told(_jpeg_parts(content), what)
    else:
        yield OTHER_KIND, _kind(path)


def video_parts(path: Path) -> Found:
    """What a video holds beside its pictures."""
    if not path.stat().st_size:  # an empty file cannot be mapped
        yield "hidden metadata in the video file", DAMAGED
        return
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as content:
        if content[:4] == b"RIFF":
            yield from _told(_avi_parts(content), "hidden metadata in the video file")
        else:
            yield OTHER_KIND, _kind(path)


def dicom_parts(path: Path, ds: Dataset) -> Found:
    """What stands between the fields of a DICOM file, and beside its pixels. The fields are for `privacy_check`."""
    yield from _told(_dicom_parts(path, ds), "hidden metadata in the DICOM file")


def nifti_parts(path: Path) -> Found:
    """What a NIfTI file holds beside its numbers."""
    if not path.stat().st_size:
        yield "hidden metadata in the NIfTI file", DAMAGED
        return
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as content:
        yield from _told(_nifti_parts(path, content), "hidden metadata in the NIfTI file")


def listed(names: list[str]) -> str:
    """The first few of several names, each once."""
    names = list(dict.fromkeys(names))
    return ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")


def _told(found: Iterator[str], what: str) -> Found:
    names, kind = {}, ""
    try:
        for name in found:
            names[name] = None
    except _OtherKind as other:
        kind = str(other)
    except (_Damaged, EOFError, struct.error, zlib.error):
        names[DAMAGED] = None
    if names:
        yield what, listed([*names])
    if kind:
        yield OTHER_KIND, kind


def _kind(path: Path) -> str:
    return f"{file_type(path)[1:].upper()} files"


def _take(content: Content, at: int, size: int) -> bytes:
    """A piece of a file that has to be there."""
    if size < 0 or at + size > len(content):
        raise _Damaged
    return content[at : at + size]


def _is_empty(data: bytes) -> bool:
    return not data.strip(b"\0")


def _has_form(form: bytes, part: bytes) -> bool:
    return re.fullmatch(form, part, re.DOTALL) is not None


def _has_words(numbers: bytes) -> bool:
    """Whether numbers read like a name of some length."""
    return any(
        sum(len(word) for word in re.findall(rb"[A-Za-z]+", line[0]) if not UNSPOKEN.search(word)) >= LETTERS
        for line in LINE.finditer(numbers.replace(b"\0", b""))
    )


def _unpacked(packed: Content, most: int, kind: int = zlib.MAX_WBITS) -> tuple[bytes, int, bytes]:
    """Unpack data, but not much more than `most` bytes: its first piece, how many bytes it has, and what follows."""
    unpacker, first, size = zlib.decompressobj(kind), b"", 0
    for at in range(0, len(packed), PIECE):
        waiting = packed[at : at + PIECE]
        while waiting and not unpacker.eof and size <= most:
            piece = unpacker.decompress(waiting, PIECE)
            first, size, waiting = first or piece, size + len(piece), unpacker.unconsumed_tail
        if unpacker.eof or size > most:
            return first, size, unpacker.unused_data + packed[at + PIECE :]
    raise _Damaged


def _png_parts(content: bytes) -> Iterator[str]:
    """A row of parts, each with its length, a name of four letters, its content and a checksum."""
    at, name, header, packed = 8, b"", b"", []
    while name != b"IEND":
        size, name = struct.unpack(">I4s", _take(content, at, 8))
        part, checksum = _take(content, at + 8, size), _take(content, at + 8 + size, 4)
        at += 12 + size
        if zlib.crc32(name + part) != int.from_bytes(checksum, "big"):
            raise _Damaged
        if name in CAN_HIDE or name == b"IHDR" and not _has_form(PLAIN, part):
            raise _OtherKind("PNG with transparency, a color palette or more than 8 bits, which can conceal text")
        if name == b"IHDR" and not header:
            header = part
        elif name == b"IDAT":
            packed.append(part)
        elif not _has_form(PNG_FORMS.get(name, NO_FORM), part):
            yield PNG_NAMES.get(name, UNKNOWN)
    if not _is_empty(content[at:]):
        yield AFTER_THE_END
    width, height, _, is_colour = struct.unpack(">IIBB", header[:10])
    size = height * (1 + width * (3 if is_colour else 1))  # with one more byte in front of each row
    _, found, rest = _unpacked(b"".join(packed), size)
    if found > size or rest:
        yield BETWEEN


def _jpeg_parts(content: bytes) -> Iterator[str]:
    """A photo, or one picture of a video or DICOM file. Every part starts with a mark, 0xFF and a number, and says how
    long it is. Only the packed picture has no length: it goes on up to the next mark."""
    if content[:2] != b"\xff\xd8":
        raise _Damaged
    at, mark, scans = 2, 0, 0
    while mark != END:
        lead = LEAD.search(content, at)
        if not lead:
            raise _Damaged
        if lead.start() > at:
            yield BETWEEN
        mark, at = _take(content, lead.end(), 1)[0], lead.end() + 1
        if mark == END:
            break
        size = int.from_bytes(_take(content, at, 2), "big")
        part, at = _take(content, at + 2, size - 2), at + size
        scans += mark == SCAN
        if mark in OTHER_WAYS or scans > 1:
            raise _OtherKind("progressive, multi-scan or lossless JPEG")
        if mark in TABLES:
            if _has_words(part):
                yield "coding tables of the image"
        elif not _has_form(JPEG_FORMS.get(mark, NO_FORM), part):
            yield JPEG_NAMES.get(mark, UNKNOWN)
        if mark == SCAN:
            following = NEXT_MARK.search(content, at)
            if not following:
                raise _Damaged
            at = following.start()
    if _is_complete(content[: at - 2].rstrip(b"\0")[:-1]):  # without its last byte, no picture should be
        yield BETWEEN
    if not _is_empty(content[at:]):
        yield AFTER_THE_END


def _is_complete(content: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(content), formats=["JPEG"]) as picture:
            picture.draft("L", (1, 1))  # as small as possible, which takes half of the time
            picture.load()
            return True
    except OSError:
        return False


def _jpeg_2000_parts(content: bytes) -> Iterator[str]:
    """One picture of a DICOM file, as this program and many others write it. The parts in front of the pixels have a
    mark and their length each, and the pixels say how long they are, too."""
    if content[:4] != b"\xff\x4f\xff\x51":
        raise _Damaged
    at = 2
    while (mark := _take(content, at, 2)) != PIXELS:
        size = int.from_bytes(_take(content, at + 2, 2), "big")
        part = _take(content, at + 4, size - 2)
        if mark not in JPEG_2000_FORMS:
            raise _OtherKind("JPEG 2000 in several parts, or with unusual ones")
        if not _has_form(JPEG_2000_FORMS[mark], part):
            yield JPEG_2000_NAMES.get(mark, UNKNOWN)
        elif mark == b"\xff\x5c" and _has_words(part):
            yield "coding tables of the image"
        at += 2 + size
    size = int.from_bytes(_take(content, at + 6, 4), "big")
    # The first and only part of the first and only tile, and then the pixels
    if _take(content, at, 14) != PIXELS + b"\0\x0a\0\0" + size.to_bytes(4, "big") + b"\0\x01\xff\x93":
        raise _OtherKind("JPEG 2000 in several parts, or with unusual ones")
    pixels, end = _take(content, at + 14, size - 14), at + size
    if _take(content, end, 2) != PICTURE_END:
        raise _Damaged
    # With a quarter of the rows and columns, it takes a seventh of the time. Pillow cannot do that with every size
    smaller = next((smaller for smaller in (2, 0) if _opens(content, smaller)), None)
    if smaller is None:
        raise _Damaged
    # Without its last byte, no picture should be complete
    if rest := pixels.rstrip(FILLING)[:-1]:
        shorter = content[: at + 6] + (14 + len(rest)).to_bytes(4, "big") + content[at + 10 : at + 14] + rest
        if _opens(shorter + PICTURE_END, smaller):
            yield BETWEEN
    if not _is_empty(content[end + 2 :]):
        yield AFTER_THE_END


def _opens(content: bytes, smaller: int) -> bool:
    try:
        with Image.open(io.BytesIO(content), formats=["JPEG2000"]) as picture:
            picture.reduce = smaller
            picture.load()
            return True
    except (OSError, ValueError):
        return False


def _avi_parts(content: Content) -> Iterator[str]:
    """A row of parts, each with a name of four letters and its length in front. A list only says what comes next."""
    at, base, frames, places, ends = 0, 0, [], {len(content)}, set()
    lists, lists_of_lists = {}, []
    while at < len(content):
        places.add(at)
        name, size = struct.unpack("<4sI", _take(content, at, 8))
        if name + content[at + 8 : at + 12] in AVI_LISTS:
            ends.add(at + 8 + size)
            if content[at + 8 : at + 12] == b"movi":
                base, frames = at + 8, []
            at += 12
            continue
        start, part = at + 8, _take(content, at + 8, size)
        at = start + size + size % 2
        if not _is_empty(content[start + size : at]):  # a part of odd length is followed by one empty byte
            yield BETWEEN
        if name == b"00dc":
            frames.append((start, size))
            yield from _jpeg_parts(part)
            continue
        if name in (b"strh", b"strf") and b"MJPG" not in part[:20]:
            raise _OtherKind("AVI with audio, or with frames that are not JPEG")
        if name in (b"idx1", b"ix00"):
            is_known = part == _list_of_frames(name, base, frames)
            lists[start - 8] = size + 8, len(frames)
        elif name == b"indx":  # its lists come later in the file
            is_known = True
            lists_of_lists.append(part)
        else:
            # The highest byte of a number is no letter, so without these bytes a text in several numbers is whole again
            is_known = _has_form(AVI_FORMS.get(name, NO_FORM), part) and not _has_words(
                re.sub(rb"[\0-\x1f]", b"", part)
            )
        if not is_known:
            yield UNKNOWN
            return
    if not ends <= places:  # every list ends where a part does
        raise _Damaged
    if not all(_names_lists(part, lists) for part in lists_of_lists):
        yield UNKNOWN


def _names_lists(part: bytes, lists: dict[int, tuple[int, int]]) -> bool:
    """Whether the list of the lists of frames, in a film above 1 GB, says where they are and nothing else.

    `lists`: where each one starts -> its size, and how many frames it names."""
    if len(part) < 24:
        return False
    count = int.from_bytes(part[4:8], "little")
    entries = part[24 : 24 + 16 * count]
    return (
        part[:4] == b"\x04\0\0\0"
        and part[8:24] == b"00dc" + bytes(12)
        and len(entries) == 16 * count
        and _is_empty(part[24 + 16 * count :])
        and all(
            # Some programs give the size without the name and the length in front
            start in lists and size in (lists[start][0], lists[start][0] - 8) and frames == lists[start][1]
            for start, size, frames in struct.iter_unpack("<Q2I", entries)
        )
    )


def _list_of_frames(name: bytes, base: int, frames: list[tuple[int, int]]) -> bytes:
    """What an AVI file has to say about the start and length of its frames. Above 1 GB, there is a second kind."""
    if name == b"idx1":
        return b"".join(struct.pack("<4s3I", b"00dc", 16, start - 8 - base, size) for start, size in frames)
    head = struct.pack("<HBBI4sQI", 2, 0, 1, len(frames), b"00dc", base, 0)
    return head + b"".join(struct.pack("<2I", start - base, size) for start, size in frames)


def _dicom_parts(path: Path, ds: Dataset) -> Iterator[str]:
    from pydicom.encaps import generate_frames, parse_basic_offsets, parse_fragments
    from pydicom.pixels.utils import get_expected_length
    from pydicom.uid import JPEG2000Lossless, JPEGBaseline8Bit

    packing = ds.file_meta.TransferSyntaxUID
    if packing.is_deflated:
        raise _OtherKind("DICOM files compressed as a whole")
    yield from _between_the_fields(path, ds)
    if "PixelData" not in ds:
        return
    if (ds.BitsAllocated, ds.BitsStored) != (8, 8):
        raise _OtherKind("DICOM with more than 256 gray levels, which can conceal text")
    if not packing.is_encapsulated:
        if not _is_empty(ds.PixelData[get_expected_length(ds) :]):
            yield AFTER_THE_END
        return
    parts_of = {JPEGBaseline8Bit: _jpeg_parts, JPEG2000Lossless: _jpeg_2000_parts}.get(packing)
    if parts_of is None:
        raise _OtherKind("DICOM with frames that are neither baseline JPEG nor lossless JPEG 2000")
    file, count = io.BytesIO(ds.PixelData), int(ds.get("NumberOfFrames") or 1)
    starts, first = parse_basic_offsets(file), file.tell()
    if not {first + start for start in starts} <= {*parse_fragments(file)[1]}:
        yield UNKNOWN
    file.seek(0)
    number = -1
    for number, frame in enumerate(generate_frames(file, number_of_frames=count)):
        if number == count:
            yield "more frames than the header specifies"
        yield from parts_of(frame)
    if number + 1 < count:  # viewers show what there is, so a date can stand there unnoticed
        yield "fewer frames than the header specifies"


def _between_the_fields(path: Path, ds: Dataset) -> Iterator[str]:
    """What pydicom passes over without a word: the first of two equal fields, and what follows the last field."""
    from pydicom.datadict import keyword_for_tag
    from pydicom.filereader import data_element_generator

    with path.open("rb") as file:
        file.seek(132)  # behind 128 free bytes and the letters DICM
        tags = [field.tag for field in data_element_generator(file, False, True, lambda tag, *_: tag.group != 2)]
        end = file.tell()
        for field in data_element_generator(file, *ds.original_encoding, defer_size=0):  # 0: only where it ends
            tags.append(field.tag)
            start, end = end, file.tell()
            if keyword_for_tag(field.tag) in SEQUENCES:
                if field.tag not in ds:  # pydicom gives up on the fields if the last one has no end
                    raise _Damaged
                file.seek(start)
                if file.read(end - start) not in _as_written(ds, field.tag):
                    yield "unknown data inside a sequence"
                file.seek(end)
        if end > file.seek(0, io.SEEK_END):
            raise _Damaged
        file.seek(end)
        if not _is_empty(file.read()):
            yield AFTER_THE_END
    tags = [tag for tag in tags if tag != 0]  # zeros at the end of a file read like fields
    if len({*tags}) < len(tags):
        yield "a duplicate field"


def _as_written(ds: Dataset, tag: BaseTag) -> Iterator[bytes]:
    """The bytes of a sequence that holds what pydicom reads from it and nothing else. The sequence and its entries can
    each give their length, or have a mark at the end."""
    from pydicom.filebase import DicomBytesIO
    from pydicom.filewriter import write_data_element

    sequence = deepcopy(ds[tag])
    for sequence.is_undefined_length in (False, True):
        for is_open in (False, True):
            for entry in sequence.value if sequence.VR == "SQ" else ():
                entry.is_undefined_length_sequence_item = is_open
            file = DicomBytesIO()
            file.is_implicit_VR, file.is_little_endian = ds.original_encoding
            write_data_element(file, sequence)
            yield file.getvalue()


def _nifti_parts(path: Path, content: Content) -> Iterator[str]:
    """A header, further texts, and the numbers of the picture. Often packed with gzip."""
    import nibabel as nib

    image, start, size, rest = nib.load(path), content[:PIECE], len(content), b""
    header, data = image.header, image.dataobj.offset
    end = data + math.prod(image.shape) * header.get_data_dtype().itemsize
    if start.startswith(GZIP):
        yield from _gzip_parts(start, file_stem(path))
        start, size, rest = _unpacked(content, end, zlib.MAX_WBITS | 16)
    if size < end:
        raise _Damaged
    texts = TEXTS.intersection(header.keys())
    yield from sorted(name for name in texts if header[name].item().strip(b"\0 "))
    if _has_words(b"".join(header[name].tobytes() for name in header.keys() if name not in texts)):
        yield "numeric header fields"
    if data > PIECE or not _is_empty(start[header.sizeof_hdr : data]):
        yield "extensions"
    if rest or size > end:
        yield AFTER_THE_END


def _gzip_parts(start: bytes, stem: str) -> Iterator[str]:
    """What stands in front of the packed data. A program that packs smith.nii writes this name into the packed file,
    where it survives when that is renamed."""
    flags, at = start[3], 10
    if flags & EXTRA:
        yield "extra field of the gzip header"
        at += 2 + int.from_bytes(start[10:12], "little")
    if flags & NAME:
        *folders, name = re.split(r"[/\\]", start[at:].split(b"\0")[0].decode("latin-1"))
        name = file_stem(Path(name))
        earlier = [*folders, *[name] * (name != stem)]
        # Together, because the numbers of several folders can be a date
        if any(earlier) and not is_harmless("_".join(earlier)):
            yield "original file name in the gzip header"
    if flags & COMMENT:
        yield "comment in the gzip header"
