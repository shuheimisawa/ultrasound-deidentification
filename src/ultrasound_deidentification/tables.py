"""Reads CSV tables such as patients.csv from any program, and writes files so that a crash cannot damage them."""

from __future__ import annotations

import contextlib
import csv
import io
import os
import re
import secrets
import time
import unicodedata
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import IO

from ultrasound_deidentification.files import IMAGE_TYPES, VIDEO_TYPES, DataError

IS_WINDOWS = os.name == "nt"
PATIENCE = 2  # seconds in which another program should be done with a file


def read_text(path: Path) -> str:
    """A text file in any of the encodings that Excel and text editors write."""
    content = path.read_bytes()
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        guesses = ["utf-16"]
    else:
        # Bytes 81 to 9F start most Japanese characters, but are no letters in Western European text
        japanese = re.search(rb"[\x81-\x9f]", content)
        guesses = ["utf-8-sig", "cp932" if japanese else "cp1252"]
    for encoding in guesses:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DataError(
        f"The letters in {path.name} could not be read. In Excel, choose Save as and the type "
        "'CSV UTF-8'; in other programs, the encoding UTF-8."
    )


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Column names in lower case and the rows of a table as Excel and other programs write it."""
    text = read_text(path).replace("\0", "").lstrip()
    separator = max(",;\t", key=re.split(r"[\r\n]", text)[0].count)  # Excel writes ; in many countries
    # Not split into lines first: a file name can hold a character that Python takes for the end of a line
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
    try:
        header, *rows = [cells for row in reader if any(cells := [cell.strip() for cell in row])] or [[]]
    except csv.Error:
        raise DataError(
            f"Line {reader.line_num} of {path.name} cannot be read. Look for a quotation mark without its "
            "partner, there or above."
        ) from None
    header = [name.lower() for name in header]
    return header, [dict(zip(header, [*row, *[""] * len(header)])) for row in rows]


@contextlib.contextmanager
def whole_or_nothing(path: Path, encoding: str = "utf-8") -> Iterator[IO[str]]:
    """Write a text file anew. If that breaks off, even by a power cut, the file is as it was before."""
    # A name of its own, because two tabs or two programs can write the same file at the same time
    partial = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with partial.open("w", encoding=encoding, newline="") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        _put_in_place(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _put_in_place(partial: Path, path: Path) -> None:
    # Windows refuses while another program replaces or reads the same file, which is over in a moment
    until = time.monotonic() + PATIENCE
    while True:
        try:
            return os.replace(partial, path)
        except PermissionError:
            if not IS_WINDOWS or time.monotonic() > until:  # Excel has it open, or nobody may write here
                raise
            time.sleep(0.01)


def write_table(path: Path, columns: tuple[str, ...], rows: Iterable[dict]) -> None:
    """Replace a table, or leave it as it is if that fails: it can be the only link to the patients."""
    try:
        with whole_or_nothing(path, "utf-8-sig") as file:  # -sig: Excel needs it for names with accents
            writer = csv.DictWriter(file, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError as error:
        raise DataError(
            f"{path.name} could not be written. If it is open, close the table in Excel and run this step "
            "again. Otherwise the folder may be read-only: copy it to your own disk first."
        ) from error


@contextlib.contextmanager
def locked(path: Path, patience: float = 0) -> Iterator[bool]:
    """Lock a file against other programs that do the same. False if one of them has it for longer than `patience`, in
    seconds. The lock ends with the program, whatever happens to it."""
    with path.open("a") as file:
        with contextlib.suppress(OSError):  # anyone with access to the folder may use it, and it holds no data
            path.chmod(0o666)
        until = time.monotonic() + patience
        while not (is_mine := take_lock(file)) and time.monotonic() < until:
            time.sleep(0.01)
        yield is_mine


def take_lock(file: IO) -> bool:
    """Lock an open file until it is closed. False if another program has it."""
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    except OSError:
        pass  # some network drives know no locks. Every program works in a folder of its own there, too
    return True


ANY_KIND = "/*"  # after a name without an ending, in the table of patients. No file name ends like this


def table_key(name: str) -> str:
    """File name or path as written in a table -> the form in which it is compared."""
    # NFC: macOS stores accents as separate characters, Excel does not
    name = unicodedata.normalize("NFC", name.replace("\\", "/").lower())
    kind = next((kind for kind in sorted(IMAGE_TYPES, key=len, reverse=True) if name.endswith(kind)), "")
    return name[: len(name) - len(kind)]


def listed_as(table: Collection[str], path: Path) -> str:
    """The key in a table that speaks of a file, or "". It may give the path inside the folder or only the file name.

    The ending can be left out. `table_key` keeps that of a video, so that a table can tell scan.mp4 from scan.png. A
    row for scan.png says nothing about scan.mp4, so only a name with ANY_KIND speaks of a video without its ending.
    """
    name = table_key(path.as_posix())
    kind = next((kind for kind in VIDEO_TYPES if name.endswith(kind)), "")
    parts = name.split("/")
    keys = ("/".join(parts[i:]) for i in range(len(parts)))
    return next(
        (key for full in keys for key in (full, *[full.removesuffix(kind) + ANY_KIND] * bool(kind)) if key in table), ""
    )
