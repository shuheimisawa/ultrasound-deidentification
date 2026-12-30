"""Reads CSV tables such as patients.csv from any program, and writes files so that a crash cannot damage them."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import secrets
import stat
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


def read_cells(path: Path) -> list[list[str]]:
    """The lines of a table as Excel and other programs write it, without empty ones. The first names the columns."""
    text = read_text(path).replace("\0", "").lstrip()
    separator = max(",;\t", key=re.split(r"[\r\n]", text)[0].count)  # Excel writes ; in many countries
    # Not split into lines first: a file name can hold a character that Python takes for the end of a line
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
    try:
        return [cells for row in reader if any(cells := [cell.strip() for cell in row])]
    except csv.Error:
        raise DataError(
            f"Line {reader.line_num} of {path.name} cannot be read. Look for a quotation mark without its "
            "partner, there or above."
        ) from None


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Column names in lower case and the rows of a table, see `read_cells`."""
    header, *rows = read_cells(path) or [[]]
    header = [name.lower() for name in header]
    return header, [dict(zip(header, [*row, *[""] * len(header)])) for row in rows]


@contextlib.contextmanager
def whole_or_nothing(path: Path, encoding: str = "utf-8", only_mine: bool = False) -> Iterator[IO[str]]:
    """Write a text file anew. If that breaks off, even by a power cut, the file is as it was before.

    `only_mine`: nobody but the user may read it, also not while it is written. Windows goes by its folder instead."""
    # A name of its own, because two tabs or two programs can write the same file at the same time
    partial = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        rights = stat.S_IRUSR | stat.S_IWUSR if only_mine else 0o666  # the usual ones, less what the system takes away
        with open(partial, "w", encoding=encoding, newline="", opener=lambda *how: os.open(*how, rights)) as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        move(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def move(source: Path, target: Path) -> None:
    """Also over a file that is there."""
    # Windows refuses while another program replaces or reads the same file, which is over in a moment
    until = time.monotonic() + PATIENCE
    while True:
        try:
            return os.replace(source, target)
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


class Ledger:
    """A private JSON file, and a second one beside it with what has changed since, one change per line.

    So a change is saved as quickly with 20,000 files as with 20: only its own line is written, and not everything
    anew. `write` brings both together again. Whoever uses it holds the lock of the file, see `locked`.
    """

    def __init__(self, path: Path):
        self.path, self.changes = path, path.with_name(f"{path.stem}_changes.jsonl")
        self._left: tuple | None = None  # what both files were like when this program was done with them

    def is_as_left(self) -> bool:
        """Whether nobody else has written since."""
        return self._left is not None and self._left == self._on_disk()

    def has_changes(self) -> bool:
        return bool(self._on_disk()[1])

    def read(self) -> tuple[object, list[dict]]:
        """What the file holds, and the changes since in their order. None and [] if there is nothing.

        Raises ValueError if the file is damaged, and OSError if a drive or another program gives no access for a
        moment. A line that broke off, as in a power cut, is passed over."""
        try:
            whole = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, NotADirectoryError):
            whole = None
        try:
            lines = self.changes.read_bytes().split(b"\n")
        except (FileNotFoundError, NotADirectoryError):
            lines = []
        changes = []
        for line in filter(None, lines):
            with contextlib.suppress(ValueError):
                changes.append(json.loads(line))
        return whole, [change for change in changes if isinstance(change, dict)]

    def write(self, text: str) -> None:
        """Write everything anew."""
        with whole_or_nothing(self.path) as file:
            file.write(text)
        # After a crash right here, the old changes are read once more: whoever reads them compares the times
        self.changes.unlink(missing_ok=True)
        self._left = self._on_disk()

    def add(self, change: str) -> None:
        """Write one more change, JSON text without a line break."""
        with self.changes.open("ab") as file:
            file.write(f"\n{change}\n".encode())  # the break before it ends a line that broke off
            file.flush()
            os.fsync(file.fileno())
        self._left = self._on_disk()

    def _on_disk(self) -> tuple:
        """Another answer if anybody has written one of the files since. They are opened for that, because a network
        drive may answer from its memory otherwise."""
        return tuple(map(facts_of, (self.path, self.changes)))


def facts_of(path: Path) -> tuple[int, ...] | None:
    try:
        with path.open("rb") as file:
            facts = os.fstat(file.fileno())
    except OSError:
        return None
    return facts.st_ino, facts.st_size, facts.st_mtime_ns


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
