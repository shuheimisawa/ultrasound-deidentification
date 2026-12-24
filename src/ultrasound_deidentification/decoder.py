"""Decodes compressed DICOM images in a separate process.

GDCM, the library for the rarer kinds of compression, crashes on some damaged images. In a separate process, the app
continues and reports which file could not be opened.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np

END = b"end\n"


def decoded_apart(path: Path, first: int, last: int, raw: bool = False) -> Iterator[np.ndarray]:
    """The frames `first` to `last` - 1 of a DICOM file, colours as RGB. `raw`: colours as they are stored.

    Fewer if the file holds fewer. ValueError if one of them cannot be opened.
    """
    # Everybody on this computer can see the words of a command, so the name of the file goes through a pipe
    order = json.dumps([str(path), first, last, raw]).encode()
    changes = {
        "PYTHONPATH": os.pathsep.join(filter(None, sys.path)),
        "PYTHONSAFEPATH": "1",  # no modules from the folder in which the user happens to be
        "OPENBLAS_NUM_THREADS": "1",  # starts faster
    }
    with subprocess.Popen(
        [sys.executable, "-m", __name__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=os.environ | changes,
    ) as program:
        try:
            program.stdin.write(order)
            program.stdin.close()
            while (line := program.stdout.readline()) != END:
                if not line:
                    raise ValueError("the program that opens the pictures broke off")
                kind, shape = json.loads(line)
                size = int(np.dtype(kind).itemsize * np.prod(shape))
                yield np.frombuffer(program.stdout.read(size), kind).reshape(shape)
        finally:
            program.kill()


def _main() -> None:
    from pydicom.pixels import iter_pixels

    _leave_no_memory()
    path, first, last, raw = json.loads(sys.stdin.buffer.read())
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # whatever the libraries print must not get between the pictures
    frames = iter_pixels(path, indices=range(first, last) if first else None, raw=raw)
    for frame in islice(frames, last - first):
        answers.write(json.dumps([frame.dtype.str, frame.shape]).encode() + b"\n" + frame.tobytes())
        answers.flush()
    answers.write(END)
    answers.close()


def _leave_no_memory() -> None:
    # Ubuntu and Windows save the memory of a program that crashes, and offer to send it to its makers. Here, it holds
    # pictures of a patient.
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    elif sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(3)  # SEM_FAILCRITICALERRORS and SEM_NOGPFAULTERRORBOX


if __name__ == "__main__":
    _main()
