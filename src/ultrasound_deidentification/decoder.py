"""Decodes compressed DICOM images in a separate process.

GDCM, the library for the rarer kinds of compression, crashes on some damaged images. In a separate process, the app
continues and reports which file could not be opened.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

END = b"end\n"
# Seconds without a new frame, after which the program is ended: on some damaged images, GDCM never comes back. A frame
# takes less than a few seconds, and the rest is for a busy computer or a slow network drive
PATIENCE = 300
TICK = 1.0  # seconds. They are counted one by one, so the time in which the computer sleeps does not count


def decoded_apart(path: Path, first: int, last: int, raw: bool = False, step: int = 1) -> Iterator[np.ndarray]:
    """The frames `first` to `last` - 1 of a DICOM file, or every `step`-th of them, colours as RGB. `raw`: colours as
    they are stored.

    Fewer if the file holds fewer. ValueError if one of them cannot be opened, TimeoutError if one does not come within
    PATIENCE.
    """
    # Everybody on this computer can see the words of a command, so the name of the file goes through a pipe
    order = json.dumps([str(path), first, last, raw, step]).encode()
    changes = {
        "PYTHONPATH": os.pathsep.join(filter(None, sys.path)),
        "OPENBLAS_NUM_THREADS": "1",  # starts faster
    }
    # No modules from the folder in which the user happens to be: Python puts it first, as an empty entry, and only
    # from 3.11 on there is a setting against that
    start = f"import sys; sys.path[:] = filter(None, sys.path); from {__name__} import _main; _main()"
    with subprocess.Popen(
        [sys.executable, "-c", start],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=os.environ | changes,
    ) as program:
        steps = []  # an odd number of them: we wait for a frame
        is_over, is_stuck = threading.Event(), threading.Event()
        threading.Thread(target=_end_if_stuck, args=(program, steps, is_over, is_stuck), daemon=True).start()
        try:
            program.stdin.write(order)
            program.stdin.close()
            steps.append("asked")
            while (line := program.stdout.readline()) != END:
                if is_stuck.is_set():
                    raise TimeoutError("the program that opens the pictures did not come back")
                if not line:
                    raise ValueError("the program that opens the pictures broke off")
                kind, shape = json.loads(line)
                size = int(np.dtype(kind).itemsize * np.prod(shape))
                frame = np.frombuffer(program.stdout.read(size), kind).reshape(shape)
                steps.append("came")  # what happens with the frame now may take as long as it wants
                yield frame
                steps.append("asked")
        finally:
            is_over.set()
            program.kill()


def decoded_together(path: Path, first: int, last: int, raw: bool, programs: int) -> Iterator[np.ndarray]:
    """The same frames, in their order, from several programs that work at the same time.

    If anything is wrong with the file, `decoded_apart` starts over alone and decides what can be used of it. Not after
    a TimeoutError, or a person would wait twice as long for the same answer.
    """
    done = 0
    if programs > 1:
        parts = [decoded_apart(path, first + k, last, raw, programs) for k in range(programs)]
        with contextlib.ExitStack() as all_of_them, ThreadPoolExecutor(programs) as pool:
            for part in parts:
                all_of_them.callback(part.close)
            with contextlib.suppress(ValueError):
                # Each starts now, and decodes its next frame while the others are asked for theirs
                waiting = [pool.submit(next, part, None) for part in parts]
                for _ in range(first, last):
                    if (frame := waiting[done % programs].result()) is None:
                        break
                    waiting[done % programs] = pool.submit(next, parts[done % programs], None)
                    done += 1
                    yield frame
                else:
                    return
    yield from islice(decoded_apart(path, first, last, raw), done, None)


def _end_if_stuck(
    program: subprocess.Popen, steps: list[str], is_over: threading.Event, is_stuck: threading.Event
) -> None:
    """End the program after PATIENCE without a new frame, and set `is_stuck`. Whoever reads from it then finds the end
    of its answer.

    A thread, because Windows has no way to read from a program with a time limit.
    """
    waited, before = 0.0, 0
    while not is_over.wait(TICK):
        now = len(steps)
        waited, before = waited + TICK if now % 2 and now == before else 0.0, now
        if waited >= PATIENCE:
            is_stuck.set()
            program.kill()
            return


def _main() -> None:
    from pydicom.pixels import iter_pixels

    leave_no_memory()
    path, first, last, raw, step = json.loads(sys.stdin.buffer.read())
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # whatever the libraries print must not get between the pictures
    frames = iter_pixels(path, indices=range(first, last, step) if first or step > 1 else None, raw=raw)
    _end_alone_after(PATIENCE)
    for frame in islice(frames, last - first):
        _end_alone_after(0)  # writing it takes as long as the app needs for the frame before
        answers.write(json.dumps([frame.dtype.str, frame.shape]).encode() + b"\n" + frame.tobytes())
        answers.flush()
        _end_alone_after(PATIENCE)
    _end_alone_after(0)
    answers.write(END)
    answers.close()


def _end_alone_after(seconds: int) -> None:
    """The system ends this process then, 0 for never. A stuck one would otherwise run on forever if the app was killed.
    `_end_if_stuck` does the same as long as there is an app, also on Windows, which knows no such alarm."""
    if hasattr(signal, "alarm"):
        signal.alarm(seconds)


def leave_no_memory() -> None:
    """Ubuntu and Windows save the memory of a program that crashes, and offer to send it to its makers. Here, it holds
    pictures of a patient. For this process only, so a program that uses the package as a library decides itself."""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    elif sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(3)  # SEM_FAILCRITICALERRORS and SEM_NOGPFAULTERRORBOX
