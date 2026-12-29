"""How long does the de-identification take, and how much memory? Opens a folder, writes the copies and checks them.

    uv run python scripts/measure_speed.py FOLDER
    uv run python scripts/measure_speed.py            # 4 made-up cine loops of 200 frames and 40 images

Every file is approved without a look at it, so the copies go into a temporary folder and are deleted at the end. The
folder itself is not changed.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ultrasound_deidentification import graphics, known_patients
from ultrasound_deidentification.deidentify import load_files
from ultrasound_deidentification.privacy_check import find_patient_details

LOOPS, FRAMES, IMAGES = 4, 200, 40


def make_scans(folder: Path) -> Path:
    """Uncompressed DICOM files with 1024 x 768 pixels and text around the scan, each with another image."""
    sys.path.append(str(Path(__file__).parents[1] / "tests"))
    import synthetic

    folder.mkdir()
    beating, still = synthetic.heart(32).frames, synthetic.gallbladder().frames
    for n in range(LOOPS + IMAGES):
        frames = np.resize(np.roll(beating, n, axis=0), (FRAMES, *beating.shape[1:])) if n < LOOPS else still.copy()
        frames[0, 0, 0] = n  # no two files are the same
        synthetic.write_dicom(folder / f"{n:02d}.dcm", frames, f"Testcase{n}", f"T{n}", "19500101", "F")
    return folder


def memory() -> float:
    """What the program holds now, in GB. 0 on Windows and macOS, which have no such file."""
    try:
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except OSError:
        return 0.0


def timed(name: str, work: Callable[[], object], frames: Callable[[], int]) -> object:
    highest, over = [memory()], threading.Event()

    def watch() -> None:
        while not over.wait(0.02):
            highest.append(memory())

    watcher = threading.Thread(target=watch)
    watcher.start()
    begin = time.perf_counter()
    try:
        result = work()
    finally:
        seconds = time.perf_counter() - begin
        over.set()
        watcher.join()
    says = f", {max(highest):.1f} GB" if max(highest) else ""
    print(f"{name:<8} {seconds:7.1f} s, {1000 * seconds / max(1, frames()):5.1f} ms per frame{says}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?", help="scans, also in subfolders")
    chosen = parser.parse_args().folder
    graphics.tell(print)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        known_patients.known_patients_file = lambda: Path(temporary) / "known.json"  # they are no patients of a study
        folder = chosen or make_scans(Path(temporary) / "scans")
        out, private, found = Path(temporary) / "clean", Path(temporary) / "private", []

        def frames() -> int:
            return sum(item.n_frames for item in found[0].items)

        timed("Search", lambda: found.append(load_files(folder)), frames)
        (session,) = found
        for i, item in enumerate(session.items):
            if not item.undecided:
                session.approve(i)
        summary = timed("Write", lambda: session.export(out, keys_dir=private), frames)
        timed("Check", lambda: find_patient_details(out), frames)
        print(f"{len(session.items)} files with {frames()} frames, {summary.exported} of them written")


if __name__ == "__main__":
    main()
