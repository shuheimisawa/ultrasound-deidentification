"""How often is the proposed area right on your own files?

    uv run python scripts/measure_area.py FOLDER

Go through a folder in the app first, correct every area that is wrong, and approve the files. This script searches the
files again and compares what the network and what the rules propose with what you approved. An area counts as wrong if
its border is somewhere more than 2 % of the picture's width away from yours. It changes none of your decisions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from ultrasound_deidentification._slicer.image_area import area_pixels
from ultrasound_deidentification.deidentify import APPROVED, Session, load_files
from ultrasound_deidentification.find_area import are_apart, by_both, by_network, by_rules


def compare(folder: Path) -> tuple[Session, dict[str, list[int]]]:
    """The session with your decisions, and the numbers of the approved files that belong to each line of the result."""
    session, lists = load_files(folder), defaultdict(list)
    session.remember_decisions()
    for i, item in enumerate(session.items):
        if item.status != APPROVED:
            continue
        yours, frames = area_pixels(item.corners, item.shape), session.frames(i)
        brightest = frames.max(axis=0)
        brightest = brightest.max(axis=2) if brightest.ndim == 3 else brightest
        network = by_network(brightest)
        known = frames, brightest, item.text | dict.fromkeys(item.dark_text, range(item.n_frames))
        for name, (area, is_proposed) in (
            ("rules wrong", by_rules(*known)),
            ("wrong", (network, True) if network else by_both(*known)),  # as in `deidentify._open`
        ):
            is_wrong = not is_proposed or are_apart(area_pixels(area, item.shape), yours)
            lists[name] += [item.number] * is_wrong
        lists["not sure"] += [item.number] * (network is None)
    session.forget_frames()
    return session, lists


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the folder with the originals that you have reviewed")
    session, lists = compare(parser.parse_args().folder)
    n = sum(item.status == APPROVED for item in session.items)
    if not n:
        raise SystemExit("No file of this folder is approved yet. Go through it in the app first.")
    print(f"{n} approved files")
    for name, words in (
        ("wrong", "The proposal was wrong"),
        ("not sure", "The network was not sure, so the rules were asked"),
        ("rules wrong", "The rules alone would have been wrong"),
    ):
        print(f"{words:50}{len(lists[name]):5}{len(lists[name]) / n:7.0%}")
    if lists["wrong"]:
        print("Numbers of the files with a wrong proposal:", *lists["wrong"])


if __name__ == "__main__":
    main()
