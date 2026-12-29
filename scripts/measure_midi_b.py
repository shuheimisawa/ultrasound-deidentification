"""Does a planted identifier of MIDI-B get through? Compares the copies with those of The Cancer Imaging Archive (TCIA).

    uv run python scripts/measure_midi_b.py SYNTHETIC CURATED MIDI-B-UID-Mapping-Test.csv

MIDI-B (doi:10.7937/cf2p-aw56, CC BY 4.0) is the public benchmark for the de-identification of DICOM files. SYNTHETIC is
a folder with its ultrasound files, which hold synthetic identifiers; CURATED has the same files as TCIA de-identified
them. A word that TCIA removed must be missing in our copy, and so must every name, number, date and UID of the
original.

The proposed regions are approved as they are. TCIA's answer key is not used: it also asks for fields that TCIA keeps
and this program drops on purpose, such as shifted dates.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import tempfile
from pathlib import Path

import pydicom

from ultrasound_deidentification import known_patients
from ultrasound_deidentification.deidentify import WHOLE, load_files

ALWAYS = (
    "PatientName PatientID PatientBirthDate AccessionNumber ReferringPhysicianName StudyDate SeriesDate ContentDate "
    "StudyTime ContentTime SOPInstanceUID StudyInstanceUID SeriesInstanceUID"
).split()
NO_WORD = re.compile(r"[\s^,;:/=\\()\[\]'\"<>|]+")


def values(header: pydicom.Dataset) -> list[tuple[str, str]]:
    """Field and content of everything in the header but the pixels, private and nested fields as well."""
    found = []
    for element in header.iterall():
        if element.VR != "SQ" and element.keyword != "PixelData":
            content = element.value
            found.append((element.keyword, content.decode("latin-1") if isinstance(content, bytes) else str(content)))
    return found


def words(contents: list[tuple[str, str]]) -> set[str]:
    return {word.lower() for _, content in contents for word in NO_WORD.split(content) if len(word) > 2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("curated", type=Path)
    parser.add_argument("mapping", type=Path, help="TCIA's table with the old and the new UIDs")
    args = parser.parse_args()

    with args.mapping.open(newline="") as file:
        new_uid = {row["id_old"].strip("<>"): row["id_new"].strip("<>") for row in csv.DictReader(file)}
    curated = {}
    for path in args.curated.rglob("*.dcm"):
        header = pydicom.dcmread(path, stop_before_pixels=True)
        curated[header.SOPInstanceUID] = header

    with tempfile.TemporaryDirectory() as folder:
        known_patients.known_patients_file = lambda: Path(folder) / "known.json"  # they are no patients of a study
        # A copy, because the program keeps its private table beside the originals
        originals = shutil.copytree(args.synthetic, Path(folder) / "originals")
        session = load_files(originals)
        for number, item in enumerate(session.items):
            if item.undecided:
                session.set_shape(number, WHOLE)
            session.approve(number)
        clean = Path(folder) / "clean"
        session.export(clean)

        fields = compared = 0
        leaks = []
        for item in session.items:
            before = pydicom.dcmread(item.source, stop_before_pixels=True)
            reference = curated.get(new_uid.get(before.SOPInstanceUID))
            if reference is None:
                continue
            compared += 1
            planted = words(values(before)) - words(values(reference))
            planted |= words([(name, str(before.get(name, ""))) for name in ALWAYS])
            fields += sum(bool(words([field]) & planted) for field in values(before))
            after = pydicom.dcmread(clean / item.new_file, stop_before_pixels=True)
            left = words([*values(after), *values(after.file_meta), ("name of the file", item.new_file)]) & planted
            leaks += [(item.source, word) for word in sorted(left)]
        print(f"{compared} of {len(session.items)} files compared, {len(session.problems)} files not accepted")
        print(f"{fields} fields with something to remove, {len(leaks)} words left")
        for source, word in leaks:
            print(f"  {Path(source).relative_to(originals)}: {word}")


if __name__ == "__main__":
    main()
