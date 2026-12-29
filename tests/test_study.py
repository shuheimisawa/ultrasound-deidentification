"""One patient whose scans come in several sessions, each in an input folder of its own: a longitudinal study, or an
exam that was saved in two halves. Saved into one output folder, they are one patient. Two people never become one."""

import json
import re
import shutil
import stat
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pydicom
import pytest

from test_cleaning import approved, dicom, photo, table
from ultrasound_deidentification import clean_copies, known_patients
from ultrasound_deidentification._slicer.dicom_header import DATES, STANDARD
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.clean_copies import new_header
from ultrasound_deidentification.config import settings_folder
from ultrasound_deidentification.deidentify import load_files
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.output_folders import BY_PATIENT, FOLDERS_FILE, MARK, ONE_FOLDER, ORIGINAL
from ultrasound_deidentification.privacy_check import find_patient_details
from ultrasound_deidentification.session import Session
from ultrasound_deidentification.tables import read_rows, write_table
from ultrasound_deidentification.who_is_who import KEY_FILE, PRIVATE_FOLDER, UID_KEY_FILE, can_be_recognised

WITH_DATES = (*STANDARD, *DATES)
EXAM = {"StudyInstanceUID": "1.2.826.1.1", "SeriesInstanceUID": "1.2.826.1.1.1"}


def visit(folder: Path, day: str = "20200110", seed: int = 0, born: str = "19700102", **header) -> Path:
    """An input folder with one more scan of a made-up patient."""
    dicom(folder / f"scan_{seed}.dcm", seed, StudyDate=day, PatientBirthDate=born, **header)
    return folder


def save(folder: Path, out: Path, **options):
    return approved(folder).export(out, options=WITH_DATES, **options)


def headers(out: Path) -> list[pydicom.Dataset]:
    return sorted((pydicom.dcmread(path) for path in out.rglob("*.dcm")), key=lambda ds: ds.StudyDate)


def names(out: Path) -> list[str]:
    """The new names in the order of the shifted dates, one for each copy."""
    return [str(ds.PatientID) for ds in headers(out)]


def days(out: Path, patient: str = "") -> list[int]:
    """How long after the first copy each one was made. Every patient has another shift: they cannot be compared."""
    ours = [ds for ds in headers(out) if ds.PatientID == patient or not patient]
    dates = [datetime.strptime(ds.StudyDate, "%Y%m%d") for ds in ours]
    return [(date - dates[0]).days for date in dates]


def listed(out: Path) -> dict[str, str]:
    return {row["file"]: row["patient"] for row in read_rows(out / "patients.csv")[1]}


def saved() -> str:
    return known_patients.known_patients_file().read_text()


# ---- one patient stays one


def test_a_second_input_folder_goes_on_with_the_study(tmp_path):
    first, second, out = visit(tmp_path / "january"), visit(tmp_path / "july", "20200710", 1), tmp_path / "study"
    dicom(second / "new.dcm", 2, "Roe^Richard", "88456", "19620304", StudyDate="20200711")
    before = save(first, out)
    assert "other input folder" not in str(before)
    done = save(second, out)
    [doe] = {name for name in names(out) if names(out).count(name) == 2}  # and Roe has another name
    assert days(out, doe) == [0, 182]
    assert set(listed(out).values()) == set(names(out)) and len(listed(out)) == 3
    assert done.continued == 1
    assert "1 patient was there already, from another input folder, and keeps the new name" in str(done)
    assert "private table" not in str(done).split("KEEP PRIVATE")[0] and "could not be" not in str(done)
    # Each private table alone still tells whose every copy of its folder is
    for folder, number in ((first, 1), (second, 2)):
        rows = read_rows(folder / PRIVATE_FOLDER / KEY_FILE)[1]
        assert len(rows) == number and all(listed(out)[row["new_file"]] == row["patient"] for row in rows)
    assert not find_patient_details(out)


def test_the_earlier_input_folder_need_not_be_there_and_the_study_can_be_moved(tmp_path):
    """The first scans can lie on a USB drive, and the output folder can get another name between two sessions."""
    out = tmp_path / "study"
    for number, day in enumerate(("20200110", "20200710", "20210110")):
        folder = visit(tmp_path / f"visit{number}", day, number)
        done = save(folder, out)
        shutil.rmtree(folder)
        out = out.rename(tmp_path / f"study_after_{number}")
    assert len(set(names(out))) == 1 and days(out) == [0, 182, 366] and done.continued == 1


def test_a_withdrawn_file_goes_also_after_the_output_folder_got_another_name(tmp_path):
    first, out = visit(visit(tmp_path / "one"), seed=1), tmp_path / "study"
    save(first, out)
    out = out.rename(tmp_path / "study of 2020")
    session = approved(first)
    session.skip(0)
    assert session.export(out, options=WITH_DATES).kept == 1
    assert len(listed(out)) == len(names(out)) == 1


@pytest.mark.parametrize("lost", ["deleted", "never written"])
def test_without_the_table_in_the_output_folder_the_study_goes_on(lost, tmp_path, monkeypatch):
    out = tmp_path / "study"
    save(visit(tmp_path / "one"), out)
    if lost == "deleted":
        (out / "patients.csv").unlink()
    else:
        (out / "patients.csv").write_text("file,patient\n")
    done = save(visit(tmp_path / "two", "20200710", 1), out)
    assert done.continued == 1 and days(out) == [0, 182] and len(listed(out)) == 2


def test_a_lost_key_does_not_split_an_exam(tmp_path):
    out = tmp_path / "study"
    for k in range(2):
        save(visit(tmp_path / f"{k}", seed=k, **EXAM), out)
    for k in range(2):
        (tmp_path / f"{k}" / PRIVATE_FOLDER / UID_KEY_FILE).unlink()
        save(tmp_path / f"{k}", out)
        assert len({ds.StudyInstanceUID for ds in headers(out)}) == 1


def test_two_halves_of_an_exam_stay_one_exam(tmp_path):
    out, picture = tmp_path / "study", {**EXAM, "SeriesNumber": 1}
    save(visit(tmp_path / "today", seed=1, InstanceNumber=1, **picture), out)
    second = visit(tmp_path / "tomorrow", seed=2, InstanceNumber=2, **picture)
    session = approved(second)
    new_header(session, session.items[0], tmp_path / "elsewhere", frozenset(WITH_DATES))  # it draws a key of its own
    session.export(out, options=WITH_DATES)
    one, other = headers(out)
    for keyword in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "StudyDate"):
        assert one[keyword].value == other[keyword].value
    assert one.SOPInstanceUID != other.SOPInstanceUID


def test_the_uids_stay_right_with_patients_of_several_sessions(tmp_path):
    """Every input folder has a key of its own, so one key for the whole study would split the exams of others."""
    out, other_exam = tmp_path / "study", {"StudyInstanceUID": "1.2.826.2", "SeriesInstanceUID": "1.2.826.2.1"}
    save(visit(tmp_path / "one", seed=1, **EXAM), out)
    two = visit(tmp_path / "two", seed=2)
    dicom(two / "roe.dcm", 3, "Roe^Richard", "88456", "19620304", **other_exam)
    save(two, out)
    three = visit(tmp_path / "three", seed=4, **EXAM)
    dicom(three / "roe.dcm", 5, "Roe^Richard", "88456", "19620304", **other_exam)
    save(three, out)
    known_patients.known_patients_file().unlink()  # and they stay right without the file: the private folder has them
    assert save(three, out).kept == 2
    exams = {}
    for ds in map(pydicom.dcmread, out.rglob("*.dcm")):
        exams.setdefault((ds.PatientID, ds.StudyInstanceUID), []).append(ds)
    assert sorted(map(len, exams.values())) == [1, 2, 2]


def test_more_files_in_the_same_input_folder_stay_as_they_are(tmp_path):
    folder, out = visit(tmp_path / "scans"), tmp_path / "study"
    save(folder, out)
    first = names(out)
    done = save(visit(folder, "20200710", 1), out)
    assert set(names(out)) == set(first) and days(out) == [0, 182] and done.kept == 1 and not done.study


def test_saving_a_session_again_changes_nothing(tmp_path):
    first, second, out = visit(tmp_path / "one"), visit(tmp_path / "two", "20200710", 1), tmp_path / "study"
    save(first, out), save(second, out)
    before, known = listed(out), saved()
    for folder in (second, first, second):
        done = save(folder, out)
        assert done.kept == 1 and done.continued == 1 and "could not be" not in str(done)
    assert listed(out) == before and saved() == known


def test_a_copy_of_an_input_folder_is_told(tmp_path):
    """As when everything of a patient is exported from the archive once more, with the visits before."""
    first, out = visit(tmp_path / "one"), tmp_path / "study"
    save(first, out)
    again = shutil.copytree(first, tmp_path / "two", ignore=shutil.ignore_patterns(PRIVATE_FOLDER))
    done = save(visit(again, "20200710", 1), out)
    assert len(set(names(out))) == 1 and len(listed(out)) == 3
    assert "1 file is the same as in another input folder" in str(done)


def test_photos_and_videos_with_a_table_of_patients(tmp_path):
    out = tmp_path / "study"
    for number, name in enumerate(("P 01", "p01")):
        photo(tmp_path / f"visit{number}/a.png", number)
        photo(tmp_path / f"visit{number}/b.png", number + 5)
        table(tmp_path / f"visit{number}", ("a.png", name), ("b.png", f"Q{number}"))
        done = save(tmp_path / f"visit{number}", out)
    assert sorted(map([*listed(out).values()].count, set(listed(out).values()))) == [1, 1, 2]
    assert done.continued == 1


def test_a_name_with_a_birth_date_is_enough(tmp_path):
    """Portable scanners often have no patient ID. In one input folder, both together make a patient, too."""
    out = tmp_path / "study"
    for number, day in enumerate(("20200110", "20200710")):
        dicom(tmp_path / f"v{number}/a.dcm", number, "Doe^Jane", "", "19700102", StudyDate=day)
        save(tmp_path / f"v{number}", out)
    assert len(set(names(out))) == 1 and days(out) == [0, 182]


def test_original_names_of_files(tmp_path):
    out = tmp_path / f"study_{MARK}"
    for number, day in enumerate(("20200110", "20200710")):
        save(visit(tmp_path / f"v{number}/Smith", day, number).parent, out, folders=ORIGINAL)
    assert listed(out).keys() == {"Smith/scan_0.dcm", "Smith/scan_1.dcm"} and len(set(names(out))) == 1


def test_a_withdrawn_file_does_not_end_the_study(tmp_path):
    first, second, out = visit(tmp_path / "one"), visit(tmp_path / "two", "20200710", 1), tmp_path / "study"
    save(first, out), save(second, out)
    session = approved(first)
    session.skip(0)
    session.export(out, options=WITH_DATES)
    assert len(listed(out)) == 1
    save(visit(tmp_path / "three", "20210110", 2), out)
    assert len(set(names(out))) == 1 and days(out) == [0, 184]
    # Approved again, it is back under the same name
    save(first, out)
    assert len(set(names(out))) == 1 and days(out) == [0, 182, 366]


def test_a_patient_who_is_in_the_study_no_more_gets_a_new_name(tmp_path):
    """The content of the output folder says who belongs to the study, not what this computer remembers."""
    first, out = visit(tmp_path / "one"), tmp_path / "study"
    save(first, out)
    before = {*names(out)}
    session = approved(first)
    session.skip(0)
    session.export(out)
    save(visit(tmp_path / "two", seed=1), out)
    assert len(names(out)) == 1 and not before & {*names(out)}


# ---- one input folder and two output folders


def test_one_input_folder_in_two_studies_has_one_name(tmp_path):
    first = visit(tmp_path / "one")
    for study in ("a", "b"):
        save(first, tmp_path / study)
    second = visit(tmp_path / "two", "20200710", 1)
    for study in ("a", "b"):
        assert save(second, tmp_path / study).continued == 1
    assert len({*names(tmp_path / "a"), *names(tmp_path / "b")}) == 1 and days(tmp_path / "b") == [0, 182]


def test_other_studies_are_separate(tmp_path):
    for study in ("a", "b"):
        assert not save(visit(tmp_path / f"for_{study}"), tmp_path / study).study
    assert names(tmp_path / "a") != names(tmp_path / "b")


def test_a_session_that_was_saved_elsewhere_first_keeps_its_names_and_that_is_told(tmp_path):
    first, second, out = visit(tmp_path / "one"), visit(tmp_path / "two", "20200710", 1), tmp_path / "study"
    save(first, out)
    save(second, tmp_path / "elsewhere")
    said = "1 patient has two new names in the output folder"
    done = save(second, out)
    assert names(tmp_path / "elsewhere")[0] in names(out) and len(set(names(out))) == 2 and not done.continued
    assert said in str(done) and said in str(save(first, out))
    # A third session does not make it worse: it is one of the two
    save(visit(tmp_path / "three", "20210110", 2), out)
    assert len(set(names(out))) == 2


# ---- two people stay two


@pytest.mark.parametrize(
    "one, other",
    [
        ({"born": "19700102"}, {"born": "19700103"}),
        ({"IssuerOfPatientID": "Hospital A"}, {"IssuerOfPatientID": "Hospital B"}),
        ({"born": "", "name": "Doe^Jane"}, {"born": "19700102", "name": "Roe^Richard"}),
        ({"born": "", "name": "Doe^Jane"}, {"born": "", "name": "Roe^Richard"}),
    ],
    ids=["birth date", "issuer", "name without a birth date", "name"],
)
def test_the_same_id_for_two_people(one, other, tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one", **one), out)
    done = save(visit(tmp_path / "two", "20200710", 1, **other), out)
    assert len(set(names(out))) == 2 and not done.continued
    said = str(done)
    assert "1 patient has the same ID as a patient from another input folder" in said
    assert not re.search("77123|Doe|Roe|Hospital|1970", said.replace(str(tmp_path), ""))
    # Each of them is recognised the next time
    for number, who in enumerate((one, other), 2):
        assert save(visit(tmp_path / f"later{number}", seed=number, **who), out).continued == 1
    assert sorted(map(names(out).count, set(names(out)))) == [2, 2]
    # And nobody guesses which of the two it is if the files do not say it
    assert not save(visit(tmp_path / "unsure", seed=9, born="", name=""), out).continued
    assert len(set(names(out))) == 3


@pytest.mark.parametrize(
    "one, other",
    [
        ({"name": "Doe^Jane"}, {"name": "DOE^JANE^A"}),
        ({"name": "Doe^Jane"}, {"name": "Smith^Jane"}),
        ({"name": "Doe^Jane"}, {"name": "Roe^Mary"}),  # the birth date is the same
        ({"born": ""}, {"born": "19700102"}),
        ({"born": "19000101"}, {"born": "19700102"}),  # what a scanner fills in
        ({"IssuerOfPatientID": "HOSPITAL A"}, {"IssuerOfPatientID": "Hospital  a"}),
        ({}, {"IssuerOfPatientID": "Hospital A"}),
    ],
)
def test_one_person_in_other_words(one, other, tmp_path):
    save(visit(tmp_path / "one", **one), tmp_path / "study")
    assert save(visit(tmp_path / "two", seed=1, **other), tmp_path / "study").continued == 1


@pytest.mark.parametrize(
    "one, other", [("Smith^John", "Miller^John"), ("Smith^John", "Smith^Mary"), ("Doe^Jane^^Mrs", "Roe^Mary^^Mrs")]
)
def test_a_part_of_a_name_makes_nobody_the_same_person(one, other, tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one", number="12", born="", name=one), out)
    done = save(visit(tmp_path / "two", seed=1, number="12", born="", name=other), out)
    assert len(set(names(out))) == 2 and "has the same ID as a patient from another input folder" in str(done)


def test_the_same_id_and_birth_date_with_another_name_is_told(tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one", number="12", born="19700101"), out)
    done = save(visit(tmp_path / "two", seed=1, number="12", born="19700101", name="Roe^Richard"), out)
    assert "although the name in the header is another one" in str(done)
    assert "another one" not in str(save(visit(tmp_path / "three", seed=2, number="12", born="19700101"), out))


@pytest.mark.parametrize("saved_before", [False, True])
def test_a_skipped_file_says_nothing_about_a_patient(saved_before, tmp_path):
    """The file of somebody else with the same ID was left out, and comes in an input folder of its own."""
    one, out = visit(tmp_path / "one", number="12"), tmp_path / "study"
    dicom(one / "roe.dcm", 1, "Roe^Richard", "12", "19620304", StudyDate="20200110")
    session = approved(one)
    if saved_before:
        session.export(out)
    session.skip(next(i for i, item in enumerate(session.items) if item._born == "19620304"))
    session.export(out)
    save(visit(tmp_path / "two", seed=2, number="12", name="Roe^Richard", born="19620304"), out)
    assert len(names(out)) == len(set(names(out))) == 2


@pytest.mark.parametrize("saved_before", [False, True])
def test_a_skipped_file_does_not_give_its_new_name_to_somebody_else(saved_before, tmp_path):
    """The one with this ID who is known already was left out this time, and the other one was not."""
    roe, out = {"number": "12", "name": "Roe^Richard", "born": "19620304"}, tmp_path / "study"
    save(visit(tmp_path / "one", number="12"), out)
    two = visit(visit(tmp_path / "two", "20200710", 1, number="12"), "20200711", 2, **roe)
    session = approved(two)
    doe, other = sorted(range(2), key=lambda i: session.items[i]._born == "19620304")
    if saved_before:  # both, then the advice is followed: the other one gets an input folder of its own
        session.export(out, options=WITH_DATES)
        session.skip(other)
        session.export(out, options=WITH_DATES)
        two = visit(tmp_path / "three", "20200711", 2, **roe)
        save(two, out)
    else:
        session.skip(doe)
        session.export(out, options=WITH_DATES)
    rows = read_rows(two / PRIVATE_FOLDER / KEY_FILE)[1]
    name = next(row["patient"] for row in rows if row["original_file"].endswith("scan_2.dcm"))
    assert len(names(out)) == 2 + saved_before and len(set(names(out))) == 2 and names(out).count(name) == 1


def test_an_input_folder_that_is_filled_again_with_somebody_else(tmp_path):
    folder, out = visit(tmp_path / "incoming", number="12"), tmp_path / "study"
    save(folder, out)
    (folder / "scan_0.dcm").unlink()
    roe = {"number": "12", "name": "Roe^Richard", "born": "19620304", **EXAM}
    for _ in range(2):  # it is said until it is solved
        done = save(visit(folder, "20200710", 1, **roe), out)
        assert "1 patient ID had another birth date, name or issuer in an earlier session" in str(done)
    # What it advises works
    save(visit(tmp_path / "own", "20200710", 1, **roe), out)
    session = approved(folder)
    session.skip(0)
    session.export(out)
    assert len(names(out)) == len(set(names(out))) == 2


@pytest.mark.parametrize("somebody_else", [False, True])
def test_a_visit_that_takes_the_place_of_another_leaves_its_copies(somebody_else, tmp_path):
    """Scanners call the first file of every exam IM_0001. Whoever put the next visit into the same folder lost the
    copies of the last one."""
    folder, out, exam = tmp_path / "incoming", tmp_path / "study", {"StudyInstanceUID": "1.2.826.1.1"}
    who = {"number": "88000", "name": "Roe^Richard", "born": "19620304"} if somebody_else else {}
    save(dicom(folder / "IM_0001", 0, StudyDate="20200110", **exam).parent, out)
    session = approved(dicom(folder / "IM_0001", 1, **who, StudyDate="20200710", StudyInstanceUID="1.2.826.1.2").parent)
    assert clean_copies.withdrawn_copies(session, out) == 0
    for _ in range(2):
        done = session.export(out, options=WITH_DATES)
        assert len(names(out)) == 2 and len(set(names(out))) == 1 + somebody_else
        assert "1 file of an earlier export belongs to an original that is no longer in the input folder" in str(done)
    assert somebody_else or days(out) == [0, 182]
    assert {*listed(out)} == {path.relative_to(out).as_posix() for path in out.rglob("*.dcm")}


@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.parametrize("skipped", [False, True])
def test_a_corrected_file_of_the_same_exam_still_replaces_its_copy(skipped, lost, tmp_path):
    folder, out, exam = tmp_path / "scans", tmp_path / "study", {"StudyInstanceUID": "1.2.826.1.1"}
    save(dicom(folder / "IM_0001", 0, **exam).parent, out)
    if lost:  # as the program advises if it is damaged
        (folder / PRIVATE_FOLDER / UID_KEY_FILE).unlink()
    dicom(folder / "IM_0002", 5, **exam)
    page = CleanPage(approved(dicom(folder / "IM_0001", 1, number="88000", **exam).parent), out)  # the right ID now
    page.metadata(0)
    if skipped:
        page.session.skip(0)
    page.save()
    assert len(names(out)) == len(listed(out)) == 2 - skipped


@pytest.mark.parametrize("series", ["", "1.2.826.7"])
def test_a_visit_whose_files_do_not_name_their_study(series, tmp_path):
    """The series tells it as well. Without one, nobody knows, and the page says what was removed."""
    folder, out = tmp_path / "incoming", tmp_path / "study"
    for i, day in enumerate(("20200110", "20200710")):
        exam = {"StudyInstanceUID": "", "SeriesInstanceUID": series and f"{series}.{i}"}
        done = save(dicom(folder / "IM_0001", i, StudyDate=day, **exam).parent, out)
    assert ("was taken by another one with the same name" in str(done)) == (len(names(out)) == 1) == (not series)


def test_a_table_of_an_earlier_version_gets_the_exams(tmp_path):
    folder, out = visit(tmp_path / "one", **EXAM), tmp_path / "study"
    save(folder, out)
    path = folder / PRIVATE_FOLDER / KEY_FILE
    header, rows = read_rows(path)
    assert header[-1] == "original_exam" and rows[0]["original_exam"] == EXAM["StudyInstanceUID"]
    write_table(path, tuple(header[:-1]), [{name: rows[0][name] for name in header[:-1]}])
    assert save(folder, out).kept == 1
    assert read_rows(path)[1][0]["original_exam"] == EXAM["StudyInstanceUID"]


@pytest.mark.parametrize("closed_before_saving", [False, True])
def test_a_withdrawn_copy_goes_although_the_next_visit_has_its_place(closed_before_saving, tmp_path):
    """The page had promised it: withdrawn, not saved, and then the next visit came into the same folder."""
    folder, out = tmp_path / "incoming", tmp_path / "study"

    def review(seed: int) -> Session:
        session = load_files(dicom(folder / "IM_0001", seed, StudyInstanceUID=f"1.2.826.1.{seed}").parent)
        session.remember_decisions()
        session.approve(0)
        return session

    session = review(1)
    session.export(out)
    before = {*listed(out)}
    session.skip(0)
    session.stop()
    session = review(2)
    if closed_before_saving:
        session.stop()
        session = review(2)
    assert clean_copies.withdrawn_copies(session, out) == 1
    done = session.export(out)
    session.stop()
    assert len(listed(out)) == len(names(out)) == 1 and not before & {*listed(out)} and "CAUTION" not in str(done)


def test_a_copy_that_was_withdrawn_once_and_approved_again_stays(tmp_path):
    folder, out = tmp_path / "incoming", tmp_path / "study"

    def review(seed: int, skip: bool = False) -> None:
        session = load_files(dicom(folder / "IM_0001", seed, StudyInstanceUID=f"1.2.826.1.{seed}").parent)
        session.remember_decisions()
        session.approve(0)
        if skip:
            session.skip(0)
        else:
            session.export(out)
        session.stop()

    for seed, skip in ((1, False), (1, True), (2, True), (1, False)):
        review(seed, skip)
    before = {*listed(out)}
    review(3)
    assert len(before) == 1 and before < {*listed(out)} and len(names(out)) == 2


def test_a_name_that_is_taken_gives_the_same_new_one_at_every_save(tmp_path):
    """With their original names, the last visit has IM_0001.dcm already."""
    folder, out = tmp_path / "incoming", tmp_path / f"study_{MARK}"
    save(visit(folder, **EXAM), out, folders=ORIGINAL)
    session = approved(visit(folder, "20200710", StudyInstanceUID="1.2.826.1.2"))
    session.export(out, options=WITH_DATES, folders=ORIGINAL)
    before = listed(out)
    done = session.export(out, options=WITH_DATES, folders=ORIGINAL)
    assert len(before) == 2 and listed(out) == before and done.kept == 1


def test_a_photo_that_takes_the_place_of_another_is_told(tmp_path):
    """It does not say to which exam it belongs."""
    folder, out = tmp_path / "incoming", tmp_path / "study"
    save(photo(folder / "IM_0001.png", 0).parent, out)
    done = save(photo(folder / "IM_0001.png", 1).parent, out)
    assert len(listed(out)) == 1 and "was taken by another one with the same name" in str(done)


@pytest.mark.parametrize(
    "one, other",
    [
        ({"number": "77123"}, {"number": "077123"}),
        ({"number": "ab-77123"}, {"number": "AB77123"}),
        ({}, {"number": ""}),
        ({"number": ""}, {"number": "", "name": "DOE^JANE"}),
    ],
)
def test_somebody_who_seems_to_be_there_already_is_told(one, other, tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one", **one), out)
    done = save(visit(tmp_path / "two", seed=1, **other), out)
    assert len(set(names(out))) == 2 and "1 patient seems to be in the output folder already" in str(done)


def test_an_id_alone_joins_nobody_after_the_private_file_and_an_original_are_lost(tmp_path):
    one, out = visit(tmp_path / "one", number="12"), tmp_path / "study"
    save(visit(one, seed=1, number="88000"), out)
    (one / "scan_0.dcm").unlink()
    known_patients.known_patients_file().unlink()
    save(one, out)
    done = save(visit(tmp_path / "two", seed=2, number="12", name="Roe^Richard", born="19620304"), out)
    assert len(names(out)) == len(set(names(out))) == 3 and "This computer does not know 1 patient" in str(done)


def test_newborns_without_a_name_are_not_joined(tmp_path):
    out, baby = tmp_path / "study", {"number": "", "name": "Doe^Baby", "born": "20200101"}
    save(visit(tmp_path / "one", **baby), out)
    done = save(visit(tmp_path / "two", seed=1, **baby), out)
    assert len(set(names(out))) == 2 and "could not be compared" in str(done)


@pytest.mark.parametrize("number", ["ANONYMOUS", "000", "test", "1"])
def test_an_id_that_stands_for_nobody_is_not_recognised(number, tmp_path):
    out = tmp_path / "study"
    for k in range(2):
        done = save(visit(tmp_path / f"{k}", seed=k, number=number, born=""), out)
    assert len(set(names(out))) == 2 and "1 patient without a patient ID could not be compared" in str(done)


def test_who_can_be_recognised():
    """What is known from a file name only holds in its own folder: patient01 is another person in the next one."""
    for patient in ("DICOM patient ID 77123", "listed p1", "listed 1", "DICOM patient name Doe^Jane 19700102"):
        assert can_be_recognised(patient, alone=True) and can_be_recognised(patient, alone=False)
    for patient in (
        *("named patient1", "file 0a1b", "listed unknown", "DICOM patient ID 0000", "DICOM patient name Doe^Jane"),
        *("DICOM patient name Doe 19700102", "DICOM patient name Doe^Jane 19000101"),
        *("DICOM patient name Unknown^Male 19700102", "DICOM patient name Doe^Jane 19701332"),
    ):
        assert not can_be_recognised(patient, alone=False), patient
    assert can_be_recognised("DICOM patient ID 1", alone=False) and not can_be_recognised("DICOM patient ID 1", True)


def test_names_of_files_and_unknown_patients_are_never_joined(tmp_path):
    out = tmp_path / "study"
    for k in range(2):
        photo(tmp_path / f"{k}" / "patient01.png", k)
        photo(tmp_path / f"{k}" / "scan.png", k + 5)
        done = save(tmp_path / f"{k}", out)
    assert len(set(listed(out).values())) == 4 and not done.continued
    assert "2 patients without a patient ID could not be compared" in str(done) and "no record" not in str(done)


def test_a_new_name_that_somebody_else_got_by_chance(tmp_path):
    """Among a million names, two studies share some. The name alone must not tell who somebody is."""
    first, out = visit(tmp_path / "one"), tmp_path / "study"
    save(first, tmp_path / "elsewhere")
    name = names(tmp_path / "elsewhere")[0]
    # Another computer has given the same name to another patient in this output folder
    other = f"{name}_0a1b2c3d.dcm"
    shutil.copy(next((tmp_path / "elsewhere").glob("*.dcm")), dicom(out / other))
    table(out, (other, name))
    done = save(visit(tmp_path / "two", seed=1), out)
    assert not done.continued and "This computer does not know 1 patient" in str(done)
    # Also for an input folder that brings this name along: then its patient gets that of the second session
    save(first, out)
    ours = [patient for file, patient in listed(out).items() if file != other]
    assert listed(out)[other] == name and len(ours) == 2 and len({*ours}) == 1 and name not in ours
    # And if its patient was never here before: a new one
    third = visit(tmp_path / "three", seed=3, number="88456", name="Roe^Richard")
    save(third, tmp_path / "elsewhere too")
    [brought] = names(tmp_path / "elsewhere too")
    another = f"{brought}_0a1b2c3d.dcm"
    shutil.copy(next((tmp_path / "elsewhere too").glob("*.dcm")), out / another)
    table(out, *listed(out).items(), (another, brought))
    save(third, out)
    assert list(listed(out).values()).count(brought) == 1 and listed(out)[another] == brought
    assert save(first, out).kept == 1


def test_new_names_differ_from_all_that_this_computer_knows(tmp_path):
    save(visit(tmp_path / "one"), tmp_path / "a")
    name = names(tmp_path / "a")[0]
    session = approved(visit(tmp_path / "two", number="88456", name="Roe^Richard"))
    session.items[0].name = f"{name}_0a1b2c3d"  # drawn when the folder was opened
    session.export(tmp_path / "b")
    assert names(tmp_path / "b") != [name]


# ---- what a person sees before


def test_the_new_header_is_the_one_that_is_saved(tmp_path):
    out, picture = tmp_path / "study", {**EXAM, "InstanceNumber": 7}
    save(visit(tmp_path / "one", **picture), out)
    session = approved(visit(tmp_path / "two", "20200710", 1, **picture))
    shown = new_header(session, session.items[0], out, frozenset(WITH_DATES))[1]
    session.export(out, options=WITH_DATES)
    written = headers(out)[1]
    assert shown.PatientID == headers(out)[0].PatientID
    assert all(written[each.tag] == each for each in shown if each.keyword != "DerivationDescription")


def test_the_header_is_the_one_that_is_saved_after_others_were_deleted(tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one"), out)
    page = CleanPage(approved(visit(tmp_path / "two", "20200710", 1)), out, WITH_DATES, BY_PATIENT)

    def shown() -> str:
        return next(row["new"] for row in page.metadata(0)["rows"] if row["name"] == "PatientID")

    before = shown()
    assert [before] == names(out)
    for path in out.rglob("*.dcm"):
        path.unlink()
    now = shown()
    page.save()
    assert [now] == names(out) != [before]


def test_a_look_at_the_header_does_not_move_the_dates_like_another_study(tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one"), out)
    session = approved(visit(tmp_path / "two", seed=1))
    new_header(session, session.items[0], out, frozenset(WITH_DATES))
    session.export(tmp_path / "other", options=WITH_DATES)
    one, two = headers(out)[0], headers(tmp_path / "other")[0]
    assert one.PatientID != two.PatientID and one.StudyDate != two.StudyDate


def test_a_kept_copy_never_has_an_old_name(tmp_path):
    """With their original names, the file has the same name before and after."""
    folder, out = visit(tmp_path / "scans"), tmp_path / f"study_{MARK}"
    save(folder, out, folders=ORIGINAL)
    before = names(out)
    table(folder, ("scan_0.dcm", "P1"))
    assert not save(folder, out, folders=ORIGINAL).kept
    assert names(out) != before and names(out) == [*listed(out).values()]


# ---- the private file


def test_the_private_file_names_nobody_and_is_for_the_user_alone(tmp_path):
    dicom(tmp_path / "Smith/a.dcm", 1, StudyDate="20200110", IssuerOfPatientID="Hospital A")
    photo(tmp_path / "Smith/photo.png")
    table(tmp_path / "Smith", ("photo.png", "Garcia"))
    done = save(tmp_path / "Smith", tmp_path / f"study_{MARK}", folders=ORIGINAL)
    text = saved()
    known = json.loads(text)
    assert len(known["patients"]) == 2
    for word in ("Smith", "Doe", "Jane", "77123", "19700102", "20200110", "Garcia", "Hospital", "photo", str(tmp_path)):
        assert word.lower() not in text.lower()
    # Nothing of it is in the output
    marks = {known["key"], *re.findall("[0-9a-f]{32,}", text)}
    for path in done.out_dir.rglob("*.*"):
        assert not [mark for mark in marks if mark.encode() in path.read_bytes()]
    place = known_patients.known_patients_file()
    if sys.platform != "win32":
        assert stat.S_IMODE(place.stat().st_mode) == 0o600
    # Wherever a copy of it lies, the check of an output folder finds it
    shutil.copy(place, done.out_dir / "list.json")
    assert "THE PRIVATE LIST OF KNOWN PATIENTS" in str(find_patient_details(done.out_dir))


def test_two_computers_give_the_same_patient_other_marks(tmp_path):
    marks = []
    for k in range(2):
        save(visit(tmp_path / f"{k}"), tmp_path / f"study{k}")
        marks.append(set(re.findall("[0-9a-f]{32}", saved())))
        known_patients.known_patients_file().unlink()
    assert not marks[0] & marks[1]


@pytest.mark.parametrize("content", ["", "{", "[]", '{"key": "00", "patients": []}', '{"key": 1}', "é", None])
def test_without_the_private_file_saving_works_and_says_what_is_missing(content, tmp_path):
    out, place = tmp_path / "study", known_patients.known_patients_file()
    save(visit(tmp_path / "one"), out)
    place.unlink() if content is None else place.write_text(content, encoding="utf-8")
    done = save(visit(tmp_path / "two", "20200710", 1), out)
    assert done.exported == 1 and len(set(names(out))) == 2 and "This computer does not know 1 patient" in str(done)
    assert ("is damaged" in str(done)) == (content is not None)
    # From now on, the second one is known, and the first one after its folder was opened once
    assert save(visit(tmp_path / "three", seed=2, number="5", name="Roe^Richard"), out).exported == 1
    load_files(tmp_path / "one")
    assert "no record" not in str(save(tmp_path / "three", out))


@pytest.mark.parametrize("key", ["", "00", "ab" * 31])
def test_a_damaged_key_is_replaced(key, tmp_path):
    out, place = tmp_path / "study", known_patients.known_patients_file()
    save(visit(tmp_path / "one"), out)
    place.write_text(json.dumps(json.loads(saved()) | {"key": key}))
    save(visit(tmp_path / "two", seed=1), out)
    done = save(visit(tmp_path / "three", seed=2), out)
    assert done.continued == 1 and len(json.loads(saved())["key"]) == 64 and "is damaged" not in str(done)


def test_what_a_crash_left_beside_the_private_file_goes_with_the_next_save(tmp_path):
    save(visit(tmp_path / "one"), tmp_path / "study")
    left = known_patients.known_patients_file().with_name("PRIVATE_known_patients.json.0a1b2c3d.tmp")
    left.write_text("half of it")
    save(visit(tmp_path / "two", seed=1), tmp_path / "study")
    assert not left.exists() and len(set(names(tmp_path / "study"))) == 1


def test_where_the_private_file_cannot_be_written(tmp_path, monkeypatch):
    (tmp_path / "file").touch()
    monkeypatch.setattr(known_patients, "known_patients_file", lambda: tmp_path / "file" / "known.json")
    done = save(visit(tmp_path / "one"), tmp_path / "study")
    assert done.exported == 1 and "could not be saved for later sessions" in str(done)
    assert "This computer does not know 1 patient" in str(save(visit(tmp_path / "two", seed=1), tmp_path / "study"))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such rights")
def test_a_file_that_cannot_be_read_now_is_not_replaced(tmp_path):
    save(visit(tmp_path / "one"), tmp_path / "study")
    place, before = known_patients.known_patients_file(), saved()
    place.chmod(0)
    said = str(save(visit(tmp_path / "two", seed=1), tmp_path / "study"))
    place.chmod(0o600)
    assert "cannot be read" in said and "could not be saved for later" in said and saved() == before


def test_sessions_of_earlier_versions_are_known_once_their_folder_was_opened(tmp_path):
    first, out = visit(tmp_path / "one", **EXAM), tmp_path / "study"
    save(first, out)
    known_patients.known_patients_file().unlink()
    load_files(first)
    done = save(visit(tmp_path / "two", "20200710", 1, **EXAM), out)
    assert done.continued == 1 and days(out) == [0, 182]
    assert len({ds.StudyInstanceUID for ds in headers(out)}) == 1


def test_two_programs_that_save_at_the_same_moment(tmp_path):
    folders = [visit(tmp_path / f"{k}", number=f"7712{k}") for k in range(6)]
    sessions, problems = [*map(approved, folders)], []

    def run(session, study):
        try:
            session.export(study)
        except Exception as error:  # noqa: BLE001 - for the assertion below
            problems.append(error)

    # Each has an output folder of its own here, so that only the private file is shared
    runs = [threading.Thread(target=run, args=(session, tmp_path / f"s{k}")) for k, session in enumerate(sessions)]
    for each in runs:
        each.start()
    for each in runs:
        each.join()
    assert not problems and len(json.loads(saved())["patients"]) == 6


def test_two_programs_that_save_the_same_patient_into_one_study(tmp_path):
    """One of them has to wait, and then finds the patient whom the other has saved."""
    out, waited = tmp_path / "study", []
    sessions = [approved(visit(tmp_path / f"{k}", f"2020{k + 1:02d}10", k)) for k in range(4)]

    def run(session):
        for _ in range(400):
            try:
                return session.export(out, options=WITH_DATES)
            except DataError as error:
                waited.append(str(error))
                time.sleep(0.05)

    runs = [threading.Thread(target=run, args=(session,)) for session in sessions]
    for each in runs:
        each.start()
    for each in runs:
        each.join()
    assert len(names(out)) == len(listed(out)) == 4 and len(set(names(out))) == 1
    assert days(out) == [0, 31, 60, 91]
    assert all("Another export" in said or "another export" in said for said in waited)


def test_the_private_table_wins(tmp_path):
    """If somebody restores an old table, or the file of the computer is of another time."""
    first, out = visit(tmp_path / "one"), tmp_path / "study"
    save(first, out)
    known = json.loads(saved())
    right = known["patients"][0]["shift"]
    known["patients"][0] |= {"shift": right - 7, "uid_key": "0" * 64}
    known_patients.known_patients_file().write_text(json.dumps(known))
    assert save(first, out).kept == 1
    again = json.loads(saved())["patients"][0]
    key = (first / PRIVATE_FOLDER / UID_KEY_FILE).read_text().split()[-1]
    assert again["shift"] == right and again["uid_key"] == key


@pytest.mark.parametrize("with_table", [False, True])
def test_two_that_were_kept_apart_can_be_joined(with_table, tmp_path):
    """What the summary advises after a wrong birth date works, although the date is still wrong."""
    one, two = visit(tmp_path / "one"), visit(tmp_path / "two", "20200710", 1, born="19700201")
    out = tmp_path / "study"
    if with_table:
        table(one, ("scan_0.dcm", "P1"))
        table(two, ("scan_1.dcm", "P1"))
    save(one, out)
    said = str(save(two, out))
    assert len(set(names(out))) == 2 and "copy the scans of the patient" in said
    assert ("with their rows of patients.csv" in said) == with_table
    shutil.copy(two / "scan_1.dcm", one)
    if with_table:
        table(one, ("scan_0.dcm", "P1"), ("scan_1.dcm", "P1"))
    session = approved(two)
    session.skip(0)
    session.export(out, options=WITH_DATES)
    assert "two copies" not in str(save(one, out))
    assert len(set(names(out))) == 1 and days(out) == [0, 182] and len(listed(out)) == 2


def test_patients_without_an_id_can_be_joined_with_a_table(tmp_path):
    out, folders = tmp_path / "study", [tmp_path / "one", tmp_path / "two"]
    for k, folder in enumerate(folders):
        photo(folder / "patient01.png", k)
        said = str(save(folder, out))
    assert "add a patients.csv" in said and len(set(listed(out).values())) == 2
    for folder in folders:
        table(folder, ("patient01.png", "P1"))
        save(folder, out)
    assert len(set(listed(out).values())) == 1 and len(listed(out)) == 2


# ---- folders


def folders_in(out: Path) -> dict[str, set[str]]:
    """Which patients are in each folder of the output folder."""
    found: dict[str, set[str]] = {}
    for file, patient in listed(out).items():
        found.setdefault(file.rpartition("/")[0], set()).add(patient)
    return found


def test_folders_of_a_later_session_get_the_next_numbers(tmp_path):
    out = tmp_path / "study"
    for k, folder in enumerate(("Smith", "Garcia", "Smith/left")):
        visit(tmp_path / "one" / folder, seed=k, number=f"10{k}5")
    for k, folder in enumerate(("Mueller", "Smith")):
        visit(tmp_path / "two" / folder, seed=k + 5, number=f"20{k}5")
    save(tmp_path / "one", out), save(tmp_path / "two", out)
    assert {folder.split("/")[0] for folder in folders_in(out)} == {f"folder_0{k}" for k in range(1, 5)}
    assert all(len(patients) == 1 for patients in folders_in(out).values())
    # They stay, and the private table of each input folder tells which is which
    before = listed(out)
    save(tmp_path / "one", out), save(tmp_path / "two", out)
    assert listed(out) == before
    new = {
        row["original_folder"]: row["new_folder"]
        for row in read_rows(tmp_path / "two" / PRIVATE_FOLDER / FOLDERS_FILE)[1]
    }
    assert {*new.values()} == {"folder_03", "folder_04"}


def test_folders_that_had_a_number_elsewhere_do_not_get_mixed(tmp_path):
    out = tmp_path / "study"
    for k in range(2):
        visit(tmp_path / f"{k}" / "Smith", seed=k, number=f"10{k}5")
        save(tmp_path / f"{k}", tmp_path / f"own{k}")
        save(tmp_path / f"{k}", out)
    assert folders_in(out).keys() == {"folder_01", "folder_02"}


def test_folders_inside_a_folder_that_keeps_its_name(tmp_path):
    out = tmp_path / "study"
    for k in range(2):
        visit(tmp_path / f"{k}" / "healthy" / "Smith", seed=k, number=f"10{k}5")
        session = load_files(tmp_path / f"{k}", keep_folders=["healthy"])
        session.approve(0)
        session.export(out)
    assert folders_in(out).keys() == {"healthy/healthy_01", "healthy/healthy_02"}


def test_one_folder_for_each_patient(tmp_path):
    out = tmp_path / "study"
    for k, day in enumerate(("20200110", "20200710")):
        visit(tmp_path / f"{k}" / "Smith", day, k)
        visit(tmp_path / f"{k}" / "Garcia", day, k + 5, number=f"8{k}456", name=f"Garcia^Ana{k}")
        done = save(tmp_path / f"{k}", out, folders=BY_PATIENT)
    assert len(folders_in(out)) == 3 and all({folder} == patients for folder, patients in folders_in(out).items())
    assert sorted(len([*folder.iterdir()]) for folder in out.iterdir() if folder.is_dir()) == [1, 1, 2]
    assert done.continued == 1 and not find_patient_details(out)
    # Another choice moves them, and leaves no empty folder behind
    save(tmp_path / "1", out, folders=ONE_FOLDER)
    assert len([*out.glob("*.dcm")]) == 2 and len([path for path in out.iterdir() if path.is_dir()]) == 2


# ---- the front page


def test_the_front_page_tells_what_follows(tmp_path):
    out, page = tmp_path / "study", StartPage(tmp_path)
    for k in range(2):
        visit(tmp_path / "one" / f"Smith{k}", seed=k, number=f"10{k}5")
    two = visit(tmp_path / "two" / "Garcia", seed=5, number="1005").parent
    page.usual(str(tmp_path / "one"))
    assert not page.study(str(tmp_path / "one"), str(out))["says"]
    save(tmp_path / "one", out)
    assert not page.study(str(tmp_path / "one"), str(out))["says"]  # its own copies
    assert [row["number"] for row in page.usual(str(two))["tree"]] == [1]
    said = page.study(str(two), str(out))
    assert said["says"].startswith("Holds 2 patients from other input folders. The same patient ID keeps")
    assert [row["number"] for row in said["tree"]] == [3] and "not know" not in said["says"]
    table(two, ("Garcia/scan_5.dcm", "P1"))
    assert "The same patient ID or name in patients.csv keeps" in page.study(str(two), str(out))["says"]
    (two / "patients.csv").unlink()
    assert not page.study(str(two), str(tmp_path / "new"))["says"]  # and what the page shows is what is saved
    assert [row["number"] for row in page.study(str(two), str(tmp_path / "new"))["tree"]] == [1]
    save(two, out)
    assert "folder_03" in folders_in(out)
    known_patients.known_patients_file().unlink()
    three = visit(tmp_path / "three", seed=9)
    assert "does not know 2 of them" in page.study(str(three), str(out))["says"]
    load_files(two)
    assert "does not know 1 of them" in page.study(str(three), str(out))["says"]


def test_the_numbers_on_the_front_page_are_those_of_the_copies(tmp_path):
    out, page = tmp_path / "study", StartPage(tmp_path)
    save(visit(tmp_path / "one" / "Smith").parent, out)
    for k in range(4):
        visit(tmp_path / "two" / f"Garcia{k}", seed=k + 1, number=f"10{k}5")
    page.usual(str(tmp_path / "two"))
    shown = {row["name"]: row["number"] for row in page.study(str(tmp_path / "two"), str(out))["tree"]}
    session = approved(tmp_path / "two")
    session.folder_numbers = page._numbers_in(tmp_path / "two", out)[1]  # as `StartPage.clean` does
    session.export(out)
    rows = read_rows(tmp_path / "two" / PRIVATE_FOLDER / FOLDERS_FILE)[1]
    assert {row["original_folder"]: int(row["number"]) for row in rows} == shown
    assert sorted(shown.values()) == [2, 3, 4, 5]


def test_the_page_of_the_review_saves_the_same(tmp_path):
    out = tmp_path / "study"
    save(visit(tmp_path / "one"), out)
    page = CleanPage(approved(visit(tmp_path / "two", "20200710", 1)), out, WITH_DATES, BY_PATIENT)
    shown = {row["name"]: row["new"] for row in page.metadata(0)["rows"]}
    assert "1 patient was there already" in page.save()["summary"]
    assert shown["PatientID"] == names(out)[0] == names(out)[1] and shown["StudyDate"] == headers(out)[1].StudyDate


def test_a_crash_before_the_patients_were_saved_is_made_up_for(tmp_path, monkeypatch):
    first, out = visit(tmp_path / "one"), tmp_path / "study"
    with monkeypatch.context() as crash:
        crash.setattr(clean_copies, "remember", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            save(first, out)
    load_files(first)
    assert save(visit(tmp_path / "two", seed=1), out).continued == 1


def test_the_patients_are_known_before_the_long_tables(tmp_path, monkeypatch):
    """With 20,000 files, the report takes ten seconds, in which a person closes the program."""
    first, out = visit(tmp_path / "one"), tmp_path / "study"
    with monkeypatch.context() as crash:
        crash.setattr(clean_copies, "field_report", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            save(first, out)
    assert save(visit(tmp_path / "two", seed=1), out).continued == 1


def test_inspect_reads_the_tables_once(tmp_path, monkeypatch):
    """With 20,000 patients in the output folder, each look at a header took seven seconds, and approving waited."""
    out, read = tmp_path / "study", []
    save(visit(tmp_path / "one"), out)
    page = CleanPage(approved(visit(tmp_path / "two", "20200710", 1)), out, WITH_DATES, BY_PATIENT)
    really = clean_copies.Study
    monkeypatch.setattr(clean_copies, "Study", lambda others: read.append(1) or really(others))
    for _ in range(3):
        page.metadata(0)
    assert len(read) == 1
    save(visit(tmp_path / "three", "20200810", 2), out)  # another program saves there
    read.clear()
    page.metadata(0)
    assert len(read) == 1
    waits = threading.Event()
    monkeypatch.setattr(clean_copies, "read_keys", lambda _: waits.wait(5) and [])
    page.session._names_there = None
    look = threading.Thread(target=page.metadata, args=(0,))
    look.start()
    assert page._one_at_a_time.acquire(timeout=1)  # an approval does not wait for the tables
    page._one_at_a_time.release()
    waits.set()
    look.join()


def test_on_windows_the_private_file_is_in_the_folder_that_stays_on_the_computer(monkeypatch):
    """Windows can copy the usual settings folder to the server of a hospital."""
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setenv("APPDATA", "C:/Users/test/AppData/Roaming")
    monkeypatch.setenv("LOCALAPPDATA", "C:/Users/test/AppData/Local")
    assert "Local" in settings_folder(is_private=True).parts and "Roaming" in settings_folder().parts
