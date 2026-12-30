"""Labels: a person chooses them, the table holds nothing else, and what is typed on the image is only suggested."""

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest

import synthetic
from test_app import Browser, when
from ultrasound_deidentification import label_reader
from ultrasound_deidentification._slicer.dicom_header import PRESETS
from ultrasound_deidentification.app import inspection, label_lists
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.label_lists import MANY, OWN, LabelLists
from ultrasound_deidentification.app.server import Server
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.deidentify import APPROVED, load_files
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import FAILED, SEARCHED
from ultrasound_deidentification.labels import (
    CHOSEN_FILE,
    LABELS_FILE,
    MOST,
    STARTERS,
    UNCLEAR,
    Labels,
    checked,
    neat,
    read_labels,
    read_list,
    tidy,
    why_not,
    write_labels,
)
from ultrasound_deidentification.privacy_check import find_patient_details
from ultrasound_deidentification.session import MayBeAName
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

ZONES = {"Zone": ["R1", "R2", "R3", "L1"], "Finding": ["B-lines", "Effusion"]}


def lung() -> dict:
    return {group: [*labels] for group, labels in ZONES.items()}


def rows_of(out_dir) -> list[dict]:
    with open(out_dir / LABELS_FILE, encoding="utf-8-sig", newline="") as file:
        return [*csv.DictReader(file)]


@pytest.fixture
def scans(raw_scans, tmp_path):
    return shutil.copytree(raw_scans, tmp_path / "scans")


@pytest.fixture
def labelled(scans):
    """A review with labels, before anything was chosen."""
    session = load_files(scans)
    session.labels = Labels(lung())
    session.remember_decisions()
    return session


# ---- the list


@pytest.mark.parametrize("spelled", ["R1", "r1", "r 1", "R-1", "R_1", "R.1", " R 1 ", "Ｒ1"])
def test_one_label_in_many_spellings(spelled):
    assert tidy(spelled) == tidy("R1") != tidy("R12")


@pytest.mark.parametrize(
    ("typed", "shown"),
    [
        ("r1", "R1"),
        (" l  1", "L1"),
        ("r-12", "R12"),
        ("a4c", "a4c"),
        ("B-lines", "B-lines"),
        ("deep  breath", "deep breath"),
    ],
)
def test_short_labels_are_shown_in_one_way(typed, shown):
    assert neat(typed) == shown and checked({"Zone": [typed]}) == {"Zone": [shown]}
    assert Labels({"Zone": []}).add("Zone", typed) == ("Zone", shown)


@pytest.mark.parametrize(
    "text",
    [
        "category,label\nZone,R1\nZone,r 1\nZone,R2\nQualität,gut\n",
        "Zone;R1\r\nZone;R2\r\n\r\nQualität;gut",
        "Group\tLabel\nZone\tR1\nzone\tR2\nQualität\tgut\n",
        '"Zone","R1"\n"Zone","R2"\n"Qualität","gut"\n',
    ],
)
def test_a_list_comes_from_any_usual_table(text):
    assert read_list(text) == {"Zone": ["R1", "R2"], "Qualität": ["gut"]}


def test_a_plain_list_is_one_group():
    assert read_list("label\nR1\nR2\n") == {"Other": ["R1", "R2"]}


@pytest.mark.parametrize("text", ["", "\n\n", "category,label\n", "Zone,=1+1", "Zone,2024-03-14", "Zone,DOE^JANE"])
def test_a_list_that_is_none_or_holds_more_than_labels_is_refused(text):
    with pytest.raises(DataError):
        read_list(text)


def test_a_list_has_an_end():
    with pytest.raises(DataError, match=str(MOST)):
        checked({"Zone": [f"Z{n}" for n in range(MOST + 1)]})


@pytest.mark.parametrize("name", STARTERS)
def test_the_lists_to_begin_with_are_accepted(name):
    assert checked(STARTERS[name]) == STARTERS[name]


@pytest.mark.parametrize("text", ["R1", "B-lines", "3:00", "FV prox", "A4C", "Links", "Grade 2", "Valsalva", "肺"])
def test_what_can_be_a_label(text):
    assert not why_not(text)


@pytest.mark.parametrize(
    "text",
    ["", " ", "=SUM(A1)", "+1", "-1", "@x", "a;b", "a\nb", "x" * 41, "...", "14.03.2024", "4711081599", "Müller"],
)
def test_what_cannot_be_a_label(text):
    assert why_not(text, ["MÜLLER^EVA"])


# ---- the lists that the program remembers


def test_a_list_is_made_once_and_is_there_the_next_time():
    lists = LabelLists()
    assert lists.names() == [*STARTERS, OWN] and lists.last == OWN and lists.get(OWN) == {"Label": []}
    lists.change(OWN, {"Label": ["r 1", "R1", "L2"]})
    lists.change("Heart", {"View": ["PLAX"]})
    again = LabelLists()
    assert (
        again.last == "Heart" and again.get("Heart") == {"View": ["PLAX"]} and again.get(OWN) == {"Label": ["R1", "L2"]}
    )
    assert {each["name"]: each["undo"] for each in again.as_shown() if each["undo"]} == {"Heart": "reset"}
    assert [each["name"] for each in again.as_shown() if each["own"]] == [OWN]
    again.change("Heart", None)
    assert LabelLists().get("Heart") == STARTERS["Heart"]


def test_an_imported_list_can_be_removed_and_there_are_not_too_many():
    lists = LabelLists()
    lists.change("From the hospital", {"Zone": ["R1"]})
    assert LabelLists().last == "From the hospital" and lists.as_shown()[-1]["undo"] == "remove"
    lists.change("From the hospital", None)
    assert LabelLists().names() == [*STARTERS, OWN] and LabelLists().last == OWN
    for n in range(MANY):
        lists.change(f"List {n}", {"Zone": ["R1"]})
    with pytest.raises(DataError, match="Remove one"):
        lists.change("One more", {"Zone": ["R1"]})


def test_the_last_group_cannot_be_lost():
    lists = LabelLists()
    lists.change(OWN, {})
    assert lists.get(OWN) == {"Label": []}


@pytest.mark.parametrize("wrong", ["", "{", "[]", '{"lists": []}', '{"lists": {"a": {"Zone": ["=1+1"]}}, "last": "a"}'])
def test_a_damaged_file_of_lists_does_not_stop_the_program(wrong):
    label_lists.settings_file().write_text(wrong)
    assert LabelLists().names() == [*STARTERS, OWN]


def test_lists_work_where_nothing_can_be_saved(tmp_path, monkeypatch):
    (tmp_path / "file").touch()
    monkeypatch.setattr(label_lists, "settings_file", lambda: tmp_path / "file" / "labels.json")
    lists = LabelLists()
    lists.change(OWN, {"Label": ["R1"]})
    assert lists.get(OWN) == {"Label": ["R1"]}


def test_a_list_made_before_the_folder_was_known_cannot_name_a_patient(labelled):
    """On the front page, nobody knows yet how the patients of the folder are called."""
    labelled.use_labels({"Zone": ["R1", "Testcase"]})
    labelled.label(0, "Zone", "R1", True)
    with pytest.raises(DataError, match="could identify"):
        labelled.label(0, "Zone", "Testcase", True)
    assert labelled.labels_of(0) == {"Zone": ["R1"]}


# ---- what a person chooses


def test_another_zone_replaces_the_first_but_findings_add_up():
    labels = Labels(lung())
    labels.choose("a", "Zone", "R1", True)
    labels.choose("a", "Zone", "R2", True)
    labels.choose("a", "Finding", "Effusion", True)
    labels.choose("a", "Finding", "B-lines", True)
    assert labels.of("a") == {"Zone": ["R2"], "Finding": ["B-lines", "Effusion"]}  # in the order of the list
    labels.choose("a", "Zone", "R3", True, also=True)
    assert labels.of("a")["Zone"] == ["R2", "R3"]
    labels.choose("a", "Finding", UNCLEAR, True)
    assert labels.of("a")["Finding"] == [UNCLEAR]
    labels.choose("a", "Finding", "Effusion", True)
    assert labels.of("a")["Finding"] == ["Effusion"]
    for label in ("R2", "R3"):
        labels.choose("a", "Zone", label, False)
    assert "Zone" not in labels.of("a") and not labels.of("b")
    for wrong in (("Zone", "R12"), ("Nothing", "R1")):
        with pytest.raises(LookupError):
            labels.choose("a", *wrong, True)


def test_another_spelling_is_no_new_label():
    labels = Labels(lung())
    assert labels.add("zone", "r 1") == ("Zone", "R1")
    assert labels.add("Zone", "unclear") == ("Zone", UNCLEAR)
    assert labels.add("Zone", " R4 ") == ("Zone", "R4")
    assert labels.groups == lung() | {"Zone": ["R1", "R2", "R3", "L1", "R4"]}


def test_two_tabs_lose_nothing(tmp_path):
    one, other = Labels(lung()), Labels(lung())
    one.remember(tmp_path)
    other.remember(tmp_path)
    one.choose("a", "Zone", "R1", True)
    other.choose("b", "Zone", "R2", True)
    other.add("Finding", "Normal")
    one.choose("a", "Zone", "R3", True)
    later = Labels({"Zone": ["L1"]})
    later.remember(tmp_path)
    assert (later.of("a"), later.of("b")) == ({"Zone": ["R3"]}, {"Zone": ["R2"]})
    # Only what a file has is taken over: R1 may have been taken out of the list since
    assert later.groups == {"Zone": ["L1", "R2", "R3"]} and not later.unsaved


def test_a_label_is_saved_at_once_also_before_the_first_decision(labelled, scans):
    labelled.label(0, "Zone", "R2")
    assert "R2" in (scans / PRIVATE_FOLDER / CHOSEN_FILE).read_text() and not labelled.labels.unsaved


# ---- the table


def test_the_table_comes_back_as_it_was_written(tmp_path):
    files = {"p_1.dcm": ("p", {"Zone": ["R1"], "Finding": ["B-lines", "Effusion"]}), "p_2.dcm": ("p", {})}
    write_labels(tmp_path, lung(), files)
    assert read_labels(tmp_path) == ({"Zone": [], "Finding": []}, files)
    write_labels(tmp_path, lung(), {"p_1.dcm": ("p", {})})  # everything was taken away again
    assert not (tmp_path / LABELS_FILE).exists() and read_labels(tmp_path) == ({}, {})


def test_labels_are_saved_beside_the_copies_and_name_nobody(labelled, scans):
    session = labelled
    for i in range(len(session.items) - 1):
        session.approve(i)
    session.label(0, "Zone", "R2")
    session.label(0, "Finding", "B-lines")
    assert session.items[0].status == APPROVED  # the picture is the same
    session.label(3, "Zone", "R1")  # not approved, so it is not written
    out = session.export().out_dir
    rows = rows_of(out)
    assert len(rows) == 3 and {row["file"] for row in rows} == {item.new_file for item in session.items[:3]}
    (mine,) = [row for row in rows if row["Zone"]]
    assert (mine["file"], mine["Zone"], mine["Finding"]) == (session.items[0].new_file, "R2", "B-lines")
    assert mine["patient"] == session.items[0].patient
    assert not find_patient_details(out)

    # The next review knows them, also of a file with another name, and what it does not change stays in the table
    assert (scans / PRIVATE_FOLDER / CHOSEN_FILE).is_file()
    session.items[0].source.rename(session.items[0].source.with_name("renamed" + session.items[0].source.suffix))
    session.stop()
    again = load_files(scans)
    again.labels = Labels(lung())
    again.remember_decisions()
    assert sorted(map(str, map(again.labels_of, range(4)))) == sorted(
        map(str, [{"Zone": ["R2"], "Finding": ["B-lines"]}, {"Zone": ["R1"]}, {}, {}])
    )
    again.stop()


def test_a_name_never_becomes_a_label(labelled):
    for text in ("Testcase", "anna", "4711-0815", "Sample"):
        with pytest.raises(DataError, match="could identify a patient"):
            labelled.new_label("Zone", text)
    with pytest.raises(DataError):
        labelled.new_label("Testcase", "R9")
    assert labelled.labels.groups == lung()


def test_other_names_of_the_patient_never_become_a_label(tmp_path):
    synthetic.write_dicom(tmp_path / "a.dcm", synthetic.gallbladder().frames, "Miller^Anna", "4711", "19500312", "F")
    ds = pydicom.dcmread(tmp_path / "a.dcm")
    ds.PatientBirthName, ds.OtherPatientNames, ds.PatientMotherBirthName = "Meyer", ["Schmidt^Anna", "Sample"], "Weber"
    inner = pydicom.Dataset()
    inner.PatientID = "AB12"
    ds.OtherPatientIDsSequence = [inner]
    ds.save_as(tmp_path / "a.dcm")
    session = load_files(tmp_path)
    session.labels = Labels(lung())
    for text in ("Meyer", "schmidt", "Sample", "Weber", "AB12"):
        with pytest.raises(DataError, match="could identify a patient"):
            session.new_label("Finding", text, sure=True)
    # The name of a doctor can also be a word such as Rest, so a person is asked
    for text in ("Jones", "Carol M"):
        with pytest.raises(MayBeAName, match="name of a file or folder, or of a person"):
            session.new_label("Finding", text)
    assert session.labels.groups == lung()
    assert session.new_label("Finding", "Jones", sure=True) == ("Finding", "Jones")


def test_a_word_from_the_path_becomes_a_label_only_if_a_person_is_sure(tmp_path):
    from test_approvals import photo, picture

    cv2.imwrite(str(photo(tmp_path / "Study" / "Smith_John" / "smith_john_R5_0.png")), picture())
    cv2.imwrite(str(photo(tmp_path / "Study" / "pneumonia" / "left_LUNG.png")), picture() // 2)
    session = load_files(tmp_path / "Study")
    session.labels = Labels(lung())
    for text in ("Smith", "Smith John", "JOHN", "Pneumonia", "Study"):
        with pytest.raises(MayBeAName) as error:
            session.new_label("Finding", text)
        assert text not in str(error.value)
    assert session.labels.groups == lung()
    session.new_label("Finding", "Pneumonia", sure=True)
    # Neither a zone in the name of a file, nor a word that names a side or an organ, nor how a patient was found
    for text in ("R5", "Left base", "Profile view", "File", "Named", "Listed"):
        session.new_label("Finding", text)
    assert session.labels.groups["Finding"][-6:] == ["R5", "Left base", "Profile view", "File", "Named", "Listed"]


def test_the_name_of_a_patient_is_not_suggested(labelled, monkeypatch):
    labelled.labels.groups["Finding"].append("Testcase")  # it was in the list before this folder was opened
    labelled.items[0]._read = ["something"]
    monkeypatch.setattr(label_reader, "labels_in", lambda read, names: [{"Testcase", "B-lines"}])
    assert labelled.suggested(0) == [("Finding", "B-lines")]


def test_labels_of_an_earlier_export_stay_and_the_summary_says_so(labelled, scans):
    labelled.approve(0)
    labelled.label(0, "Zone", "R2")
    first = labelled.export()
    assert LABELS_FILE not in str(first)
    labelled.stop()
    again = load_files(scans)
    again.remember_decisions()
    again.approve(1)
    summary = again.export()
    assert summary.out_dir == first.out_dir and [row["Zone"] for row in rows_of(first.out_dir)] == ["R2"]
    assert "labels.csv still lists the labels that 1 file received in an earlier export" in str(summary)
    again.stop()


def test_a_table_that_excel_has_saved_is_read(tmp_path):
    # With semicolons, as in many countries, and without the empty cells at the end
    rows = 'file;patient;Zone;Finding\r\np_1.dcm;p;"R1; R2";\u00d6dem\r\np_2.dcm;p;L1\r\np_3.dcm;p\r\n\r\n'
    (tmp_path / LABELS_FILE).write_bytes(rows.encode("cp1252"))
    first = {"Zone": ["R1", "R2"], "Finding": ["\u00d6dem"]}
    files = {"p_1.dcm": ("p", first), "p_2.dcm": ("p", {"Zone": ["L1"]}), "p_3.dcm": ("p", {})}
    assert read_labels(tmp_path) == ({"Zone": [], "Finding": []}, files)


@pytest.mark.parametrize("are_on", [False, True])
@pytest.mark.parametrize("change", ["semicolons", "another column", "a lost quotation mark", "it cannot be opened"])
def test_labels_of_an_earlier_export_are_never_lost(labelled, scans, change, are_on, monkeypatch):
    labelled.approve(0)
    labelled.label(0, "Zone", "R2")
    table = labelled.export().out_dir / LABELS_FILE
    labelled.stop()
    text = table.read_text(encoding="utf-8-sig")
    if change == "semicolons":
        table.write_text(text.replace(",", ";"), encoding="utf-8")
    elif change == "another column":
        table.write_text(text.replace("file,", "number,file,", 1), encoding="utf-8")
    elif change == "a lost quotation mark":
        table.write_text(text.replace("R2", '"R2'), encoding="utf-8")
    before = table.read_bytes()
    if change == "it cannot be opened":
        read, refused = Path.read_bytes, []

        def refuse_once(path):
            if path == table and not refused:
                refused.append(path)
                raise PermissionError
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", refuse_once)
    again = load_files(scans)
    if are_on:
        again.use_labels(lung())
    again.remember_decisions()
    again.approve(1)
    if are_on:
        again.label(1, "Zone", "L1")
    said = str(again.export())
    again.stop()
    if change == "semicolons":
        assert {row["Zone"] for row in rows_of(table.parent)} == ({"R2", "L1"} if are_on else {"R2"})
    else:
        assert table.read_bytes() == before and "CAUTION" in said and LABELS_FILE in said


def test_the_check_finds_what_was_written_into_the_table_by_hand(labelled):
    labelled.approve(0)
    labelled.label(0, "Zone", "R2")
    out = labelled.export().out_dir
    table = (out / LABELS_FILE).read_text(encoding="utf-8-sig")
    (out / LABELS_FILE).write_text(table.replace("R2", "DOE^JANE"), encoding="utf-8")
    assert any("labels that may identify" in str(found) for found in find_patient_details(out))
    (out / LABELS_FILE).write_text(table.replace("file,patient", "file,name", 1), encoding="utf-8")
    assert find_patient_details(out)


def test_a_copy_of_the_private_labels_is_found(labelled, scans):
    labelled.approve(0)
    labelled.label(0, "Zone", "R2")
    out = labelled.export().out_dir
    shutil.copy(scans / PRIVATE_FOLDER / CHOSEN_FILE, out / "notes.json")
    assert find_patient_details(out)


# ---- suggestions


@pytest.fixture
def typed(tmp_path):
    """A scan with R3 typed over the tissue."""
    from test_approvals import photo, picture

    screen = cv2.putText(picture(), "R3", (150, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
    cv2.imwrite(str(photo(tmp_path / "typed" / "a.png")), screen)
    return tmp_path / "typed"


def with_labels(folder, groups=ZONES, **options):
    session = load_files(folder, suggest_labels=True, **options)
    session.labels = Labels({group: [*labels] for group, labels in groups.items()})
    return session


def test_a_label_on_the_image_is_only_suggested(typed):
    session = with_labels(typed)
    assert session.suggested(0) == [("Zone", "R3")]
    assert session.labels_of(0) == {}
    session.approve(0)
    assert not (session.export().out_dir / LABELS_FILE).exists()
    session.label(0, "Zone", "R1")  # whoever has chosen something needs no suggestion any more
    assert session.suggested(0) == []


@pytest.mark.parametrize("first", [0, 1, 5, 7, 11])
def test_a_label_that_was_typed_in_the_course_of_a_video_is_suggested(first, tmp_path):
    """The search says that all of eight frames show what one of them shows, so the first can be without it."""
    frames = synthetic.heart(n_frames=16).frames.copy()
    for frame in frames[first:]:
        cv2.putText(frame, "R3", (60, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    (tmp_path / "scans").mkdir()
    synthetic.write_dicom(tmp_path / "scans" / "a.dcm", frames, "TESTCASE", "1", "19030201", "F")
    assert ("Zone", "R3") in with_labels(tmp_path / "scans").suggested(0)


@pytest.mark.parametrize("place", ["left", "right", "below"])
def test_a_label_outside_the_scan_area_is_suggested(place, tmp_path):
    """Most sonographers type it there, because it covers no tissue."""
    screen = np.ascontiguousarray(synthetic.gallbladder().frames[0]).copy()
    at = {"left": (60, 440), "right": (850, 320), "below": (60, 700)}[place]
    cv2.putText(screen, "L1", at, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    (tmp_path / "scans").mkdir()
    cv2.imwrite(str(tmp_path / "scans" / "a.png"), screen)
    session = with_labels(tmp_path / "scans")
    item, x, y = session.items[0], at[0] + 10, at[1] - 8
    assert not item.keep[y, x]  # it is outside
    assert "L1" in [each.label for each in session.suggested(0)]


def test_an_approval_accepts_only_what_was_both_shown_and_suggested(typed):
    session = with_labels(typed)
    session.accept(0, [("Zone", "R1"), ("Finding", "R3")])  # neither is suggested
    assert session.labels_of(0) == {}
    session.accept(0, [("Zone", "R3")])
    assert session.labels_of(0) == {"Zone": ["R3"]}

    session = with_labels(typed)
    session.label(0, "Zone", "R1")
    session.accept(0, [("Zone", "R3")])  # what a person chose stays
    assert session.labels_of(0) == {"Zone": ["R1"]}


def test_a_suggestion_that_was_taken_away_does_not_come_back(typed):
    session = with_labels(typed)
    session.remember_decisions()
    session.label(0, "Zone", "R3", on=False)
    assert session.suggested(0) == [] and session.labels_of(0) == {}
    session = with_labels(typed)  # the folder is opened again
    assert session.suggested(0)
    session.remember_decisions()
    assert session.suggested(0) == []
    session.use_labels({"Zone": ["R3"], "Side": ["Left"]})  # also with another list
    assert session.suggested(0) == []
    session.label(0, "Zone", "R3")
    assert session.labels_of(0) == {"Zone": ["R3"]}


def test_a_second_finding_is_still_suggested_but_no_second_zone(typed):
    session = with_labels(typed, {"Zone": ["R1"], "Finding": ["R3", "Effusion"]})
    session.label(0, "Finding", "Effusion")
    assert session.suggested(0) == [("Finding", "R3")]  # what is on the image is not forgotten because of the other one
    session.label(0, "Finding", UNCLEAR)
    assert session.suggested(0) == []


def test_a_refused_approval_gives_no_labels(typed):
    shutil.copy(typed / "a.png", typed / "b.png")
    session = with_labels(typed)
    with Server(CleanPage(session)) as server:
        browser = Browser(server)
        seen = browser.get("facts/0")
        shown = {"corners": seen["corners"], "stays": [], "labels": [["Zone", "R3"]]}
        session.items[0].search = FAILED  # it cannot be approved now
        sent = json.dumps(shown).encode(), {"Content-Type": "application/json"}
        status, *_ = browser.raw("POST", browser.path + "approve/0", *sent)
        assert status >= 400 and session.labels_of(0) == {} and session.items[0].status != APPROVED
        session.items[0].search = SEARCHED
        browser.send("approve/0", **shown)
        assert session.labels_of(0) == {"Zone": ["R3"]} and session.items[0].status == APPROVED


def test_a_label_with_the_name_of_a_patient_who_came_later_is_not_saved(scans, tmp_path, monkeypatch):
    session = load_files(scans)
    session.labels = Labels({"Finding": ["Effusion"]})
    monkeypatch.setattr(session, "_people", tuple)  # the file of this patient is not open yet
    group, label = session.new_label("Finding", "Testcase", sure=True)
    session.label(0, group, label)
    monkeypatch.undo()
    session.approve(0)
    with pytest.raises(DataError, match="A label of file 1 could identify a patient") as error:
        session.export(tmp_path / "new")
    assert "Testcase" not in str(error.value) and not list(tmp_path.rglob(LABELS_FILE))
    session.label(0, group, label, on=False)
    session.export(tmp_path / "new")


def test_only_labels_of_the_list_are_suggested(typed):
    assert with_labels(typed, {"Zone": ["R1", "R2", "L3"]}).suggested(0) == []


@pytest.mark.parametrize("options", [{"remove_text": False}, {"suggest_labels": False}])
def test_nothing_is_read_unless_it_is_wanted(options, typed, monkeypatch):
    monkeypatch.setattr(label_reader, "read", lambda crops: pytest.fail("It was read"))
    session = load_files(typed, **{"suggest_labels": True, **options})
    session.labels = Labels(lung())
    assert session.suggested(0) == []


def test_labels_are_off_until_somebody_wants_them(scans, tmp_path, monkeypatch):
    """The third network does not run, and nothing about labels is saved."""
    monkeypatch.setattr(label_reader, "read", lambda crops: pytest.fail("It was read"))
    page = StartPage(tmp_path)
    with Server(page) as here:
        browser = Browser(here)
        state = browser.get("state")
        assert not state["labelling"] and not state["suggest"]
        browser.send("clean", folder=str(scans))
        browser.load()
        when(lambda: browser.get("state")["complete"])
        assert browser.get("state")["groups"] is None
        session = page._review[0].session
        session.approve(0)
        session.export(tmp_path / "new")
    assert not list(tmp_path.rglob(LABELS_FILE)) and not list(tmp_path.rglob(CHOSEN_FILE))
    assert not label_lists.settings_file().exists()


def test_everything_else_works_without_the_network(typed, tmp_path, monkeypatch):
    """Whoever does not want it can delete the file. A person can still choose labels."""
    monkeypatch.setattr(label_reader, "MODEL", tmp_path / "deleted.onnx")
    assert not StartPage(tmp_path).state()["can_suggest"]
    session = with_labels(typed)
    assert session.items[0].text and session.items[0].search == "searched" and session.suggested(0) == []
    session.label(0, "Zone", "R1")
    assert session.labels_of(0)["Zone"] == ["R1"]


@pytest.mark.parametrize("error", [cv2.error("broken"), TypeError("broken"), MemoryError()])
def test_a_reader_that_fails_does_not_stop_the_removal_of_text(error, typed, monkeypatch):
    def broken(crops):
        raise error

    monkeypatch.setattr(label_reader, "read", broken)
    session = with_labels(typed)
    assert session.items[0].text and session.items[0].search == "searched" and session.suggested(0) == []
    session.approve(0)


def test_what_was_found_before_is_read_again_for_labels(typed):
    first = load_files(typed)
    first.approve(0)
    first.export()
    first.stop()
    assert [each.label for each in with_labels(typed).suggested(0)] == ["R3"]


# ---- the page


@pytest.fixture
def page(labelled):
    with Server(CleanPage(labelled)) as server:
        yield Browser(server), labelled


def test_the_page_gives_labels(page):
    browser, session = page
    assert [group["name"] for group in browser.get("state")["groups"]] == [*ZONES]
    answer = browser.send("label/0", group="Zone", label="R2", on=True)
    assert answer["labels"] == {"Zone": ["R2"]}
    answer = browser.send("new_label/0", group="Zone", label="R7")
    assert answer["labels"] == {"Zone": ["R7"]} and "R7" in answer["groups"][0]["labels"]
    assert "could identify" in browser.send("new_label/0", group="Zone", label="Testcase")["error"]
    for label in ("R12", ["R1"], None):  # not in the list, or no text
        sent = json.dumps({"group": "Zone", "label": label, "on": True}).encode(), {"Content-Type": "application/json"}
        assert browser.raw("POST", browser.path + "label/0", *sent)[0] == 404
    session.approve(0)
    session.approve(1)
    said = browser.get("before_saving")["labels"]
    assert said["files"] == 1 and said["used"] == [{"group": "Zone", "labels": [["R7", 1]]}]


def test_without_labels_nothing_is_said_about_them(raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    with Server(CleanPage(session)) as server:
        browser = Browser(server)
        assert browser.get("state")["groups"] is None and browser.get("before_saving")["labels"] is None
        sent = json.dumps({"group": "Zone", "label": "R1", "on": True}).encode(), {"Content-Type": "application/json"}
        assert browser.raw("POST", browser.path + "label/0", *sent)[0] == 404


def test_the_list_of_the_front_page_is_that_of_the_review(scans, tmp_path):
    with Server(StartPage(tmp_path)) as here:
        browser = Browser(here)
        state = browser.get("state")
        assert not state["labelling"] and not state["suggest"] and state["list"] == OWN
        assert "no labels" in browser.send("import_list", name="mine", text="\n")["error"]
        assert browser.send("import_list", name="mine", text="category,label\nZone,R1\n")["list"] == "mine"
        browser.send("clean", folder=str(scans), labels="mine", suggest=True)
        browser.load()
        when(lambda: browser.get("state")["complete"])
        assert browser.get("state")["groups"] == [{"name": "Zone", "labels": ["R1", UNCLEAR], "one": True}]
        browser.send("new_label/0", group="Zone", label="R2")
        browser.send("leave")
        browser.load()
        state = browser.get("state")
        assert (state["list"], state["labelling"], state["suggest"]) == ("mine", True, True)
        # The label of the review is in the list, and one that is taken out here is gone there
        assert state["lists"][-1]["groups"] == [{"name": "Zone", "labels": ["R1", "R2"]}]
        browser.send("change_list", name="mine", groups=[{"name": "Zone", "labels": ["R2", "r 3"]}])
        browser.send("clean", folder=str(scans), labels="mine", suggest=True, may_resume=True)
        browser.load()
        assert browser.get("state")["groups"] == [{"name": "Zone", "labels": ["R2", "R3", UNCLEAR], "one": True}]
        browser.send("leave")
        browser.load()
        browser.send("clean", folder=str(scans))  # and without labels the next time
        browser.load()
        assert browser.get("state")["groups"] is None


# ---- the header of a new file, before it is saved


@pytest.mark.parametrize("keep", PRESETS)
def test_the_inspected_header_is_the_one_that_is_saved(keep, scans):
    session = load_files(scans)
    page = CleanPage(session, options=PRESETS[keep])
    before = {}
    for i, item in enumerate(session.items):
        session.approve(i)
        if item.kind == "DICOM":
            before[i] = {row["name"]: row for row in page.metadata(i)["rows"]}
    out = Path(page.save()["folder"])
    assert before
    for i, rows in before.items():
        saved = pydicom.dcmread(out / session.items[i].new_file)
        after = {row["name"]: row for row in inspection.compared(pydicom.dcmread(session.items[i].source), saved)}
        differs = {name for name in rows | after if rows.get(name) != after.get(name)}
        # What only the pixels decide
        assert differs <= {"PixelData", "LossyImageCompressionRatio", "DerivationDescription"}
        kinds = {row["what"] for row in rows.values()}
        assert {"replaced", "removed", "format"} <= kinds <= {"kept", "replaced", "added", "removed", "format"}


def test_the_inspected_header_knows_the_other_files_of_the_patient(scans, monkeypatch):
    session = load_files(scans)
    page = CleanPage(session)
    one, other = [i for i, item in enumerate(session.items) if item.kind == "DICOM"][:2]
    same = session.items[one]._patient, session.items[one]._person
    session.items[other]._patient, session.items[other]._person = same

    def says_that_no_text_stays():
        return "113101" in str(page.metadata(one)["rows"])

    assert says_that_no_text_stays()
    session.approve(other)
    monkeypatch.setattr(type(session.items[0]), "text_may_stay", property(lambda item: item is session.items[other]))
    assert not says_that_no_text_stays()


def test_original_values_come_only_on_request(scans):
    session = load_files(scans)
    with Server(CleanPage(session)) as server:
        browser = Browser(server)
        i = next(i for i, item in enumerate(session.items) if item.kind == "DICOM")
        name = str(pydicom.dcmread(session.items[i].source).PatientName)
        rows = browser.get(f"metadata/{i}")["rows"]
        assert name not in json.dumps(rows)
        assert all(not row["new"] for row in rows if row["what"] == "removed")
        assert browser.get(f"originals/{i}")["PatientName"] == name
        other = next(i for i, item in enumerate(session.items) if item.kind != "DICOM")
        assert browser.get(f"metadata/{other}")["rows"] == [] and browser.get(f"originals/{other}") == {}
