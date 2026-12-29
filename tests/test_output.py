"""What the front page settles about the output: which parts of the pictures are removed, and what the folders are
called."""

import errno
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest

from test_app import when
from test_approvals import named  # noqa: F401 - a fixture
from test_background import finished
from test_cleaning import approved, dicom, files_in, photo, picture, touch
from ultrasound_deidentification import clean_copies, find_area, privacy_check, text_search
from ultrasound_deidentification._slicer.image_area import rectangle_corners
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.clean_copies import usual_folder
from ultrasound_deidentification.deidentify import (
    APPROVED,
    NO_TEXT_NETWORK,
    POINTED,
    TO_REVIEW,
    WHOLE,
    load_files,
    load_in_background,
)
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import FAILED, OFF, SEARCHED, TEXT_STAYS
from ultrasound_deidentification.originals import FileProblem
from ultrasound_deidentification.output_folders import (
    FOLDERS_FILE,
    MARK,
    ONE_FOLDER,
    ORIGINAL,
    RENAMED,
    SHOWN,
    new_folders,
    number_folders,
    rows_to_show,
    with_earlier,
)
from ultrasound_deidentification.privacy_check import NOT_PROOF, NOT_SEARCHED, find_patient_details
from ultrasound_deidentification.search import FOUND_FILE
from ultrasound_deidentification.session import DECISIONS_FILE
from ultrasound_deidentification.tables import read_rows
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

NAMES = ("Smith_John", "MRN_0000000", "Garcia_Ana")


@pytest.fixture
def scans(tmp_path) -> Path:
    """Folders named after patients, inside folders for classes."""
    for k, folder in enumerate(
        ("disease/Smith_John", "disease/MRN_0000000", "healthy/Smith_John", "healthy/Garcia_Ana")
    ):
        photo(tmp_path / "scans" / folder / "Smith_scan.png", k)
    return tmp_path / "scans"


def pictures(folder: Path) -> list[Path]:
    return sorted(Path(name) for name in files_in(folder) if name.endswith((".png", ".dcm")))


# ---- folders


def test_folders_stay_inside_folders_and_get_new_names(scans):
    done = approved(scans).export()
    folders = sorted(path.parent.as_posix() for path in pictures(done.out_dir))
    assert folders == [f"folder_0{k}/folder_0{k}_0{n}" for k in (1, 2) for n in (1, 2)]
    said = f"{files_in(done.out_dir)} {(done.out_dir / 'patients.csv').read_text()} {done}"
    assert not any(word in said for word in (*NAMES, "disease", "healthy"))
    assert not find_patient_details(done.out_dir)
    # The private table tells which is which, in the order of the new names
    _, rows = read_rows(scans / PRIVATE_FOLDER / FOLDERS_FILE)
    assert [row["new_folder"] for row in rows] == sorted(row["new_folder"] for row in rows) and len(rows) == 6
    new = {row["original_folder"]: row["new_folder"] for row in rows}
    assert {Path(folder).parent.as_posix() for folder in folders} == {new["disease"], new["healthy"]}
    assert new["disease/Smith_John"].startswith(new["disease"] + "/")


def test_folders_keep_their_new_names_when_others_come(scans):
    first = pictures(approved(scans).export().out_dir)
    photo(scans / "disease" / "Aaron_New" / "a.png", 9)
    again = pictures(approved(scans).export().out_dir)
    assert {*first} < {*again}
    (new,) = {*again} - {*first}
    assert new.parent.name.endswith("_03")


def test_a_harmless_name_can_stay(scans):
    done = approved(scans, keep_folders=["healthy"]).export()
    folders = {path.parent.as_posix() for path in pictures(done.out_dir)}
    assert {"healthy/healthy_01", "healthy/healthy_02"} < folders and len(folders) == 4
    assert not find_patient_details(done.out_dir)


def test_original_names_go_only_into_a_folder_that_says_so(scans, tmp_path):
    photo(scans / "same.png", 7)
    cv2.imwrite(str(scans / "same.jpg"), picture(8))
    session = approved(scans)
    with pytest.raises(DataError, match=MARK):
        session.export(tmp_path / "results", folders=ORIGINAL)
    assert not (tmp_path / "results").exists()
    done = session.export(folders=ORIGINAL)
    assert done.out_dir == tmp_path / f"clean_files_{MARK}"
    names = {path.as_posix() for path in pictures(done.out_dir)}
    assert "healthy/Garcia_Ana/Smith_scan.png" in names and len(names) == 6
    assert "same.png" not in names  # two copies would have it
    said = str(done)
    assert "not de-identified" in said and "2 files received a new name" in said
    assert not any(word in said for word in NAMES)
    assert find_patient_details(done.out_dir)  # the check still says what is in there

    # Later copies with new names never go there, and the other way round
    clean = session.export().out_dir
    assert clean == tmp_path / "clean_files" and len(pictures(done.out_dir)) == 6
    assert usual_folder(scans) == clean and usual_folder(scans, folders=ORIGINAL) == done.out_dir


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such names")
def test_original_names_are_usable_on_every_system_and_in_a_table(tmp_path):
    names = {
        "=SUM(1)/=1+1.png": "SUM(1)/1+1.png",
        "@home/-3.png": "home/3.png",
        "CON/nul.a.png": "_CON/_nul.a.png",
        "com1 .png": "_com1.png",
        "console.png": "console.png",
        "ends. /in a dot..png": "ends/in a dot.png",
        'a<b>c:d"e|f/g?h*i\\j\nk.png': "a_b_c_d_e_f/g_h_i_j_k.png",
        "==/x.png": "_/x.png",
        "-.not_hidden/ .nor this.png": "not_hidden/nor this.png",
        "Bjo\u0308rn 1.2.png": "Bjo\u0308rn 1.2.png",
    }
    for seed, name in enumerate(names):
        photo(tmp_path / "scans" / name, seed)
    done = approved(tmp_path / "scans").export(folders=ORIGINAL)
    assert {path.as_posix() for path in pictures(done.out_dir)} == {*names.values()}
    listed = {row["file"] for row in read_rows(done.out_dir / "patients.csv")[1]}
    assert listed == {*names.values()} and not any(name.startswith(tuple("=+-@")) for name in listed)


@pytest.mark.parametrize(
    "one, other",
    [("Bjo\u0308rn", "Bj\u00f6rn"), ("SMITH", "smith"), ("\u03bf\u03c3", "\u03bf\u03c2"), ("a?", "a*"), ("-a", "a")],
)
@pytest.mark.parametrize("where", ["{}.png", "{}/scan.png"])
def test_two_names_that_a_system_takes_for_one_never_meet(where, one, other, tmp_path):
    try:
        for seed, name in enumerate((one, other)):
            photo(tmp_path / "scans" / where.format(name), seed)
    except OSError:
        pytest.skip("this system does not know such names")
    session = approved(tmp_path / "scans")
    if len(session.items) < 2:
        pytest.skip("this system takes them for one already")
    done = session.export(folders=ORIGINAL)
    names = [path.name for path in pictures(done.out_dir)]
    assert len(names) == 2 and all(name.startswith("unknown") for name in names)
    assert "2 files received a new name" in str(done)


def test_a_copy_never_gets_the_name_of_a_folder_beside_it(tmp_path):
    folder = tmp_path / "scans"
    for seed, name in enumerate(("a.png/frame.png", "a.jpg", "B.DCM/frame.png", "b")):
        (dicom if name == "b" else photo)(folder / name, seed)
    cv2.imwrite(str(folder / "a.jpg"), cv2.imread(str(folder / "a.jpg")))  # as its name says
    done = approved(folder).export(folders=ORIGINAL)
    names = [path.as_posix() for path in pictures(done.out_dir)]
    assert done.exported == 4 and {"a.png/frame.png", "B.DCM/frame.png"} <= {*names}
    assert sum(name.startswith(("unknown", "patient")) for name in names) == 2 and "2 files received" in str(done)


@pytest.mark.skipif(os.name == "nt", reason="the path would be too long there")
def test_a_name_that_leaves_no_room_for_an_ending_is_shortened(tmp_path):
    folder, long = tmp_path / "scans", "a" * 254
    for seed, name in enumerate((f"{long}1", f"{long}2", "b" * 255, "\u00fc" * 127)):
        dicom(folder / name, seed)
    done = approved(folder).export(folders=ORIGINAL)
    names = [path.name for path in pictures(done.out_dir)]
    assert done.exported == len(names) == 4 and {"b" * 240 + ".dcm", "\u00fc" * 120 + ".dcm"} <= {*names}
    assert sum(name.startswith("patient") for name in names) == 2  # the two that would have the same one
    rows = read_rows(done.key_file)[1]
    assert {row["new_file"] for row in rows} == {*names}


@pytest.mark.parametrize("again", [False, True])
def test_no_table_speaks_of_a_new_copy_that_could_not_be_moved(again, scans, monkeypatch):
    session = approved(scans)
    if again:
        session.export()
    out = usual_folder(scans)
    out.mkdir(exist_ok=True)
    before = {path: (out / path).read_bytes() for path in pictures(out)}
    really_move, moved = clean_copies.move, []

    def move(path, new):
        if path.parent.name.startswith(".") and not path.name.startswith("earlier"):
            moved.append(path)
            if len(moved) == 3:
                raise PermissionError
        really_move(path, new)

    monkeypatch.setattr(clean_copies, "move", move)
    with pytest.raises(DataError, match="no new file was written"):
        session.export(out, folders=ONE_FOLDER)
    monkeypatch.undo()
    assert {path: (out / path).read_bytes() for path in pictures(out)} == before
    assert not list(out.glob(".*")) and (again or not any(path.is_dir() for path in out.iterdir()))
    rows = read_rows(scans / PRIVATE_FOLDER / "PRIVATE_who_is_who.csv")[1]
    assert {row["new_file"] for row in rows if row["state"] == "written"} == {path.as_posix() for path in before}
    assert session.export(out, folders=ONE_FOLDER).exported == len(pictures(out)) == 4


def test_no_empty_folder_with_a_name_stays(scans, tmp_path):
    out = tmp_path / f"results_{MARK}"
    session = approved(scans)
    session.export(out, folders=ORIGINAL)
    session.export(out)
    assert not any(path.name in (*NAMES, "disease", "healthy") for path in out.rglob("*"))
    session.export(out, folders=ONE_FOLDER)
    assert len(pictures(out)) == 4 and not any(path.is_dir() for path in out.iterdir())


def test_numbers_stay_and_never_look_like_a_year():
    before = {"a": 2, "a/x": 1}
    numbers = number_folders(["a/x/deep", "a/y", "b", ""], before)
    assert numbers == {"a": 2, "a/x": 1, "a/x/deep": 1, "a/y": 2, "b": 1}
    many = number_folders((f"p{n}" for n in range(1950)), {})
    assert len({*many.values()}) == 1950 and not any(1900 <= n < 2100 for n in many.values())


def test_a_kept_name_never_meets_a_new_one():
    folders = ["left/left_01", *(f"left/Name{n}" for n in "abc")]
    new = new_folders(number_folders(folders, {}), {"left": "left", "left_01": "left_01"})
    assert len({*new.values()}) == len(new)


def test_two_folders_never_become_one():
    # Beside each other on Linux, and one folder for Windows
    new = new_folders(number_folders(["Healthy", "healthy"], {}), {"healthy": "healthy"})
    assert "healthy" in new.values() and len({*new.values()}) == 3
    # A folder that comes later has the name that another one got
    before = {"view": 1, "view/x": 1}
    numbers = before | number_folders(["view/view_01"], before)
    new = new_folders(numbers, {"view": "view", "view_01": "view_01"})
    assert new["view/x"] == "view/view_01" != new["view/view_01"]
    # Another session has given the same number meanwhile
    assert with_earlier({"a": 1, "b": 2, "c": 3}, {"a": 2, "c": 1}) == {"a": 2, "c": 1}


def test_there_is_a_number_for_every_folder():
    assert len({*number_folders(map(str, range(12_000)), {}).values()}) == 12_000


@pytest.mark.parametrize("trouble", ["the disk is full", "one file cannot be read", "the table is open in Excel"])
def test_another_layout_costs_no_copy(trouble, scans, monkeypatch):
    session = approved(scans)
    out = session.export().out_dir
    before, really_write = {*pictures(out)}, clean_copies._write

    def write(item, *others):
        if trouble == "the disk is full":
            raise OSError(errno.ENOSPC, "no space")
        if trouble == "one file cannot be read" and item is session.items[0]:
            raise FileProblem("it cannot be read")
        return really_write(item, *others)

    def is_open(*_):
        raise DataError("If it is open, close the table")

    monkeypatch.setattr(clean_copies, "_write", write)
    if trouble == "the table is open in Excel":
        monkeypatch.setattr(clean_copies, "write_folders", is_open)
        session.kept_folders = {"healthy": "healthy"}
        with pytest.raises(DataError, match="close the table"):
            session.export()
    elif trouble == "the disk is full":
        with pytest.raises(DataError, match="disk is full"):
            session.export(folders=ONE_FOLDER)
    else:
        done = session.export(folders=ONE_FOLDER)
        assert "1 de-identified file of an earlier export was retained" in str(done)
        after = {*pictures(out)}
        assert len(after) == 4 and len(after & before) == 1
        monkeypatch.undo()
        session.export(folders=ONE_FOLDER)
        assert len(pictures(out)) == 4 and not {*pictures(out)} & before
        return
    assert {*pictures(out)} == before


@pytest.mark.parametrize("trouble", ["a copy is open in another program", "the table is open in Excel"])
@pytest.mark.parametrize("folders", [RENAMED, ONE_FOLDER])
def test_trouble_after_the_new_copies_are_written_costs_no_earlier_one(folders, trouble, scans, monkeypatch):
    session = approved(scans)
    out = session.export().out_dir
    before = {path: (out / path).read_bytes() for path in pictures(out)}
    touch(session)
    really_replace, really_unlink, really_write_table = os.replace, os.unlink, clean_copies.write_table
    opened, tables = out / sorted(session.items, key=lambda item: item.new_file)[2].new_file, []

    def not_if_open(really):  # as on Windows
        def change(path, *others, **options):
            if Path(path) == opened:
                raise PermissionError
            return really(path, *others, **options)

        return change

    def write_table(*args):
        tables.append(args)
        if len(tables) == 3:
            raise DataError("If it is open, close the table")
        really_write_table(*args)

    if trouble.startswith("a copy"):
        monkeypatch.setattr(os, "replace", not_if_open(really_replace))
        monkeypatch.setattr(os, "unlink", not_if_open(really_unlink))
    else:
        monkeypatch.setattr(clean_copies, "write_table", write_table)
    with pytest.raises(DataError, match="is open"):
        session.export(folders=folders)
    monkeypatch.undo()
    assert {path: (out / path).read_bytes() for path in pictures(out)} == before
    assert not list(out.glob(".*"))
    assert session.export(folders=folders).exported == len(pictures(out)) == 4


def test_the_table_of_the_page_is_short_but_offers_every_harmless_name():
    folders = [f"train/P{n:03d}x" for n in range(50)] + [f"train/{name}" for name in ("left", "right")] + ["test/left"]
    rows = rows_to_show(number_folders(folders, {}), set())
    assert {row["name"] for row in rows if row.get("may_stay")} == {"left", "right", "test"} | (
        {"train"} & {row["name"] for row in rows if row.get("may_stay")}
    )
    assert sum(row.get("more", 1) for row in rows) == 55 and len(rows) <= SHOWN + 6
    numbers = [row["number"] for row in rows if row["level"] == 0]
    assert numbers == [1, 2]


def test_a_changed_table_of_folders_is_refused(scans):
    session = approved(scans)
    done = session.export()
    path = scans / PRIVATE_FOLDER / FOLDERS_FILE
    path.write_text(path.read_text().replace(",1", ",one"))
    before = files_in(done.out_dir)
    with pytest.raises(DataError, match="was modified"):
        session.export()
    assert files_in(done.out_dir) >= {name for name in before if name.endswith(".png")}


def test_a_copy_of_the_table_of_folders_is_found(scans, tmp_path):
    approved(scans).export()
    (tmp_path / "shared").mkdir()
    shutil.copy(scans / PRIVATE_FOLDER / FOLDERS_FILE, tmp_path / "shared" / "folders.csv")
    assert "PRIVATE TABLE OF FOLDERS" in str(find_patient_details(tmp_path / "shared"))


@pytest.mark.parametrize("name", ["folder_03_01", "folder_1950", "folder_01_0000000", "Smith_01"])
def test_only_names_of_this_tool_pass_the_check(name, tmp_path):
    photo(tmp_path / "x" / "folder_01" / name / "image_1.png")
    assert "folder names" in str(find_patient_details(tmp_path / "x"))


# ---- what is removed from the picture


def test_something_has_to_be_removed(scans):
    with pytest.raises(DataError, match="at least one"):
        load_files(scans, remove_outside=False, remove_text=False)


def test_the_area_around_the_scan_can_stay(named):  # noqa: F811
    session = load_files(named, remove_outside=False)
    (item,) = session.items
    assert item.area_shape == WHOLE and item.text_inside() and not item.text_that_stays()
    assert 0 < (~item.keep).sum() < item.keep.size / 4  # only the text is black
    session.set_shape(0, POINTED)  # the scan was found all the same
    assert item.area_shape == POINTED and item.keep.mean() < 0.8
    session.approve(0)
    assert "area around the scan was not removed" in str(session.export())


@pytest.fixture
def searches(monkeypatch) -> list:
    """Gets an entry for every picture that the network for text sees."""
    seen, really = [], text_search._score
    monkeypatch.setattr(text_search, "_score", lambda *asked: seen.append(1) or really(*asked))
    return seen


@pytest.mark.parametrize("region", ["by the network", "by the rules"])
def test_text_that_stays_is_not_searched_for(region, raw_scans, tmp_path, searches, monkeypatch):
    """The network for text ran on all frames of all files, although nobody wanted text to be removed."""
    folder = shutil.copytree(raw_scans, tmp_path / "scans")
    if region == "by the rules":  # they ask where there is text
        monkeypatch.setattr(find_area, "by_network", lambda _: None)
    session = load_in_background(folder, remove_text=False)
    session.remember_decisions()
    page = CleanPage(session)
    for i, item in enumerate(finished(session).items):
        seen = page.open(i)
        assert (seen["search"], seen["text"]) == (OFF, []) and TEXT_STAYS in seen["warnings"]
        if item.undecided:
            session.keep_whole_image(i)
        assert (item.keep == item.area).all()
        session.approve(i)
    assert not searches
    load_files(folder, remove_text=False)
    assert not searches
    summary = str(session.export())
    assert "text was not removed" in summary and "not searched for" in summary
    load_files(folder)
    assert searches  # the same count sees the search where there is one


@pytest.mark.parametrize("remove_text", [False, True])
def test_the_check_of_the_copies_does_not_search_for_text_that_stays(remove_text, named, searches):  # noqa: F811
    session = load_files(named, remove_text=remove_text)
    session.approve(0)
    searches.clear()
    page = CleanPage(session)
    page.save()
    when(lambda: page.last_search.state()["over"])
    said = page.last_search.state()["found"]
    assert bool(searches) == remove_text and (NOT_SEARCHED in said) != remove_text and NOT_PROOF in said
    folder = page.last_search.folder
    (folder / "Testcase_Anna.txt").write_text("a name")  # everything else is still searched
    assert find_patient_details(folder, search_text=False)


def test_the_check_searches_no_image_twice_and_every_new_one(named, monkeypatch):  # noqa: F811
    """Who corrects one of 20,000 files and saves again would wait 11 minutes more for the search of all others."""
    seen, really = [], privacy_check.text_in_frames
    monkeypatch.setattr(privacy_check, "text_in_frames", lambda frames: seen.append(len(frames)) or really(frames))
    session = approved(named)
    page = CleanPage(session)

    def after_saving():
        seen.clear()
        page.save()
        when(lambda: page.last_search.state()["over"])
        return len(seen)

    assert after_saving() == len(session.items) and after_saving() == 0
    session.set_corners(0, rectangle_corners(20, 20, 90, 90))
    session.approve(0)
    assert after_saving() == 1
    folder = page.last_search.folder
    (copy,) = (path for path in folder.rglob("*.png") if path.name == session.items[0].new_file)
    screen = cv2.putText(np.zeros((200, 400), np.uint8), "DOE JANE", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 230, 2)
    cv2.imwrite(str(copy), screen)  # another content under the same name
    assert "burned-in text" in str(find_patient_details(folder, searched=page._checked.searched))
    assert "burned-in text" in str(
        find_patient_details(folder, searched=page._checked.searched)
    )  # and it is remembered


def test_a_screen_that_was_not_searched_is_not_proposed_as_a_whole(named, monkeypatch):  # noqa: F811
    monkeypatch.setattr(find_area, "by_network", lambda _: None)
    monkeypatch.setattr(find_area, "by_both", lambda *_: (None, True))
    assert load_files(named, remove_text=False).items[0].undecided
    assert not load_files(named).items[0].undecided


def test_a_file_that_was_not_searched_does_not_pass_for_one_without_text(named, searches):  # noqa: F811
    first = load_files(named, remove_text=False)
    first.remember_decisions()
    first.approve(0)
    saved = named / PRIVATE_FOLDER / FOUND_FILE
    ((found),) = json.loads(saved.read_text())["found"].values()
    assert found["text"] is None and found["area"] and not searches
    second = load_files(named)
    second.remember_decisions()
    (item,) = second.items
    assert searches and item.search == SEARCHED and item.text_inside() and item.status == TO_REVIEW
    assert not item.keep[item.black_text()].any()
    # What was found is saved, and outlasts a session without a search
    searches.clear()
    load_files(named, remove_text=False).remember_decisions()
    assert load_files(named).items[0].text == item.text and not searches


def test_a_missing_network_for_text_stops_only_those_who_need_it(named, monkeypatch):  # noqa: F811
    monkeypatch.setattr(text_search, "MODEL", named / "missing.onnx")
    session = load_files(named, remove_text=False)
    assert NO_TEXT_NETWORK not in session.notes
    session.approve(0)
    session = load_files(named)
    assert session.items[0].search == FAILED and NO_TEXT_NETWORK in session.notes
    with pytest.raises(DataError, match="Text detection failed"):
        session.approve(0)


@pytest.mark.parametrize("setting", ["remove_text", "remove_outside"])
def test_a_copy_with_more_in_it_does_not_claim_to_be_free_of_names(setting, tmp_path):
    dicom(tmp_path / "scans" / "a.dcm")
    for changes in ({}, {setting: False}):
        done = approved(tmp_path / "scans", **changes).export()
        ((path),) = pictures(done.out_dir)
        copy = pydicom.dcmread(done.out_dir / path)
        codes = {code.CodeValue for code in copy.DeidentificationMethodCodeSequence}
        assert ("BurnedInAnnotation" in copy) == ("113101" in codes) == (not changes)


def test_a_decision_counts_only_under_the_setting_it_was_made_with(named):  # noqa: F811
    def session(**changes):
        opened = load_files(named, **changes)
        opened.remember_decisions()
        return opened

    first = session()
    first.approve(0)
    assert session().items[0].status == APPROVED
    second = session(remove_text=False)
    assert second.items[0].status == TO_REVIEW
    second.approve(0)
    assert session(remove_text=False).items[0].status == APPROVED
    third = session()  # the first approval, with what was seen then
    assert third.items[0].status == APPROVED and third.items[0].text_inside() and not third.items[0].text_that_stays()
    fourth = session(remove_outside=False)
    assert fourth.items[0].status == TO_REVIEW and fourth.items[0].area_shape == WHOLE


def test_an_approval_with_a_text_that_was_removed_ends_without_the_search(named):  # noqa: F811
    """An earlier version searched under this setting, too, and a person could remove a text."""
    searched = load_files(named)
    searched.remember_decisions()
    searched.approve(0)
    path = named / PRIVATE_FOLDER / DECISIONS_FILE
    saved = json.loads(path.read_text())
    for decision in saved.values():
        decision["keeps"] = [False, True]
    path.write_text(json.dumps(saved))
    later = load_files(named, remove_text=False)
    later.remember_decisions()
    assert later.items[0].status == TO_REVIEW  # more would stay than was seen
