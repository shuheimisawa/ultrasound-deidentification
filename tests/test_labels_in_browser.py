"""Labels, the header of the new file, and the result beside the original, in a real browser."""

import csv
import shutil

import cv2
import numpy as np
import pydicom
import pytest

from in_browser import SCALE, expect, on_file, on_screen, one_by_one, open_file, until
from test_approvals import photo, picture
from ultrasound_deidentification.app import folder_window
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.deidentify import APPROVED, TO_REVIEW, WHOLE, load_files
from ultrasound_deidentification.labels import LABELS_FILE, STARTERS, Labels

# How bright a place of a canvas is on the screen, 0 to 255
BRIGHT = """([stage, x, y]) => {
  const canvas = document.querySelector(stage), box = canvas.getBoundingClientRect();
  const copy = document.createElement("canvas");
  [copy.width, copy.height] = [3, 3];
  const at = copy.getContext("2d");
  at.drawImage(canvas, (x - box.left) * devicePixelRatio - 1, (y - box.top) * devicePixelRatio - 1, 3, 3, 0, 0, 3, 3);
  return Math.max(...at.getImageData(0, 0, 3, 3).data.filter((_, k) => k % 4 < 3));
}"""

# How many yellow pixels a canvas has: only the original has the outline of the area that is kept
YELLOW = """name => {
  const canvas = document.querySelector(name);
  const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
  let n = 0;
  for (let k = 0; k < data.length; k += 4) n += data[k] > 180 && data[k + 1] > 140 && data[k + 2] < 110;
  return n;
}"""


@pytest.fixture
def folder(raw_scans, tmp_path):
    return shutil.copytree(raw_scans, tmp_path / "scans")


@pytest.fixture
def labelled(folder):
    session = load_files(folder)
    session.labels = Labels({"Zone": ["R1", "R2", "R3", "L1"], "Finding": ["B-lines", "Effusion"]})
    session.remember_decisions()
    return session


def chip(page, name):
    return page.locator("#label-groups button").get_by_text(name, exact=True)


def test_labels_with_the_mouse(visit, labelled):
    page = one_by_one(visit, labelled)
    on_file(page, 0)
    chip(page, "R1").click()
    expect(chip(page, "R1")).to_have_attribute("aria-pressed", "true")
    chip(page, "R2").click()
    expect(chip(page, "R1")).to_have_attribute("aria-pressed", "false")
    chip(page, "R3").click(modifiers=["ControlOrMeta"])
    chip(page, "Effusion").click()
    until(page, lambda: labelled.labels_of(0) == {"Zone": ["R2", "R3"], "Finding": ["Effusion"]})
    chip(page, "R3").click()
    until(page, lambda: labelled.labels_of(0)["Zone"] == ["R2"])

    # Every file has its own, and a video plays on
    page.keyboard.press("PageDown")
    on_file(page, 1)
    expect(page.locator("#label-groups [aria-pressed=true]")).to_have_count(0)
    page.keyboard.press("PageUp")
    on_file(page, 0)
    expect(page.locator("#label-groups [aria-pressed=true]")).to_have_count(2)

    # They are to be seen among six files, and before they are saved
    page.keyboard.press("g")
    page.wait_for_selector("body[data-group='0 1 2 3']")
    expect(page.locator(".tile").first.locator(".labelled button")).to_have_text(["R2×", "Effusion×"])
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: all(item.status == APPROVED for item in labelled.items))
    page.locator("#save").click()
    said = page.locator("#saving-labels")
    expect(said).to_contain_text("1 of 4 approved files labelled.")
    expect(said).to_contain_text("Zone: R2")


def test_labels_with_the_keyboard(visit, labelled):
    page = one_by_one(visit, labelled)
    on_file(page, 0)
    page.keyboard.press("l")
    page.keyboard.type("r 2")  # "r" is a rectangle elsewhere
    expect(page.locator("#label-hint [aria-selected=true]")).to_contain_text("R2")
    page.keyboard.press("Enter")
    until(page, lambda: labelled.labels_of(0) == {"Zone": ["R2"]})
    assert labelled.items[0].status != APPROVED

    # Enter never makes a new label of a slip
    page.keyboard.press("l")
    page.keyboard.type("r12")
    expect(page.locator("#label-hint")).to_contain_text("New in Zone")
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    assert labelled.labels_of(0) == {"Zone": ["R2"]} and labelled.labels.groups["Zone"] == ["R1", "R2", "R3", "L1"]
    page.keyboard.press("Escape")
    expect(page.locator("#label-hint")).to_be_hidden()

    # A new one, with the + of its group or from below the field
    page.get_by_label("New label in Finding").click()
    page.keyboard.type("Nodule")
    page.keyboard.press("Enter")
    expect(chip(page, "Nodule")).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("l")
    page.keyboard.type("R4")
    page.locator("#label-hint button", has_text="New in Zone").click()
    expect(chip(page, "R4")).to_have_attribute("aria-pressed", "true")
    assert labelled.labels_of(0) == {"Zone": ["R4"], "Finding": ["Nodule"]}

    # A name of a patient is no label, which is said
    visit.expected = "400"
    page.get_by_label("New label in Finding").click()
    page.keyboard.type("Testcase")
    page.keyboard.press("Enter")
    expect(page.locator("#message.visible")).to_contain_text("could identify a patient")
    assert "Testcase" not in str(labelled.labels.groups)
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")  # the keys belong to the picture again
    until(page, lambda: labelled.items[0].status == APPROVED)


def test_a_word_from_the_name_of_a_file_becomes_a_label_after_a_question(visit, tmp_path):
    cv2.imwrite(str(photo(tmp_path / "scans" / "Smith_John" / "a.png")), picture())
    session = load_files(tmp_path / "scans")
    session.labels = Labels({"Finding": ["B-lines"]})
    page = one_by_one(visit, session)
    on_file(page, 0)
    page.get_by_label("New label in Finding").click()
    page.keyboard.type("Smith")
    page.keyboard.press("Enter")
    expect(page.locator("#label-hint")).to_contain_text("Add it only if it names no one")
    expect(page.locator("#label-typed")).to_have_value("Smith")
    page.keyboard.press("Enter")  # a second one, too fast to have read it
    page.wait_for_timeout(300)
    assert session.labels.groups == {"Finding": ["B-lines"]} and session.items[0].status == TO_REVIEW
    page.keyboard.press("Escape")
    expect(page.locator("#label-hint")).to_be_hidden()
    page.get_by_label("New label in Finding").click()
    page.keyboard.type("Smith")
    page.keyboard.press("Enter")
    page.get_by_role("button", name="Add Smith").click()
    expect(chip(page, "Smith")).to_have_attribute("aria-pressed", "true")
    assert session.labels_of(0) == {"Finding": ["Smith"]}


@pytest.mark.parametrize("width, height", [(1920, 950), (1366, 650), (1024, 700)])
def test_a_warning_about_a_file_stands_beside_the_decision(visit, folder, width, height):
    """Whoever goes from file to file with Enter must not have to scroll to a warning, also not with many labels."""
    session = load_files(folder)
    session.labels = Labels(STARTERS["Heart"])
    warning = "The header describes a 3D rendering of the surface. Skip the file if a face is visible."
    session.items[1]._notes.append(warning)
    page = one_by_one(visit, session)
    page.set_viewport_size({"width": width, "height": height})
    on_file(page, 0)
    expect(page.locator("#notes")).to_be_empty()
    page.locator("aside").evaluate("aside => (aside.scrollTop = aside.scrollHeight)")
    page.keyboard.press("PageDown")
    on_file(page, 1)
    expect(note := page.locator("#notes").get_by_text(warning)).to_be_in_viewport(ratio=1)
    assert note.evaluate(
        "note => { const { x, y, bottom } = note.getBoundingClientRect(); return [y + 2, bottom - 2].every(y =>"
        " note.contains(document.elementFromPoint(x + 2, y))); }"  # and nothing covers it
    )
    page.keyboard.press("g")
    page.wait_for_selector("body.several")
    expect(page.locator("#notes")).to_be_hidden()  # there, it stands below its image


def test_labels_of_an_earlier_export_are_announced_when_labels_are_off(visit, labelled, folder):
    labelled.approve(0)
    labelled.label(0, "Zone", "R2")
    labelled.export()
    labelled.stop()
    session = load_files(folder)
    session.remember_decisions()
    page = visit(CleanPage(session))
    page.locator("#save").click()
    expect(page.locator("#saving-setup")).to_contain_text("labels.csv keeps those of an earlier export")
    expect(page.locator("#saving-labels")).to_be_hidden()


@pytest.fixture
def suggested(tmp_path):
    """Four images. R3, R1 and R2 are typed on the first three."""
    for n, text in enumerate(("R3", "R1", "R2", "")):
        screen = cv2.putText(picture(), text, (150, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
        screen[0, n] = 9  # so that the files are different
        cv2.imwrite(str(photo(tmp_path / "scans" / f"{n}.png")), screen)
    session = load_files(tmp_path / "scans", suggest_labels=True)
    session.labels = Labels({"Zone": ["R1", "R2", "R3"], "Finding": ["Effusion"]})
    return session


def below(page, at):
    """The labels below one of the pictures."""
    return page.locator(".tile").nth(at).locator(".labelled button")


def test_approving_six_at_once_accepts_the_labels_that_are_shown(visit, suggested):
    page = visit(CleanPage(suggested))
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    for at, text in enumerate(("R3×", "R1×", "R2×")):
        expect(below(page, at)).to_have_text(text)
        expect(below(page, at)).to_have_class("suggested")
    expect(below(page, 3)).to_have_count(0)  # and nothing is said about it
    expect(page.locator("#sides [data-side=both]")).to_have_attribute("aria-pressed", "true")
    assert page.evaluate(YELLOW, ".tile canvas") > 100  # the original is there, to compare its text with the label
    expect(page.locator("#hinted")).to_be_visible()
    below(page, 1).click()  # this one is wrong
    expect(below(page, 1)).to_have_count(0)
    page.locator(".tile .picture").nth(2).click()
    chip(page, "R1").click()  # and so is this
    expect(below(page, 2)).to_have_text("R1×")
    assert all(suggested.labels_of(i) == {} for i in (0, 1, 3))
    page.reload()
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    expect(below(page, 0)).to_have_text("R3×")
    expect(below(page, 1)).to_have_count(0)  # it does not come back
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: all(item.status == APPROVED for item in suggested.items))
    assert [suggested.labels_of(i) for i in range(4)] == [{"Zone": ["R3"]}, {}, {"Zone": ["R1"]}, {}]


def test_approving_one_file_accepts_the_label_that_is_shown(visit, suggested):
    page = one_by_one(visit, suggested)
    on_file(page, 0)
    expect(chip(page, "R3")).to_have_class("suggested")
    expect(chip(page, "R3")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#hinted")).to_be_visible()
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    on_file(page, 1)
    assert suggested.labels_of(0) == {"Zone": ["R3"]}
    chip(page, "R1").click()  # one click takes it away
    expect(chip(page, "R1")).to_have_class("")
    expect(page.locator("#hinted")).to_be_hidden()
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: suggested.items[1].status == APPROVED)
    assert suggested.labels_of(1) == {}
    page.keyboard.press("Backspace")  # Undo gives the picture back. Its labels stay
    page.keyboard.press("Backspace")
    until(page, lambda: suggested.items[0].status != APPROVED)
    assert suggested.labels_of(0) == {"Zone": ["R3"]}


def test_labels_for_several_files_with_the_keyboard(visit, labelled):
    page = visit(CleanPage(labelled))
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    chosen = page.locator(".tile.chosen kbd")
    expect(chosen).to_have_text(["1"])
    page.keyboard.press("ArrowRight")
    expect(chosen).to_have_text(["2"])
    page.keyboard.press("ArrowDown")
    expect(chosen).to_have_text(["4"])
    page.keyboard.press("l")
    page.keyboard.type("r1")
    page.keyboard.press("Enter")
    until(page, lambda: labelled.labels_of(3) == {"Zone": ["R1"]})
    page.keyboard.press("3")
    expect(chosen).to_have_text(["3"])
    page.locator(".tile .picture").nth(3).click(modifiers=["ControlOrMeta"])
    expect(chosen).to_have_text(["3", "4"])
    expect(page.locator("#labels-for kbd")).to_have_text(["3", "4"])
    expect(chip(page, "R1")).to_have_attribute("aria-pressed", "mixed")
    chip(page, "R1").click()
    until(page, lambda: labelled.labels_of(2) == labelled.labels_of(3) == {"Zone": ["R1"]})
    expect(chip(page, "R1")).to_have_attribute("aria-pressed", "true")
    chip(page, "R1").click()
    until(page, lambda: labelled.labels_of(2) == labelled.labels_of(3) == {})
    assert labelled.labels_of(0) == labelled.labels_of(1) == {}

    # Alone, and back again
    page.locator(".tile .picture").nth(1).dblclick()
    on_file(page, 1)
    page.keyboard.press("g")
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    expect(chosen).to_have_text(["2"])


def test_without_labels_the_page_has_none(visit, folder):
    page = one_by_one(visit, load_files(folder))
    on_file(page, 0)
    expect(page.locator("#labels")).to_be_hidden()
    page.keyboard.press("l")
    assert page.evaluate("document.activeElement.id") != "label-typed"


def test_a_missing_network_is_explained(visit, tmp_path, monkeypatch):
    monkeypatch.setattr("ultrasound_deidentification.label_reader.MODEL", tmp_path / "deleted.onnx")
    page = visit(StartPage(tmp_path))
    expect(page.locator("#labelling")).not_to_be_checked()
    expect(page.locator("#which-labels")).to_be_hidden()
    page.locator("#labelling").check()
    expect(page.locator("#suggest")).to_be_disabled()
    expect(page.locator("#suggest-says")).to_contain_text("label_reader.onnx is missing")


def test_a_list_is_made_one_label_at_a_time(visit, folder, tmp_path):
    page = visit(StartPage(tmp_path))
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    page.locator("#labelling").check()
    chips = page.locator("#in-list .chip")
    expect(page.locator("#lists")).to_have_value("My list")
    page.get_by_label("New label in Label").click()
    for n, text in enumerate(("R1", "l 1", "r2")):
        page.keyboard.type(text)
        page.keyboard.press("Enter")  # and the next one can be typed at once
        expect(chips).to_have_count(n + 1)
        expect(page.get_by_label("New label in Label")).to_be_focused()
    page.keyboard.type("L2, L3, r 1")
    page.keyboard.press("Enter")
    expect(chips).to_have_text(["R1×", "L1×", "R2×", "L2×", "L3×"])
    page.get_by_label("Remove L2", exact=True).click()
    expect(chips).to_have_text(["R1×", "L1×", "R2×", "L3×"])

    page.locator("#add-group").click()
    page.keyboard.type("Finding")
    page.keyboard.press("Enter")
    expect(page.get_by_label("New label in Finding")).to_be_focused()
    visit.expected = "400"
    page.keyboard.type("14.03.2024")
    page.keyboard.press("Enter")
    expect(page.locator("#message.visible")).to_contain_text("could identify a patient")
    expect(chips).to_have_count(4)

    # What was typed without Enter counts as well, also if the review begins right after it
    page.get_by_label("New label in Finding").fill("Effusion")
    page.locator("#begin").click()
    page.wait_for_selector("body.review.several[data-ready]")
    for name in ("R1", "L1", "R2", "L3", "Effusion"):
        expect(chip(page, name)).to_be_visible()
    page.get_by_label("New label in Finding").click()
    page.keyboard.type("Nodule")
    page.keyboard.press("Enter")
    expect(chip(page, "Nodule")).to_have_attribute("aria-pressed", "true")

    # The next folder gets the same list, with the label of the review
    page.locator("#way button").first.click()
    page.wait_for_selector("body.plain[data-ready]")
    expect(chips).to_have_text(["R1×", "L1×", "R2×", "L3×", "Effusion×", "Nodule×"])
    page.locator("#lists").select_option("Heart")
    expect(page.locator("#reset-list")).to_be_hidden()
    page.get_by_label("Remove PLAX", exact=True).click()
    expect(page.locator("#in-list")).not_to_contain_text("PLAX")
    page.locator("#reset-list").click()
    expect(page.locator("#in-list")).to_contain_text("PLAX")


def test_the_labels_of_the_front_page(visit, folder, tmp_path):
    (tmp_path / "Wörter.csv").write_bytes("category;label\nZone;R1\nBefund;Erguß\n".encode("cp1252"))
    page = visit(StartPage(tmp_path))
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    expect(page.locator("#which-labels")).to_be_hidden()
    page.locator("#labelling").check()
    page.locator("#lists").select_option("Heart")
    expect(page.locator("#in-list")).to_contain_text("PLAX")
    page.locator("#list-file").set_input_files(tmp_path / "Wörter.csv")
    expect(page.locator("#in-list")).to_contain_text("Erguß")
    expect(page.locator("#lists")).to_have_value("Wörter")
    expect(page.locator("#reset-list")).to_have_text("Remove this list")

    # Nothing is suggested without the search for text
    page.locator("#text").uncheck()
    expect(page.locator("#suggest")).to_be_disabled()
    page.locator("#text").check()
    page.locator("#suggest").check()
    page.locator("#begin").click()
    page.wait_for_selector("body.review.several[data-ready]")
    chip(page, "Erguß").click()
    expect(chip(page, "Erguß")).to_have_attribute("aria-pressed", "true")

    # Everything is as it was on the way back, and after another start
    for _ in range(2):
        page.locator("#way button").first.click()
        page.wait_for_selector("body.plain[data-ready]")
        expect(page.locator("#lists")).to_have_value("Wörter")
        assert page.locator("#labelling").is_checked() and page.locator("#suggest").is_checked()
        page.locator("#begin").click()
        page.wait_for_selector("body.review.several[data-ready]")
        expect(chip(page, "Erguß")).to_have_attribute("aria-pressed", "true")


def test_labels_are_in_the_table_after_saving(visit, labelled, monkeypatch):
    shown = []
    monkeypatch.setattr(folder_window, "show", lambda folder: shown.append(folder) or len(shown) > 1)
    page = one_by_one(visit, labelled)
    on_file(page, 0)
    chip(page, "L1").click()
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: labelled.items[0].status == APPROVED)
    out = labelled.folder.parent / "clean_files"
    page.locator("#save").click()
    expect(page.locator("#saving-to")).to_have_text(str(out))
    page.locator("#saving .main").click()
    expect(page.locator("#saved-to")).to_have_text(str(out))
    table = out / LABELS_FILE

    # One click leads there, and without a file manager the page says so
    page.locator("#open-folder").click()
    expect(page.locator("#message.visible")).to_contain_text("no file manager")
    page.locator("#message button").click()
    page.locator("#open-folder").click()
    until(page, lambda: shown == [out, out])
    expect(page.locator("#message.visible")).to_have_count(0)
    with open(table, encoding="utf-8-sig", newline="") as file:
        assert [row["Zone"] for row in csv.DictReader(file)] == ["L1"]


def test_the_header_can_be_inspected(visit, folder):
    session = load_files(folder)
    i = next(i for i, item in enumerate(session.items) if item.kind == "DICOM")
    other = next(i for i, item in enumerate(session.items) if item.kind != "DICOM")
    name = str(pydicom.dcmread(session.items[i].source).PatientName)
    page = one_by_one(visit, session)
    open_file(page, i)
    on_file(page, i)
    table, body = page.locator("#metadata"), page.locator("body")
    page.locator("#inspect").click()
    expect(table).to_be_visible()
    expect(table).to_contain_text("Patient ID")
    for group in ("Kept", "Replaced", "Removed", "Image format"):
        expect(table).to_contain_text(group)
    assert name not in body.inner_html()
    page.locator("#show-originals").click()
    expect(table).to_contain_text(name)
    page.locator("#show-originals").click()
    expect(table).not_to_contain_text(name)
    page.keyboard.press("Escape")
    expect(table).to_be_hidden()

    # The next file begins with its picture, and an image without a header says so
    page.keyboard.press("i")
    expect(table).to_be_visible()
    open_file(page, other)
    on_file(page, other)
    expect(table).to_be_hidden()
    page.keyboard.press("i")
    expect(table).to_contain_text("never copied")


def test_the_keys_belong_to_the_header_while_it_is_there(visit, folder):
    """A video would go on behind the table, and count as viewed."""
    session = load_files(folder)
    i = next(i for i, item in enumerate(session.items) if item.kind == "DICOM" and item.n_frames > 1)
    page = one_by_one(visit, session)
    open_file(page, i)
    on_file(page, i)
    page.wait_for_timeout(400)
    page.keyboard.press("i")
    table, now, before = page.locator("#metadata"), page.locator("#frame-now b"), session.items[i].corners
    expect(table).to_be_visible()
    frame = now.text_content()
    for key in ("r", "Space", "ArrowRight", "End"):
        page.keyboard.press(key)
    until(page, lambda: table.evaluate("each => each.scrollTop") > 100)
    assert now.text_content() == frame and session.items[i].corners == before
    page.keyboard.press("i")
    expect(table).to_be_hidden()
    page.keyboard.press("Home")
    expect(now).to_have_text("1")
    page.keyboard.press("i")
    expect(table).to_be_visible()
    page.keyboard.press("Enter")  # its picture was there before, so it can be approved from here
    until(page, lambda: session.items[i].status == APPROVED)


def test_the_result_is_what_the_new_file_shows(visit, folder):
    session = load_files(folder)
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 1 and item.area_shape != WHOLE)
    item = session.items[i]
    rows, columns = np.nonzero(item.keep)
    x, y = int(columns.mean()), int(rows.mean())
    item.text[x - 60, y - 10, x + 60, y + 10] = [0]
    page = one_by_one(visit, session)
    open_file(page, i)
    on_file(page, i)
    original, result = "#stage canvas", "#result canvas"

    def bright(stage, place):
        [[left, top]] = on_screen(page, [place])
        move = page.locator("#result").bounding_box()["x"] - page.locator("#stage").bounding_box()["x"]
        return page.evaluate(BRIGHT, [stage, left + move * (stage == result), top])

    frame = session.frames(i)[0]
    outside = next((a, b) for b in range(20, 60) for a in range(40, 400, 7) if frame[b, a].max() > 200)
    assert bright(original, outside) > 100 and bright(result, outside) == 0
    assert bright(original, (x, y)) > 0 and bright(result, (x, y)) == 0  # the text
    assert bright(result, (x, y + 40)) == bright(original, (x, y + 40)) > 0

    # Both have the same place and size
    left, right = (page.locator(name).bounding_box() for name in ("#stage", "#result"))
    assert (left["y"], left["width"], left["height"]) == (right["y"], right["width"], right["height"])

    # Both have the same zoom, whichever the mouse is over, and a click in the result changes nothing
    before = page.evaluate(SCALE)
    box = page.locator("#result").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, -200)
    until(page, lambda: page.evaluate(SCALE) > before)
    page.wait_for_timeout(200)
    transform = "each => { const t = each.getContext('2d').getTransform(); return [t.a, t.e, t.f]; }"
    assert page.locator(original).first.evaluate(transform) == page.locator(result).evaluate(transform)
    page.keyboard.press("0")
    until(page, lambda: page.evaluate(SCALE) == pytest.approx(before))

    # One key goes through both, the original and the result
    for side, there in (("original", (True, False)), ("result", (False, True)), ("both", (True, True))):
        page.keyboard.press("b")
        expect(page.locator(f"#sides [data-side={side}]")).to_have_attribute("aria-pressed", "true")
        assert (page.locator("#stage").is_visible(), page.locator("#result").is_visible()) == there


def test_text_that_stays_is_in_the_result(visit, folder):
    session = load_files(folder)
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 1 and item.area_shape != WHOLE)
    rows, columns = np.nonzero(session.items[i].keep)
    x, y = int(columns.mean()), int(rows.mean())
    session.items[i].text[x - 60, y - 10, x + 60, y + 10] = [0]
    page = one_by_one(visit, session)
    open_file(page, i)
    on_file(page, i)

    def in_the_result():
        [[left, top]] = on_screen(page, [(x, y)])
        move = page.locator("#result").bounding_box()["x"] - page.locator("#stage").bounding_box()["x"]
        return page.evaluate(BRIGHT, ["#result canvas", left + move, top])

    assert in_the_result() == 0
    page.mouse.click(*on_screen(page, [(x, y)])[0])
    until(page, lambda: in_the_result() > 0)
    page.locator("#all-text").click()
    until(page, lambda: in_the_result() == 0)
