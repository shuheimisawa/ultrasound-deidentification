"""The pages with a person who does not wait: clicks and keys that come while something is still under way."""

import functools
import shutil
import sys

import numpy as np
import pytest

from in_browser import choose, expect, on_file, one_by_one, slower, until
from test_trouble import needs_rights
from ultrasound_deidentification.app import folder_window
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.deidentify import APPROVED, RECTANGLE, SKIPPED, TO_REVIEW, WHOLE, load_files
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER


@pytest.fixture
def folder(raw_scans, tmp_path):
    return shutil.copytree(raw_scans, tmp_path / "scans")


@pytest.fixture
def many(raw_scans, tmp_path):
    """Twelve files with the same still image."""
    (tmp_path / "many").mkdir()
    for n in range(12):
        shutil.copy(next(raw_scans.rglob("*.png")), tmp_path / "many" / f"{n:02}.png")
    return tmp_path / "many"


def statuses(session):
    return [item.status for item in session.items]


def still(session):
    return next(i for i, item in enumerate(session.items) if item.n_frames == 1)


def test_a_file_is_not_approved_before_its_picture_is_there(visit, folder, monkeypatch):
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    slower(monkeypatch, CleanPage, "frame", 1.5)
    page.locator("#scans button").nth(1).click()
    expect(page.locator("#scan-name")).to_contain_text("2 of 4")
    for name in ("#approve", "#approve", "#skip"):
        page.locator(name).click()
    page.wait_for_selector("body[data-scan='1']")
    page.wait_for_timeout(500)
    assert statuses(session) == [TO_REVIEW] * 4


def test_nothing_goes_wrong_in_buttons_that_are_pressed_while_a_file_opens(visit, folder, monkeypatch):
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    slower(monkeypatch, CleanPage, "open", 0.8)
    page.locator("#scans button").nth(1).click()
    page.evaluate("""() => {
      for (const button of document.querySelectorAll("#all-text, #views button, #shapes button, #layout button, #play"))
        button.click();
    }""")
    page.wait_for_selector("body[data-scan='1']")
    page.wait_for_timeout(500)
    expect(page.locator("#message")).not_to_have_class("visible")


def test_a_corner_in_the_hand_belongs_to_its_file(visit, folder):
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    others = [item.corners for item in session.items[1:]]
    box = page.get_by_label("Lower right corner").bounding_box()
    page.mouse.move(box["x"] + 11, box["y"] + 11)
    page.mouse.down()
    page.mouse.move(box["x"] - 10, box["y"] - 10)
    page.keyboard.press("PageDown")
    on_file(page, 1)
    page.mouse.move(box["x"] - 40, box["y"] - 40)
    page.mouse.up()
    page.wait_for_timeout(500)
    assert [item.corners for item in session.items[1:]] == others


def test_a_shape_that_is_chosen_with_a_corner_in_the_hand(visit, folder):
    visit.expected = "404"  # the page can still ask about the corner when the server has none any more
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    box = page.get_by_label("Lower right corner").bounding_box()
    page.mouse.move(box["x"] + 11, box["y"] + 11)
    page.mouse.down()
    page.mouse.move(box["x"] - 10, box["y"] - 10)
    page.keyboard.press("Enter")  # not yet: nobody knows where the corner will be
    page.keyboard.press("w")
    until(page, lambda: session.items[0].area_shape == WHOLE)
    page.mouse.move(box["x"] - 40, box["y"] - 40)
    page.mouse.up()
    page.wait_for_timeout(300)
    assert session.items[0].status == TO_REVIEW
    page.keyboard.press("Enter")
    until(page, lambda: session.items[0].status == APPROVED)
    assert session.items[0].area_shape == WHOLE


def test_arrow_keys_for_the_next_file_do_not_move_a_corner_of_the_last_one(visit, folder, monkeypatch):
    session = load_files(folder)
    for i in (0, 1):
        session.set_shape(i, RECTANGLE)
    page = one_by_one(visit, session)
    on_file(page, 0)
    slower(monkeypatch, CleanPage, "move", 1)
    before = [item.corners["lower_right"][0] for item in session.items[:2]]
    page.get_by_label("Lower right corner").focus()
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(300)
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("PageDown")
    page.wait_for_selector("body[data-scan='1']")
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(3500)
    after = [item.corners["lower_right"][0] for item in session.items[:2]]
    assert np.allclose(np.subtract(before, after), (2, 1))


def test_a_double_click_opens_a_file_and_keeps_no_text_in_it(visit, folder):
    session = load_files(folder)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3']")
    i = still(session)
    item, picture = session.items[i], page.locator(".tile .picture").nth(i)
    box, (height, width) = picture.bounding_box(), item.shape
    item.text[0, 0, width, height] = [0]
    item.text_inside = lambda: [(0, 0, width, height)]
    page.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, delay=60)
    on_file(page, i)
    page.wait_for_timeout(500)
    assert not item.text_that_stays()


def test_a_double_click_skips_one_file(visit, many):
    session = load_files(many)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3 4 5']")
    page.wait_for_timeout(300)  # a click counts once a person can have seen the files
    skip = page.get_by_role("button", name="Skip", exact=True)
    for left in range(5, 0, -1):
        skip.first.click()
        expect(page.locator(".tile[data-status='to review']")).to_have_count(left)
    page.locator(".tile").nth(5).get_by_role("button", name="Skip").dblclick(delay=60)
    page.wait_for_selector("body[data-group='6 7 8 9 10 11']")
    page.wait_for_timeout(500)
    assert statuses(session) == [SKIPPED] * 6 + [TO_REVIEW] * 6


def test_files_that_are_left_and_shown_again_at_once(visit, many, monkeypatch):
    session = load_files(many)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3 4 5']")
    slower(monkeypatch, CleanPage, "glance", 0.6)
    page.reload()
    for key in ("PageDown", "PageUp"):
        page.wait_for_timeout(100)
        page.keyboard.press(key)
    page.wait_for_selector("body[data-group='0 1 2 3 4 5']")
    page.wait_for_timeout(1500)
    page.set_viewport_size({"width": 1200, "height": 800})
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: statuses(session)[:6] == [APPROVED] * 6)


def test_a_change_that_ends_among_several_files_is_shown_there(visit, folder, monkeypatch):
    session = load_files(folder)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3']")
    slower(monkeypatch, CleanPage, "shape", 0.7)
    page.keyboard.press("1")
    on_file(page, 0)
    page.keyboard.press("w")
    page.keyboard.press("Escape")
    page.wait_for_selector("body.several")
    page.wait_for_timeout(1500)
    page.keyboard.press("Enter")
    until(page, lambda: statuses(session) == [APPROVED] * 4)


def test_enter_that_is_held_down_on_the_button_decides_about_one_file(visit, folder):
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    page.locator("#approve").focus()
    for _ in range(40):
        page.keyboard.down("Enter")
        page.wait_for_timeout(40)
    page.keyboard.up("Enter")
    assert statuses(session) == [APPROVED] + [TO_REVIEW] * 3


def test_enter_that_is_held_down_does_not_save(visit, folder):
    session = load_files(folder)
    session.approve(*range(4))
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3']")
    page.wait_for_timeout(500)
    for _ in range(30):
        page.keyboard.down("Enter")
        page.wait_for_timeout(40)
    page.keyboard.up("Enter")
    expect(page.locator("#saving-what")).to_contain_text("4 approved files")
    page.wait_for_timeout(1000)
    assert not (folder.parent / "clean_files").exists()


def test_two_clicks_on_save_ask_once(visit, folder):
    session = load_files(folder)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3']")
    page.locator("#save").dblclick()
    expect(page.locator("#saving-what")).to_contain_text("0 approved files")
    page.wait_for_timeout(500)
    expect(page.locator("#message")).not_to_have_class("visible")


def test_start_with_a_folder_that_was_just_typed(visit, folder, many, monkeypatch):
    page_of_app = StartPage(folder)
    page = visit(page_of_app)
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    expect(page.locator("#to")).to_have_value(str(folder.parent / "clean_files"))
    first = page.locator("#to").input_value()
    slower(monkeypatch, StartPage, "usual", 0.6)
    other = shutil.copytree(many, folder.parent / "elsewhere" / "scans")
    choose(page, other)
    page.wait_for_selector("body[data-group]")
    assert str(page_of_app.server.page.out_dir) != first


def test_start_with_a_folder_that_was_just_chosen_in_the_window(visit, folder, many, monkeypatch):
    """The window itself is a program that only prints here, so that none opens on the screen."""
    other = shutil.copytree(many, folder.parent / "elsewhere" / "scans")
    chosen = [sys.executable, "-c", f"print({str(other)!r})"]
    monkeypatch.setattr(folder_window, "ask", lambda title, begins: folder_window.FolderWindow(chosen))
    page_of_app = StartPage(folder)
    page = visit(page_of_app)
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    expect(page.locator("#to")).to_have_value(str(folder.parent / "clean_files"))
    slower(monkeypatch, StartPage, "usual", 0.8)
    page.locator("[data-for=from]").click()
    expect(page.locator("#from")).to_have_value(str(other))
    page.locator("#begin").click()  # before the page knows where the copies of this folder go
    page.wait_for_selector("body[data-group]")
    assert page_of_app.server.page.out_dir == other.parent / "clean_files"


def test_enter_twice_starts_once(visit, folder, monkeypatch):
    page = visit(StartPage(folder))
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    expect(page.locator("#found")).to_contain_text("DICOM")
    slower(monkeypatch, StartPage, "clean", 0.5)
    page.locator("#from").press("Enter")
    page.locator("#from").press("Enter")
    page.wait_for_selector("body[data-group]")
    expect(page.locator("#old-page")).to_have_count(0)


def test_no_picture_of_another_file_under_a_name(visit, folder, monkeypatch):
    page = visit(StartPage(folder))
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    page.locator("#images-there button").first.click()
    expect(page.locator("#one-number")).to_have_text("1 of 4")
    until(page, lambda: page.locator("#one-image").evaluate("image => image.naturalWidth"))
    slower(monkeypatch, StartPage, "large", 0.8)
    page.keyboard.press("ArrowRight")
    expect(page.locator("#one-number")).to_have_text("2 of 4")
    page.wait_for_timeout(300)
    assert not page.locator("#one-image").evaluate("image => image.naturalWidth")
    until(page, lambda: page.locator("#one-image").evaluate("image => image.naturalWidth"))


def test_the_last_picture_is_gone_when_another_file_is_opened(visit, folder, monkeypatch):
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    page.keyboard.press("g")
    page.wait_for_selector("body[data-group].several")
    slower(monkeypatch, CleanPage, "open", 1)
    page.keyboard.press("2")
    page.wait_for_timeout(500)
    assert page.locator("#stage canvas").first.evaluate("""canvas => {
      const copy = new OffscreenCanvas(canvas.width, canvas.height).getContext("2d");
      copy.drawImage(canvas, 0, 0);
      return copy.getImageData(0, 0, canvas.width, canvas.height).data.every(value => value === 0);
    }""")
    expect(page.locator(".corner:visible")).to_have_count(0)
    on_file(page, 1)


def test_an_original_that_has_gone_can_be_skipped(visit, many):
    visit.expected = "400"
    session = load_files(many)
    page = one_by_one(visit, session)
    on_file(page, 0)
    session.items[1].source.unlink()
    page.keyboard.press("PageDown")
    expect(page.locator("#message")).to_contain_text("cannot be displayed")
    expect(page.locator("#scan-name")).to_contain_text("2 of 12")
    expect(page.locator("#approve")).to_be_disabled()
    page.locator("#skip").click()
    until(page, lambda: session.items[1].status == SKIPPED)
    on_file(page, 2)
    page.locator("#scans button").nth(1).click()
    expect(page.locator("#skip")).to_be_disabled()
    page.keyboard.press("PageDown")  # the keys go on to work
    on_file(page, 2)


def test_a_problem_is_told_on_top_of_a_window(visit, folder):
    visit.expected = "400"
    page = visit(StartPage(folder))
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    page.wait_for_selector("#images-there button")
    for each in folder.rglob("*"):
        if each.is_file():
            each.unlink()
    page.locator("#images-there button").first.click()
    message = page.locator("#message")
    expect(message).to_contain_text("The file cannot be read")
    assert message.evaluate("""each => {
      const box = each.getBoundingClientRect();
      return each.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
    }""")
    for name in ("one-of-them", "all-of-them"):  # it is still there when the windows are closed
        page.locator(f"#{name}").get_by_role("button", name="Close", exact=True).first.click()
        expect(message).to_be_visible()
    assert message.evaluate("each => each.parentNode === document.body")


def test_a_change_that_ends_when_its_file_is_open_again(visit, folder, monkeypatch):
    session = load_files(folder)
    session.set_shape(0, RECTANGLE)
    page = one_by_one(visit, session)
    on_file(page, 0)
    slower(monkeypatch, CleanPage, "move", 0.8)
    page.get_by_label("Lower right corner").focus()
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(200)
    page.keyboard.press("ArrowLeft")  # waits for the one before
    page.keyboard.press("PageDown")
    page.wait_for_selector("body[data-scan='1']")
    page.keyboard.press("PageUp")
    page.wait_for_selector("body[data-scan='0']")
    page.wait_for_timeout(2000)
    page.locator("#approve").click()
    until(page, lambda: session.items[0].status == APPROVED)


def test_a_frame_that_cannot_be_opened_is_told(visit, folder, monkeypatch):
    visit.expected = "400"
    session = load_files(folder)
    really = CleanPage.frame

    @functools.wraps(really)
    def damaged(self, i, t):
        if t > 20:
            raise DataError("This frame is damaged.")
        return really(self, i, t)

    monkeypatch.setattr(CleanPage, "frame", damaged)
    page = one_by_one(visit, session)
    video = next(i for i, item in enumerate(session.items) if item.n_frames > 1)
    page.locator("#scans button").nth(video).click()
    message = page.locator("#message")
    expect(message).to_contain_text("This frame is damaged.")
    message.get_by_role("button", name="Close").click()
    expect(message).not_to_have_class("visible")
    page.keyboard.press("End")
    expect(message).to_contain_text("This frame is damaged.")


def test_the_output_folder_goes_with_the_input_folder(visit, folder, many):
    """Back from another folder to the one of the last time, the copies went to the place for the other one."""
    page_of_app = StartPage(folder)
    page_of_app.folders = folder, folder.parent / "copies of the last time"
    page = visit(page_of_app)
    other = shutil.copytree(many, folder.parent / "elsewhere" / "scans")
    for chosen, to in (
        (other, other.parent / "clean_files"),
        (folder, folder.parent / "copies of the last time"),
    ):
        page.locator("#from").fill(str(chosen))
        page.locator("#from").press("Tab")
        expect(page.locator("#to")).to_have_value(str(to))


def test_a_folder_whose_name_ends_with_a_space_is_asked_for_as_it_is(visit, folder):
    page, asked = visit(StartPage(folder)), []
    page.on("request", lambda request: request.url.endswith("/usual") and asked.append(request.post_data_json))
    for name in (f"{folder} ", "  "):  # the second one is as good as none
        page.locator("#from").fill(name)
        page.locator("#from").press("Tab")
        page.wait_for_timeout(300)
    assert asked == [{"folder": f"{folder} "}]
    expect(page.locator("#begin")).to_be_disabled()


def test_an_old_tab_stays_closed_off(visit, folder):
    session = load_files(folder)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group]")
    page.wait_for_timeout(300)
    visit.expected = "409"
    second = page.context.browser.new_page()
    second.goto(page.url)
    second.wait_for_selector("body[data-group]")
    page.keyboard.press("Enter")
    expect(page.locator("#old-page")).to_be_visible()
    expect(page.locator("#old-page")).not_to_contain_text("Close")  # the same is not told twice
    for _ in range(3):
        page.keyboard.press("Escape")
    expect(page.locator("#old-page")).to_be_visible()
    assert statuses(session) == [TO_REVIEW] * 4
    page.get_by_role("button", name="Continue here").click()
    page.wait_for_selector("body[data-group]")
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: statuses(session) == [APPROVED] * 4)
    second.close()


def test_a_small_window_leaves_room_for_names_and_pictures(visit, many):
    """As a usual window with a page zoom of 200 % and 300 %. The tab key also shows where it is on the picture."""
    page = visit(CleanPage(load_files(many)))
    page.wait_for_selector("body[data-group='0 1 2 3 4 5']")
    for width, height in ((1000, 600), (700, 450), (467, 300)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(300)
        assert page.locator(".tile canvas").first.bounding_box()["height"] > 40
        if width > 500:
            assert page.locator("#scan-name").bounding_box()["width"] > 40
            assert page.locator(".tile .name").first.evaluate("name => name.scrollWidth <= name.clientWidth")
            for name in ("#one", "#all"):
                page.locator(name).click(trial=True)
    page.set_viewport_size({"width": 1000, "height": 600})
    page.keyboard.press("g")
    on_file(page, 0)
    assert page.locator("aside").evaluate("side => side.scrollWidth <= side.clientWidth")
    page.locator("#all").focus()
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.id") == "stage"
    assert page.locator("#stage").evaluate("stage => getComputedStyle(stage).outlineStyle") == "solid"


def test_a_region_that_nobody_has_seen_yet_is_not_approved(visit, folder, monkeypatch):
    session = load_files(folder)
    page = one_by_one(visit, session)
    on_file(page, 0)
    slower(monkeypatch, CleanPage, "layout", 1)
    page.keyboard.press("u")  # the network looks for another region, which takes a while
    page.keyboard.press("Enter")
    until(page, lambda: session.items[0].upside_down)
    page.wait_for_timeout(700)
    assert statuses(session) == [TO_REVIEW] * 4
    page.keyboard.press("Enter")  # now it was on the screen
    until(page, lambda: session.items[0].status == APPROVED)


def test_a_region_that_nobody_has_seen_yet_is_not_approved_among_several_files(visit, folder, monkeypatch):
    session = load_files(folder)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group]")
    page.wait_for_timeout(250)
    page.keyboard.press("1")
    on_file(page, 0)
    slower(monkeypatch, CleanPage, "shape", 1)
    page.keyboard.press("r")
    page.keyboard.press("Escape")
    page.keyboard.press("Enter")
    until(page, lambda: session.items[0].area_shape == RECTANGLE)
    page.wait_for_timeout(700)
    assert statuses(session) == [TO_REVIEW, APPROVED, APPROVED, APPROVED]


@needs_rights
def test_a_decision_that_could_not_be_saved_is_told(visit, many):
    session = load_files(many)
    session.remember_decisions()
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group]")
    page.wait_for_timeout(250)
    private, message = many / PRIVATE_FOLDER, page.locator("#message")
    private.chmod(0o500)  # as if the disk were full
    try:
        page.locator(".tile").first.get_by_text("Skip").click()
        expect(message).to_contain_text("could not be saved")
        message.get_by_role("button", name="Close").click()
        page.locator(".tile").nth(1).get_by_text("Skip").click()  # it was said already
        until(page, lambda: session.items[1].status == SKIPPED)
        expect(message).not_to_have_class("visible")
    finally:
        private.chmod(0o700)
    page.locator(".tile").nth(2).get_by_text("Skip").click()
    until(page, lambda: not session.unsaved)
    expect(message).not_to_have_class("visible")
