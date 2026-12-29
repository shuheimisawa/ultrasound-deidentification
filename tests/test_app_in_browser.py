"""The pages in a real browser, used with mouse and keyboard. Needs: uv run --group full playwright install chromium"""

import functools
import re
import shutil
import sys
import threading
import time

import cv2
import numpy as np
import pytest

import synthetic
from in_browser import (
    choose,
    drag,
    expect,
    on_file,
    on_screen,
    one_by_one,
    open_file,
    press_until,
    until,
)
from test_cleaning import approved, photo
from ultrasound_deidentification import deidentify, privacy_check
from ultrasound_deidentification.app import folder_window, start
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.server import Server
from ultrasound_deidentification.clean_copies import NO_RATE
from ultrasound_deidentification.deidentify import (
    APPROVED,
    POINTED,
    RECTANGLE,
    SKIPPED,
    TO_REVIEW,
    WHOLE,
    Session,
    load_files,
)


def test_from_the_front_page_to_the_files_and_back(visit, raw_scans, tmp_path, monkeypatch):
    shutil.copytree(raw_scans, tmp_path / "scans")
    chosen = [tmp_path / "scans", tmp_path / "study"]

    def window(title, folder):
        return folder_window.FolderWindow([sys.executable, "-c", f"print({str(chosen.pop(0))!r})"])

    monkeypatch.setattr(folder_window, "ask", window)
    page = visit(start.StartPage(tmp_path))
    expect(page.locator("h1")).to_have_text("Setup")
    expect(page.locator("#begin")).to_be_disabled()

    # The folder is chosen with the mouse. The other one is then known, and can be put somewhere else
    page.get_by_role("button", name="Open folder").click()
    expect(page.locator("#found")).to_contain_text("2 DICOM files")
    expect(page.locator("#from")).to_have_value(str(tmp_path / "scans"))
    expect(page.locator("#to")).to_have_value(str(tmp_path / "clean_files"))
    (tmp_path / "study" / "protocol").mkdir(parents=True)
    page.get_by_role("button", name="Change folder").click()
    expect(page.locator("#to")).to_have_value(str(tmp_path / "study" / "clean_files"))
    page.get_by_role("button", name="Start").click()

    page.wait_for_selector("body[data-group='0 1 2 3']")
    expect(page.locator("#way [aria-current]")).to_have_text("Review")
    page.wait_for_timeout(900)
    page.keyboard.press("Enter")
    page.locator("#save:enabled").click()
    expect(page.locator("#saving-to")).to_have_text(str(tmp_path / "study" / "clean_files"))
    page.locator("#saving-yes").click()
    page.locator("#go-back").click()

    # Back to the folders, and to the files, which are still decided
    page.get_by_role("button", name="Setup").click()
    expect(page.locator("#from")).to_have_value(str(tmp_path / "scans"))
    expect(page.locator("#to")).to_have_value(str(tmp_path / "study" / "clean_files"))
    page.get_by_role("button", name="Start").click()
    expect(page.locator("#far")).to_have_text("all reviewed")
    page.get_by_role("button", name="Setup").click()
    expect(page.locator("#from")).to_have_value(str(tmp_path / "scans"))


TOP = """[...document.querySelectorAll('header > :is(b, h1), #way li')].map(each => {
  const box = each.getBoundingClientRect(), style = getComputedStyle(each);
  return [each.textContent, box.x, box.y, box.width, box.height, style.fontSize];
})"""


@pytest.mark.parametrize("size", [(1400, 900), (700, 560)])
def test_setup_and_review_are_one_click_apart(visit, raw_scans, tmp_path, size):
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    front = start.StartPage(tmp_path)
    page = visit(front, size)
    setup, review = (page.get_by_role("button", name=name, exact=True) for name in ("Setup", "Review"))
    expect(page.locator("#way")).to_have_text("SetupReview")
    assert not review.count()  # there is none yet
    choose(page, scans)
    page.wait_for_selector("body[data-group]")
    session, at_the_top = front.server.page.session, page.evaluate(TOP)
    assert not page.locator("header img").count()
    expect(page.locator("#scan-name")).to_have_text("1 to 4 of 4")
    assert page.locator("#scan-name").evaluate("each => each.scrollWidth <= each.clientWidth")
    session.approve(0)

    # Nothing was changed: the same review is there again, and nothing at the top has moved
    setup.click()
    expect(page.locator("#from")).to_have_value(str(scans))
    assert page.evaluate(TOP) == at_the_top
    review.click()
    page.wait_for_selector("body[data-group]")
    assert front.server.page.session is session and not session.stopped
    expect(page.locator("#far")).to_contain_text("3 of 4")

    # Something was touched, but it is as before
    setup.click()
    expect(page.locator("#tree")).to_be_visible()
    for _ in range(2):
        page.locator("#text").click()
    review.click()
    page.wait_for_selector("body[data-group]")
    assert front.server.page.session is session

    # Something else was chosen for the copies: the pictures and the decisions are the same
    setup.click()
    page.locator("[name=layout][value='one folder']").click()
    review.click()
    page.wait_for_selector("body[data-group]")
    assert front.server.page.session is session and front.server.page.folders == "one folder"
    expect(page.locator("#far")).to_contain_text("3 of 4")

    # Now the pictures are different, and all files are opened again
    setup.click()
    page.locator("#text").click()
    review.click()
    page.wait_for_selector("body[data-group]")
    anew = front.server.page.session
    assert anew is not session and session.stopped
    until(page, lambda: anew.is_complete)
    assert sum(item.status == "to review" for item in anew.items) == 4
    assert front.layout == "one folder" and not front.text


def test_one_key_goes_through_all_files(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page, items = one_by_one(visit, session), session.items
    large = page.locator("#approve")
    expect(page.locator("#back")).to_be_disabled()
    places = set()
    for i, item in enumerate(items):
        on_file(page, i)
        places.add(tuple(large.bounding_box().values()))
        page.locator("aside").evaluate("each => each.scrollTo(0, 400)")
        places.add(tuple(large.bounding_box().values()))
        expect(page.locator("#scan-name")).to_contain_text(f"{i + 1} of 4")
        if item.n_frames > 1:  # it plays without being asked
            expect(page.locator("#play use")).to_have_attribute("href", "icons.svg#pause")
            expect(page.locator("#frame-now b")).not_to_have_text("1")
        page.keyboard.press("Enter")
        until(page, lambda item=item: item.status == APPROVED)
    expect(page.locator("#far")).to_have_text("all reviewed")
    expect(page.locator("#message")).not_to_have_class("visible")  # nothing has popped up
    assert len(places) == 1, "the button has moved"

    # Something was wrong: back to the last file, and to the one before
    for i in (3, 2):
        page.keyboard.press("Backspace")
        on_file(page, i)
        expect(page.locator("#scan-name")).to_contain_text(f"{i + 1} of 4")
        assert items[i].status == TO_REVIEW
    page.keyboard.press("s")
    on_file(page, 3)
    large.click()
    until(page, lambda: items[3].status == APPROVED)
    assert [item.status for item in items] == [APPROVED, APPROVED, SKIPPED, APPROVED]

    # The same key saves at the end
    expect(large).to_have_text("Save copies")
    assert tuple(large.bounding_box().values()) in places
    page.wait_for_timeout(250)
    page.keyboard.press("Enter")
    expect(page.locator("#saving-what")).to_contain_text("3 approved files")
    page.keyboard.press("Enter")
    expect(page.locator("#saved-text")).to_contain_text("3 approved files")
    expect(page.locator("#last-search")).to_contain_text("Residual-identifier check of the new files:")
    expect(page.locator("#saved-now button")).to_have_text(["Back to files", "Open folder"])


def test_a_key_that_is_held_down_decides_about_one_file(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page = one_by_one(visit, session)
    on_file(page, 0)
    page.keyboard.down("Enter")
    for _ in range(20):
        page.keyboard.down("Enter")  # as the keyboard repeats it
        page.wait_for_timeout(40)
    page.keyboard.up("Enter")
    assert [item.status for item in session.items] == [APPROVED] + [TO_REVIEW] * 3
    on_file(page, 1)
    page.locator("#approve").dblclick()
    page.wait_for_timeout(500)
    assert [item.status for item in session.items] == [APPROVED] * 2 + [TO_REVIEW] * 2


def test_correcting_the_area_with_mouse_and_keys(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page, item = one_by_one(visit, session), session.items[0]
    on_file(page, 0)
    corner = page.locator(".corner[aria-label='Lower right corner']")
    box, places = corner.bounding_box(), [item.corners["lower_right"]]
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    def moved():
        now, before = item.corners["lower_right"], places[-1]
        if now != before:
            places.append(now)
        return now[0] < before[0] and now[1] <= before[1]

    drag(page, [(x, y), (x - 30, y - 20), (x - 60, y - 40)])
    until(page, moved)
    corner.focus()
    page.keyboard.press("ArrowLeft")
    until(page, moved)
    corrected = item.corners
    page.keyboard.press("w")
    until(page, lambda: item.area_shape == WHOLE)
    page.keyboard.press("f")
    until(page, lambda: item.corners == corrected)  # not as the program had proposed it


def test_a_click_in_a_long_list_opens_that_file(visit, tmp_path):
    (tmp_path / "scans").mkdir()
    for n in range(13):
        cv2.imwrite(
            str(tmp_path / "scans" / f"scan_{n:02}.png"), np.random.default_rng(n).integers(0, 200, (90, 120), np.uint8)
        )
    page = one_by_one(visit, load_files(tmp_path / "scans"))
    open_file(page, 1)
    on_file(page, 1)
    expect(page.locator("#scan-name")).to_contain_text("2 of 13")
    page.keyboard.press("PageDown")
    on_file(page, 2)
    expect(page.locator("#scan-name")).to_contain_text("3 of 13")
    # What there is to know about the folder stands below the list, and covers no button
    expect(page.locator("#rest")).to_contain_text("13 files without a patient name")
    expect(page.locator("#message")).not_to_have_class("visible")


def test_the_result_of_the_last_search_comes_to_the_page_that_is_open(visit, raw_scans, tmp_path, monkeypatch):
    go_on, really = threading.Semaphore(0), privacy_check._details
    monkeypatch.setattr(privacy_check, "_details", lambda *asked: go_on.acquire(timeout=60) and really(*asked))
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    for i in range(len(session.items)):
        session.approve(i)
    clean = CleanPage(session)
    clean.front = start.StartPage(tmp_path)
    page = visit(clean)
    for goes_on in ("go-back", "front"):
        page.locator("#save").click()
        page.locator("#saving-yes").click()
        expect(page.locator("#last-search")).to_contain_text(
            "Do not share the new files before the result is available"
        )
        page.locator("#go-back").click()
        if goes_on == "front":
            page.get_by_role("button", name="Setup").click()
            expect(page.locator("#begin")).to_be_visible()
            page.wait_for_selector("body[data-ready]")
        go_on.release(100)
        if goes_on == "go-back":
            expect(page.locator("#message")).to_contain_text("Residual-identifier check of the new files completed.")
            page.locator("#message button", has_text="Show").click()
            expect(page.locator("#last-search")).to_contain_text("Residual-identifier check of the new files:")
            page.locator("#go-back").click()
            while go_on.acquire(blocking=False):
                pass
        else:
            expect(page.locator("#message")).to_contain_text("Residual-identifier check of the de-identified files:")


def test_a_quick_click_in_setup_is_not_lost(visit, tmp_path):
    """The page first asks for the choices of the last time, and showed them over one that was made meanwhile."""
    page = visit(start.StartPage(tmp_path))

    def slowly(route):
        time.sleep(0.5)
        route.continue_()

    page.route("**/state", slowly)
    page.reload(wait_until="commit")
    page.locator("#text").click()
    page.wait_for_selector("body[data-ready]")
    expect(page.locator("#text")).not_to_be_checked()


def test_what_was_saved_before_is_told_after_a_new_start(visit, tmp_path, monkeypatch):
    """The copy of a file that is skipped the next day, and a check of the copies that the end of the app cut off."""
    go_on, really = threading.Semaphore(0), privacy_check._details
    monkeypatch.setattr(privacy_check, "_details", lambda *asked: go_on.acquire(timeout=60) and really(*asked))
    for n in range(2):
        photo(tmp_path / "scans" / f"patient{n:02d}_a.png", n)
    first = CleanPage(approved(tmp_path / "scans"))
    first.save()
    first.close()
    session = load_files(tmp_path / "scans")
    session.remember_decisions()
    page = visit(CleanPage(session))
    expect(page.locator("#message")).not_to_have_class("visible")
    go_on.release(100)
    expect(page.locator("#message")).to_contain_text("Residual-identifier check of the files saved earlier completed.")
    page.locator("#one").click()
    on_file(page, 0)
    page.locator("#skip").click()
    page.keyboard.press("PageUp")
    on_file(page, 0)
    expect(page.locator("#state")).to_contain_text("A copy saved earlier remains in the output folder")


RED = """() => {
  const drawn = document.querySelector("#stage canvas:nth-of-type(2)");
  const copy = new OffscreenCanvas(drawn.width, drawn.height).getContext("2d", { willReadFrequently: true });
  copy.drawImage(drawn, 0, 0);
  const { data } = copy.getImageData(0, 0, drawn.width, drawn.height);
  let red = 0;
  for (let k = 0; k < data.length; k += 4) red += data[k] > 240 && data[k + 1] < 110 && data[k + 3] > 200;
  return red;
}"""  # pixels in the color of the brackets around text that stays


def test_the_page_shows_what_a_click_on_text_would_keep_and_that_it_stays_in_all_frames(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.n_frames > 1)
    item = session.items[i]
    rows, columns = np.nonzero(item.keep)
    x, y = int(columns.mean()), int(rows.mean())
    item.text[x - 60, y - 10, x + 60, y + 10] = [item.n_frames - 1]  # and yet it is black in all frames
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(500)
    (on_text, beside) = on_screen(page, [(x, y), (x, y + 60)])
    page.mouse.move(*beside)
    until(page, lambda: page.evaluate(RED) == 0)
    page.mouse.move(*on_text)
    until(page, lambda: page.evaluate(RED) > 0)
    page.mouse.move(*beside)
    until(page, lambda: page.evaluate(RED) == 0)
    expect(page.locator("#text-how")).not_to_contain_text("all frames")
    page.mouse.click(*on_text)
    expect(page.locator("#text-how")).to_contain_text("Retained text is visible in all frames")
    page.mouse.move(*beside)
    until(page, lambda: page.evaluate(RED) > 0)


def test_a_click_hits_the_text_of_the_frame_on_the_screen_first(visit, raw_scans, tmp_path):
    """Where a video shows one text after the other at the same place, a click once hit the smaller one, unseen."""
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.n_frames > 1)
    item = session.items[i]
    rows, columns = np.nonzero(item.keep)
    x, y = int(columns.mean()), int(rows.mean())
    first, last = (x - 60, y - 10, x + 60, y + 10), (x - 20, y - 9, x + 20, y + 9)
    item.text.update({first: [0], last: [item.n_frames - 1]})
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(500)
    (on_text,) = on_screen(page, [(x, y)])
    for key, number, retained in (("Home", 1, {first}), ("End", item.n_frames, {first, last})):
        page.keyboard.press(key)
        expect(page.locator("#frame-now b")).to_have_text(str(number))
        page.mouse.click(*on_text)
        until(page, lambda retained=retained: set(item.text_that_stays()) == retained)


def test_no_text_is_pointed_at_any_more_after_the_zoom_moved_it_away_from_the_mouse(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 1 and item.area_shape != WHOLE)
    rows, columns = np.nonzero(session.items[i].keep)
    x, y = int(columns.mean()), int(rows.mean())
    session.items[i].text[x - 60, y - 10, x + 60, y + 10] = [0]
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(500)
    page.mouse.move(*on_screen(page, [(x - 50, y)])[0])
    expect(page.locator("#stage")).to_have_attribute("title", "Redacted text. Click to retain")
    for _ in range(6):
        page.keyboard.press("+")
    expect(page.locator("#stage")).to_have_attribute("title", "")
    until(page, lambda: page.evaluate(RED) == 0)


def test_a_click_on_text_keeps_it_and_another_one_makes_it_black(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 1 and item.area_shape != WHOLE)
    item = session.items[i]
    rows, columns = np.nonzero(item.keep)
    x, y = int(columns.mean()), int(rows.mean())
    left, right = (x - 60, y - 10, x - 10, y + 10), (x + 10, y - 10, x + 60, y + 10)
    item.text.update({left: [0], right: [0]})
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    how, both = page.locator("#text-how"), page.locator("#all-text")
    expect(how).to_contain_text("2 text regions")
    page.wait_for_timeout(500)  # until the picture is painted, which has another size than the one before
    assert not item.keep[y, x - 35] and not item.keep[y, x + 35] and item.keep[y, x]

    (on_left, beside) = on_screen(page, [(x - 35, y), (x, y + 60)])
    page.mouse.move(*on_left)
    expect(page.locator("#stage")).to_have_attribute("title", re.compile("Redacted text. Click to retain"))
    page.mouse.click(*on_left)
    expect(how).to_contain_text("1 text region")
    expect(page.locator("#stage")).to_have_attribute("title", re.compile("Retained text. Click to redact"))
    assert item.text_that_stays() == [left] and item.keep[y, x - 35] and not item.keep[y, x + 35]
    page.keyboard.press("Enter")
    until(page, lambda: item.status == APPROVED)

    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(500)
    page.mouse.click(*beside)  # there is no text
    drag(page, [on_left, (on_left[0] + 40, on_left[1])])  # moves the picture
    page.keyboard.press("0")
    page.wait_for_timeout(300)
    assert item.text_that_stays() == [left] and item.status == APPROVED
    page.mouse.click(*on_left)
    expect(how).to_contain_text("2 text regions")
    assert not item.text_that_stays() and item.status == TO_REVIEW
    both.click()
    expect(both).to_have_text("Redact all")
    assert item.text_that_stays() == [left, right]
    both.click()
    expect(both).to_have_text("Retain all")
    assert not item.text_that_stays()


def test_only_text_that_stays_has_brackets_and_a_click_hits_the_smaller_of_two_places(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 1 and item.area_shape != WHOLE)
    item = session.items[i]
    rows, columns = np.nonzero(item.keep)
    x, y = int(columns.mean()), int(rows.mean())
    large, small = (x - 60, y - 40, x + 60, y + 40), (x - 20, y - 10, x + 20, y + 10)
    item.text.update({large: [0], small: [0]})
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    expect(page.locator("#text-how")).to_contain_text("2 text regions")
    page.wait_for_timeout(500)  # until the picture is painted
    assert not page.evaluate(RED)
    page.mouse.click(*on_screen(page, [(x, y)])[0])
    expect(page.locator("#text-how")).to_contain_text("1 text region")
    assert item.text_that_stays() == [small]
    until(page, lambda: page.evaluate(RED))


def test_a_pointed_fan_has_three_corners_and_its_tip_moves_as_one(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page = one_by_one(visit, session)
    i = next(i for i, item in enumerate(session.items) if item.area_shape == POINTED)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    item, corners, tip = session.items[i], page.locator(".corner:visible"), page.get_by_label("Apex of the sector")

    def middle(corner):
        box = corner.bounding_box()
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    expect(corners).to_have_count(3)
    expect(page.locator("#shapes button[aria-pressed=true]")).to_have_text("Sector")
    before, (x, y) = dict(item.corners), middle(tip)
    drag(page, [(x, y), (x + 20, y - 4), (x + 40, y - 8)])
    until(page, lambda: middle(tip) == pytest.approx((x + 40, y - 8), abs=1.5))
    until(page, lambda: item.corners["upper_left"][0] > before["upper_left"][0] + 20)
    assert item.corners["upper_left"] == item.corners["upper_right"]
    expect(corners).to_have_count(3)

    # With a wide top there are four, until one is pushed onto the other
    page.keyboard.press("f")
    expect(corners).to_have_count(4)
    expect(page.locator("#shapes button[aria-pressed=true]")).to_have_text("Curvilinear")
    right, left = page.get_by_label("Upper right corner"), middle(page.get_by_label("Upper left corner"))
    start = middle(right)
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move(*left, steps=5)
    expect(corners).to_have_count(3)  # already while the button is down
    page.mouse.move(*start, steps=5)
    expect(corners).to_have_count(4)  # and it is no trap
    page.mouse.move(*left, steps=5)
    page.mouse.up()
    expect(corners).to_have_count(3)
    until(page, lambda: item.area_shape == POINTED)
    expect(page.locator("#how")).to_contain_text("Drag the apex")

    # The arrow keys do the same, and stay with the corner that is left
    page.keyboard.press("f")
    expect(corners).to_have_count(4)
    page.get_by_label("Upper right corner").focus()
    for _ in range(80):
        if item.area_shape == POINTED:
            break
        page.keyboard.press("Shift+ArrowLeft")
        page.wait_for_timeout(60)
    expect(tip).to_be_focused()
    page.wait_for_timeout(500)  # for the last of these steps
    left, top = item.corners["upper_left"]
    page.keyboard.press("ArrowUp")
    until(page, lambda: item.corners["upper_right"] == pytest.approx((left, top - 1)))


def test_a_late_answer_does_not_move_the_line_back(visit, raw_scans, tmp_path, monkeypatch):
    look = CleanPage.look

    @functools.wraps(look)
    def slow(*args, **values):
        answer = look(*args, **values)
        time.sleep(0.4)  # until long after the corner was let go
        return answer

    monkeypatch.setattr(CleanPage, "look", slow)
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page = one_by_one(visit, session)
    i = next(i for i, item in enumerate(session.items) if item.area_shape == POINTED)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    box = page.get_by_label("Apex of the sector").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    drag(page, [(x, y), (x + 20, y - 4), (x + 40, y - 8)])
    page.wait_for_timeout(1000)
    after = page.get_by_label("Apex of the sector").bounding_box()
    assert (after["x"] - box["x"], after["y"] - box["y"]) == pytest.approx((40, -8), abs=1.5)


def test_a_fan_that_the_scanner_has_cut_off(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.area_shape == POINTED)
    item, (height, width) = session.items[i], session.items[i].shape
    left, right = round(0.4 * width), round(0.6 * width)
    session.set_corners(i, item.corners | {"window_upper_left": (left, 0), "window_lower_right": (right, height - 1)})
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    expect(page.locator("#how")).to_contain_text("truncates this sector")
    page.get_by_label("Apex of the sector").focus()
    page.keyboard.press("ArrowDown")
    until(page, lambda: item.corners["upper_left"][1] != session.items[i]._fan["upper_left"][1])
    assert not item.keep[:, :left].any() and not item.keep[:, right + 1 :].any()
    page.keyboard.press("p")
    until(page, lambda: item.keep[:, :left].any() and item.keep[:, right + 1 :].any())
    expect(page.locator("#how")).not_to_contain_text("truncates")


def test_no_step_is_lost_when_the_keys_are_faster_than_the_computer(visit, raw_scans, tmp_path, monkeypatch):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page, asked, move = one_by_one(visit, session), [], Session.set_corners

    def slow(self, i, corners):
        asked.append(i)
        time.sleep(0.3)
        move(self, i, corners)

    monkeypatch.setattr(Session, "set_corners", slow)
    page.keyboard.press("r")
    until(page, lambda: session.items[0].area_shape == RECTANGLE)
    before = session.items[0].corners["lower_right"]
    page.get_by_label("Lower right corner").focus()
    for _ in range(30):
        page.keyboard.press("ArrowLeft")
    until(page, lambda: session.items[0].corners["lower_right"][0] == pytest.approx(before[0] - 30))
    assert len(asked) <= 4 and session.items[0].corners["lower_right"][1] == before[1]
    # What was asked for about one file is done there, also when the next one is open by then
    for _ in range(5):
        page.keyboard.press("ArrowUp")
    page.keyboard.press("PageDown")
    page.wait_for_selector("body[data-scan='1']")
    others = [item.corners for item in session.items[1:]]
    until(page, lambda: session.items[0].corners["lower_right"][1] == pytest.approx(before[1] - 5))
    assert [item.corners for item in session.items[1:]] == others and set(asked) == {0}


def test_nothing_covers_the_picture_and_only_painted_frames_count(visit, raw_scans, tmp_path):
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    page = one_by_one(visit, session)
    i = next(i for i, item in enumerate(session.items) if item.n_frames > 1)
    open_file(page, i)
    on_file(page, i)
    now = page.locator("#frame-now b")
    page.keyboard.press("Home")  # also stops the video, or the next key would start from a later frame
    page.wait_for_timeout(200)
    expect(now).to_have_text("1")
    page.keyboard.press("ArrowRight")
    expect(now).to_have_text("2")
    page.locator("#timeline").hover()  # explains the frame under the mouse
    for size in ((1000, 600), (1400, 900)):
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.wait_for_timeout(100)
        on_top = page.evaluate("""() => {
          const box = document.querySelector("#stage").getBoundingClientRect(), found = new Set();
          for (let x = box.left + 1; x < box.right; x += 9) for (let y = box.top + 1; y < box.bottom; y += 9) {
            const top = document.elementFromPoint(x, y);
            found.add(top.className === "corner" ? "corner" : top.localName);
          }
          return [...found].sort();
        }""")
        assert on_top == ["button", "canvas"] or on_top == ["canvas", "corner"], on_top

    # The wheel can ask for two frames between two pictures of the screen. The first one is then never to be seen
    page.evaluate("""() => new Promise(done => requestAnimationFrame(async () => {
      const turn = way => document.querySelector("#stage").dispatchEvent(new WheelEvent("wheel", { deltaY: 40 * way }));
      for (const way of [1, -1]) { turn(way); for (let k = 0; k < 20; k++) await null; }
      setTimeout(done, 300);
    }))""")
    expect(now).to_have_text("2")
    # All frames in one picture, one way after the other, and then the video goes on
    for view in ("Max. projection", "Min. projection", "Frame"):
        page.keyboard.press("v")
        expect(page.locator("#views button[aria-pressed=true]")).to_have_text(view)
    expect(page.locator("#play use")).to_have_attribute("href", "icons.svg#pause")
    page.keyboard.press("Space")
    expect(page.locator("#play use")).to_have_attribute("href", "icons.svg#play")


def test_six_files_at_once_and_one_of_them_alone(visit, raw_scans, tmp_path):
    folder, one = tmp_path / "scans", next(raw_scans.rglob("*.png"))
    folder.mkdir()
    for n in range(8):
        shutil.copy(one, folder / f"{n}.png")
    cv2.imwrite(str(folder / "1.png"), np.zeros((300, 400), np.uint8))  # no scan
    session = load_files(folder)
    page = visit(CleanPage(session), size=(1200, 700))
    large, state, places = page.locator("#approve"), page.locator("#state"), set()
    tiles = page.locator(".tile")

    def shows(*numbers):
        page.wait_for_selector(f"body.several[data-group='{' '.join(map(str, numbers))}']")
        page.wait_for_timeout(300)
        places.add(tuple(large.bounding_box().values()))

    def approved():
        return [i for i, item in enumerate(session.items) if item.status == APPROVED]

    shows(0, 1, 2, 3, 4, 5)
    expect(tiles).to_have_count(6)
    expect(large).to_have_text("Approve all 5")
    expect(tiles.nth(1)).to_contain_text("region required")
    yellow = """() => [...document.querySelectorAll(".tile canvas")].map(canvas => {
      const copy = document.createElement("canvas");
      [copy.width, copy.height] = [canvas.width, canvas.height];
      const context = copy.getContext("2d");
      context.drawImage(canvas, 0, 0);
      const all = context.getImageData(0, 0, copy.width, copy.height).data;
      let yellow = 0;
      for (let k = 0; k < all.length; k += 4) if (all[k] > 200 && all[k + 1] > 150 && all[k + 2] < 120) yellow++;
      return yellow;
    })"""
    assert not any(page.evaluate(yellow))  # the new files have no line
    page.keyboard.press("b")  # and beside them the originals
    until(page, lambda: any(page.evaluate(yellow)))
    drawn = page.evaluate(yellow)
    assert drawn[1] == 0 and min(drawn[:1] + drawn[2:]) > 100  # the line around the part that is kept
    page.locator("#sides [data-side=result]").click()
    until(page, lambda: not any(page.evaluate(yellow)))

    # One of them needs a correction: it is opened alone, and afterwards the six are there again
    page.keyboard.press("3")
    page.wait_for_selector("body:not(.several)[data-scan='2']")
    page.wait_for_timeout(300)
    page.keyboard.press("Escape")
    shows(0, 1, 2, 3, 4, 5)
    tiles.nth(2).get_by_text("Open", exact=True).click()
    page.wait_for_selector("body:not(.several)")
    page.wait_for_timeout(300)
    page.keyboard.press("r")
    until(page, lambda: session.items[2].area_shape == RECTANGLE)
    page.wait_for_timeout(300)  # the new line has to be seen before an approval counts
    page.keyboard.press("Enter")
    shows(0, 1, 2, 3, 4, 5)
    assert approved() == [2]
    expect(tiles.nth(2)).to_contain_text("approved")
    expect(large).to_have_text("Approve all 4")

    # The others at once. What has no area yet comes again at the end. Back takes back what was approved together
    tiles.nth(5).get_by_text("Skip").click()
    until(page, lambda: session.items[5].status == SKIPPED)
    page.keyboard.press("Enter")
    shows(6, 7, 1)
    assert approved() == [0, 2, 3, 4]
    page.keyboard.press("Backspace")
    shows(0, 3, 4, 6, 7, 1)
    assert approved() == [2]
    page.keyboard.press("Enter")
    shows(1)
    assert approved() == [0, 2, 3, 4, 6, 7]
    expect(large).to_be_disabled()
    page.keyboard.press("PageUp")  # to look at them once more
    shows(0)
    page.keyboard.press("PageDown")
    shows(1, 2, 3, 4, 5, 6)
    page.keyboard.press("1")
    page.wait_for_selector("body:not(.several)[data-scan='1']")
    page.wait_for_timeout(300)
    page.keyboard.press("w")
    until(page, lambda: session.items[1].area_shape == WHOLE)
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: session.items[1].status == APPROVED)
    expect(state).to_contain_text("All files are reviewed")
    expect(large).to_have_text("Save copies")
    assert len(places) == 1, "the button has moved"


class InOrder:
    """Lets the files of a folder be opened in their order, as many as were released, however busy the computer is."""

    def __init__(self, monkeypatch):
        self.allowed, self.changed, really = 0, threading.Condition(), deidentify._open

        def slow_open(path, kind, number, *more):
            with self.changed:
                assert self.changed.wait_for(lambda: number <= self.allowed, timeout=60)
            return really(path, kind, number, *more)

        monkeypatch.setattr(deidentify, "_open", slow_open)

    def release(self, more: int = 1) -> None:
        with self.changed:
            self.allowed += more
            self.changed.notify_all()


@pytest.fixture
def opened_again(visit, raw_scans, tmp_path, monkeypatch):
    """Opens nine files again of which the first `approved` were approved before. Gives the page with the first one, and
    what lets through the others."""

    def reopen(approved: int):
        folder, one = tmp_path / "scans", next(raw_scans.rglob("*.png"))
        folder.mkdir()
        for n in range(9):
            shutil.copy(one, folder / f"{n}.png")
        before = load_files(folder)
        before.remember_decisions()
        before.approve(*range(approved))
        opens = InOrder(monkeypatch)
        opens.release()
        page = visit(start.StartPage(folder))
        choose(page, folder)
        page.wait_for_selector("body[data-group='0']")
        return page, opens

    return reopen


def test_a_reviewed_folder_is_opened_again_on_a_slow_computer(opened_again):
    """The first files are on the screen before the others are there. Those take the places that are still empty."""
    page, opens = opened_again(approved=9)
    opens.release(2)
    page.wait_for_selector("body[data-group='0 1 2']")
    opens.release(6)
    page.wait_for_selector("body[data-group='0 1 2 3 4 5']")
    expect(page.locator(".tile")).to_have_count(6)
    expect(page.locator("#state")).to_contain_text("All files are reviewed")


def test_what_is_left_to_review_opens_as_soon_as_it_is_there(opened_again):
    page, opens = opened_again(approved=4)
    expect(page.locator("#state")).to_contain_text("The next file opens automatically")
    opens.release(3)
    page.wait_for_selector("body[data-group='0 1 2 3']")
    opens.release(5)
    page.wait_for_selector("body[data-group='4 5 6 7 8']")
    page.wait_for_timeout(300)
    page.keyboard.press("PageUp")  # somebody who looks at the others again stays there
    page.wait_for_selector("body[data-group='0 1 2 3']")
    page.wait_for_timeout(1000)
    page.wait_for_selector("body[data-group='0 1 2 3']")


@pytest.mark.parametrize("one", (False, True))
def test_saving_right_after_the_last_approval_on_a_slow_computer(visit, raw_scans, monkeypatch, one):
    """The question of what to save must not overtake the approval, or the last files would be missing."""
    really = CleanPage._approve

    def slowly(page_of_app, asked):
        time.sleep(1)
        return really(page_of_app, asked)

    session = load_files(raw_scans)
    page = one_by_one(visit, session) if one else visit(CleanPage(session))
    if one:
        for i in range(1, len(session.items)):
            session.skip(i)
        page.reload()
        page.wait_for_selector("body[data-group]")
        page.keyboard.press("1")
        page.wait_for_selector("body[data-scan='0']:not(.several)")
    else:
        page.wait_for_selector("body[data-group='0 1 2 3']")
    monkeypatch.setattr(CleanPage, "_approve", slowly)
    page.wait_for_timeout(900)
    page.keyboard.press("Enter")
    page.wait_for_timeout(200)
    page.keyboard.press("Enter")  # a second press while the first one is under way asks for nothing
    page.locator("#save").click()
    expect(page.locator("#saving-yes")).to_be_enabled()
    expect(page.locator("#saving-what")).to_contain_text(
        "1 approved file will" if one else f"{len(session.items)} approved files will"
    )


def test_the_last_copy_can_be_taken_away_again(visit, raw_scans, tmp_path):
    """Somebody finds a name in the only copy after saving it. Without any approved file, nothing could be saved, and
    the copy stayed in the folder that is shared."""
    (tmp_path / "scans").mkdir()
    shutil.copy(next(raw_scans.rglob("*.dcm")), tmp_path / "scans" / "a.dcm")
    session = load_files(tmp_path / "scans")
    page, copies = visit(CleanPage(session)), tmp_path / "clean_files"
    on_file(page, 0)
    page.keyboard.press("Enter")
    expect(page.locator("#state")).to_contain_text("Approved")
    page.locator("#save").click()
    page.locator("#saving-yes").click()
    page.locator("#go-back").click()
    assert len(list(copies.glob("*.dcm"))) == 1
    expect(page.locator("#state")).not_to_contain_text("remains in the output folder")
    page.locator("#skip").click()
    expect(page.locator("#state")).to_contain_text("A copy saved earlier remains in the output folder")
    page.locator("#save").click()
    expect(page.locator("#saving-not")).to_contain_text("removed from the output folder: 1 earlier copy")
    page.locator("#saving-yes").click()
    expect(page.locator("#saved-text")).to_contain_text("1 file of an earlier export was removed")
    page.locator("#go-back").click()
    assert not list(copies.glob("*.dcm"))
    expect(page.locator("#state")).not_to_contain_text("remains in the output folder")


def test_looking_at_the_first_file_while_the_others_are_opened(visit, raw_scans, tmp_path, monkeypatch):
    visit.expected = "ERR_FAILED"  # what the browser says while the computer sleeps
    folder = shutil.copytree(raw_scans, tmp_path / "scans")
    search, really_search = threading.Semaphore(0), deidentify.text_in_frames  # so many searches are let through

    def slow_search(*asked):
        assert search.acquire(timeout=60)
        return really_search(*asked)

    page_of_app = start.StartPage(folder)
    page = visit(page_of_app)
    monkeypatch.setattr(deidentify, "text_in_frames", slow_search)
    opens = InOrder(monkeypatch)
    many = len([path for path in folder.rglob("*") if path.is_file()])
    opens.release()
    choose(page, folder)
    page.wait_for_selector("body[data-group='0']")
    page.keyboard.press("g")
    page.wait_for_selector("body[data-scan='0']")
    session = page_of_app.server.page.session
    expect(page.locator("#coming")).to_contain_text(f"{many - 1} files pending")
    expect(page.locator("#scan-name")).to_contain_text(f"1 of {many}")
    expect(page.locator("#scan-after")).to_be_disabled()
    expect(page.locator("#far")).to_have_text(f"{many} of {many} to review")
    expect(page.locator("#text-how")).to_contain_text("Text detection in progress")

    # Nobody has to wait for the search, only for saving
    expect(page.locator("#save")).to_be_disabled()
    page.wait_for_timeout(250)
    page.keyboard.press("Enter")
    until(page, lambda: session.items[0].status == APPROVED)
    expect(page.locator("#state")).to_contain_text("The next file opens automatically")
    expect(page.locator("#approve")).to_be_disabled()

    # The search ends. What it finds becomes black, and the decision stays
    search.release()
    expect(page.locator("#text-how")).not_to_contain_text("Text detection in progress")
    if session.items[0].text_inside():
        expect(page.locator("#all-text")).to_be_visible()
    assert session.items[0].status == APPROVED

    # The next one arrives and is opened by itself, even if the computer has slept, and so is the end of the list
    page.route("**/news/*", lambda route: route.abort())
    page.wait_for_timeout(1000)
    page.unroute("**/news/*")
    opens.release()
    page.wait_for_selector("body[data-scan='1']")
    expect(page.locator("#scan-after")).to_be_disabled()
    opens.release(many)
    expect(page.locator("#scan-after")).to_be_enabled()
    approve_at = page.locator("#approve").bounding_box()
    search.release(many)
    expect(page.locator("#text-how")).not_to_contain_text("Text detection in progress")
    assert page.locator("#approve").bounding_box() == approve_at  # nothing moves under the mouse
    expect(page.locator("#coming")).to_be_hidden()
    expect(page.locator("#scan-name")).to_contain_text(f"of {len(session.items)}")
    for i, item in enumerate(session.items[1:], 1):
        on_file(page, i)
        page.keyboard.press("s")
        until(page, lambda item=item: item.status == SKIPPED)
    expect(page.locator("#state")).to_contain_text("All files are reviewed")
    expect(page.locator("#far")).to_have_text("all reviewed")
    expect(page.locator("#approve")).to_have_text("Save copies")


def test_a_warning_is_there_also_among_several_files(visit, tmp_path):
    folder = tmp_path / "scans"
    folder.mkdir()
    for name, darker in (("a", 1), ("b", 30)):
        frames = synthetic.gallbladder().frames[:1] // darker
        synthetic.write_dicom(folder / f"{name}.dcm", frames, "A", name, "19500101", "F")
    session = load_files(folder)
    session.items[0]._notes.append(NO_RATE)  # nothing that bears on the decision
    page = visit(CleanPage(session))
    page.wait_for_selector("body.several[data-group='0 1']")
    expect(page.locator(".tile").nth(1)).to_contain_text("almost black, so burned-in identifiers cannot be ruled out")
    expect(page.locator(".tile .note:visible")).to_have_count(1)


def test_six_files_stand_in_the_order_of_their_numbers(visit, raw_scans):
    """Also if somebody comes from a later one, after which the earlier ones wait."""
    page = one_by_one(visit, load_files(raw_scans))
    open_file(page, 2)
    page.wait_for_selector("body[data-scan='2']")
    page.keyboard.press("g")
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    expect(page.locator("#scan-name")).to_have_text("1 to 4 of 4")


def test_videos_play_among_several_files(visit, raw_scans):
    session = load_files(raw_scans)
    page = visit(CleanPage(session))
    number = next(i for i, item in enumerate(session.items) if item.n_frames == 32)
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    changes = """n => new Promise(done => {
      const canvas = document.querySelectorAll(".tile canvas")[n], seen = new Set(), start = performance.now();
      const look = () => {
        seen.add(canvas.toDataURL());
        performance.now() - start < 1000 ? setTimeout(look, 40) : done(seen.size);
      };
      look();
    })"""
    moves, picture = (
        lambda n: page.evaluate(changes, n) > 1,
        session.items.index(next(i for i in session.items if i.n_frames == 1)),
    )
    until(page, lambda: moves(number))
    assert not moves(picture)
    expect(page.locator(".tile").nth(number)).to_contain_text("32 frames")
    expect(page.locator(".tile").nth(picture)).to_contain_text("image")
    page.keyboard.press("Space")  # all frames in one picture
    expect(page.locator("#still")).to_have_attribute("aria-pressed", "true")
    assert not moves(number)
    page.locator("#moving").click()
    assert moves(number)

    # One file alone, and back
    page.keyboard.press(str(number + 1))
    page.wait_for_selector(f"body:not(.several)[data-scan='{number}']")
    expect(page.locator("#how-moving")).to_be_hidden()
    page.keyboard.press("Escape")
    page.wait_for_selector("body.several")
    until(page, lambda: moves(number))


def test_all_images_of_a_folder_at_once(visit, tmp_path):
    rng = np.random.default_rng(0)
    for name, number in (("liver", 30), ("nerve", 20)):
        (tmp_path / name / "images").mkdir(parents=True)
        for i in range(number):
            picture = rng.integers(40, 90, (60, 80), np.uint8)
            cv2.imwrite(str(tmp_path / name / "images" / f"patient{i:02d}.png"), picture)
    (tmp_path / "nerve" / "images" / "patient19.png").write_bytes(b"\x89PNG\r\n\x1a\nnothing more")
    visit.expected = "400"  # the damaged file
    page = visit(start.StartPage(tmp_path))
    expect(page.locator("#view")).to_be_hidden()
    page.locator("#from").fill(str(tmp_path))
    page.locator("#from").press("Tab")
    page.get_by_role("button", name="View all images").click()
    expect(page.locator("#grid-count")).to_have_text("50 images")
    expect(page.locator("#images-there h3")).to_have_text(
        [re.compile("^liver.*30"), re.compile(r"^folder 2 \(\*\*\*\).*20")]
    )
    tiles = page.locator("#images-there button")
    expect(tiles).to_have_count(50)
    assert missing_room(page) <= 0  # so many fit on this screen, and are on it at once
    expect(tiles.last).to_have_class("unreadable")

    # Every image can be seen large, without the name of its file
    tiles.nth(29).click()
    expect(page.locator("#one-name")).not_to_contain_text("patient")
    large = page.locator("#one-image")
    until(page, lambda: large.evaluate("image => image.complete && image.naturalWidth > 0"))
    page.keyboard.press("ArrowRight")
    expect(page.locator("#one-number")).to_have_text("31 of 50")
    expect(page.locator("#one-playing")).to_be_hidden()
    page.keyboard.press("Escape")
    expect(page.locator("#one-of-them")).to_be_hidden()
    expect(tiles.nth(30)).to_be_focused()  # where one was
    page.locator("#image-size").fill("400")
    assert tiles.first.bounding_box()["width"] >= 400
    page.keyboard.press("Escape")
    expect(page.locator("#all-of-them")).to_be_hidden()
    expect(page.locator("#from")).to_have_value(str(tmp_path))


def missing_room(page):
    return page.locator("#images-there").evaluate("box => box.scrollHeight - box.clientHeight")


@pytest.mark.parametrize("size", [(1600, 950), (1280, 700), (1920, 1080)])
def test_the_images_are_as_large_as_the_screen_allows(visit, tmp_path, size):
    for i in range(42):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((60, 80), 90, np.uint8))
    page = visit(start.StartPage(tmp_path), size)
    page.locator("#from").fill(str(tmp_path))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    expect(page.locator("#images-there button")).to_have_count(42)
    assert missing_room(page) <= 0
    chosen = int(page.locator("#image-size").input_value())
    page.locator("#image-size").fill(str(chosen + 30))
    assert missing_room(page) > 0


def test_more_images_than_the_screen_holds_are_not_tiny(visit, tmp_path):
    for i in range(150):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((6, 8), 90, np.uint8))
    page = visit(start.StartPage(tmp_path), (1280, 700))
    page.locator("#from").fill(str(tmp_path))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    expect(page.locator("#images-there button")).to_have_count(150)
    assert missing_room(page) > 0 and page.locator("#images-there button").first.bounding_box()["width"] >= 180


def test_original_scans_at_a_glance_without_their_names(visit, raw_scans):
    page = visit(start.StartPage(raw_scans))
    page.locator("#from").fill(str(raw_scans))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    expect(page.locator("#images-there button")).to_have_count(4)
    expect(page.locator("#all-of-them .outlined")).to_be_hidden()
    assert "echo" not in page.locator("#images-there").inner_html()
    for i in range(4):
        page.locator("#images-there button").nth(i).click()
        expect(page.locator("#one-number")).to_have_text(f"{i + 1} of 4")
        page.wait_for_timeout(200)
        if page.locator("#one-playing").is_visible():
            before = page.locator("#one-frame").input_value()
            until(page, lambda before=before: page.locator("#one-frame").input_value() != before)  # it plays
            page.keyboard.press("Space")  # stops it, and does not press the arrow that has the focus
            stopped = page.locator("#one-frame").input_value()
            page.wait_for_timeout(300)
            assert page.locator("#one-frame").input_value() == stopped
            page.locator("#one-frame").fill("0")
            expect(page.locator("#one-frame-number")).to_contain_text("Frame 1 of")
        page.locator("#one-of-them").get_by_role("button", name="Close").click()


@pytest.mark.parametrize("answer", ["chosen", "closed", "failed", "none"])
def test_a_folder_is_chosen_in_the_window_of_the_system(visit, raw_scans, tmp_path, monkeypatch, answer):
    """The window itself is a program that only waits here, so that none opens on the screen."""
    says = {"chosen": f"import time; time.sleep(0.8); print({str(raw_scans)!r})", "failed": "import sys; sys.exit(3)"}
    says["closed"] = "import sys, time; time.sleep(0.8); sys.exit(1)"
    opened = []

    def window(title, folder):
        if answer == "none":  # as on a computer that is used over the network
            return None
        opened.append(folder_window.FolderWindow([sys.executable, "-c", says[answer]]))
        return opened[-1]

    monkeypatch.setattr(folder_window, "ask", window)
    page = visit(start.StartPage(tmp_path))
    page.locator("[data-for=from]").click()
    until(page, lambda: answer == "none" or opened)
    expect(page.locator("dialog[open]")).to_have_count(0)  # nothing lies over the page while the window is open
    if opened:
        opened[0]._process.wait(20)
        page.wait_for_timeout(300)
    if answer in ("failed", "none"):  # the path can still be entered
        expect(page.locator("#message")).to_contain_text("Enter the path")
        page.locator("#from").fill(str(raw_scans))
        page.locator("#from").press("Tab")
        expect(page.locator("#found")).to_contain_text("2 DICOM files")
    expect(page.locator("#from")).to_have_value("" if answer == "closed" else str(raw_scans))


def test_a_second_click_opens_a_new_window_and_only_that_one_counts(visit, raw_scans, tmp_path, monkeypatch):
    codes = ["import time; time.sleep(60)", f"import time; time.sleep(1); print({str(raw_scans)!r})"]
    opened = []

    def window(title, folder):
        opened.append(folder_window.FolderWindow([sys.executable, "-c", codes[len(opened)]]))
        return opened[-1]

    monkeypatch.setattr(folder_window, "ask", window)
    page = visit(start.StartPage(tmp_path))
    page.locator("[data-for=to]").click()
    until(page, lambda: len(opened) == 1)
    page.locator("[data-for=from]").click()
    expect(page.locator("#from")).to_have_value(str(raw_scans))
    assert opened[0]._process.poll() is not None  # no window is left behind
    expect(page.locator("#to")).to_have_value(str(raw_scans.parent / "clean_files"))
    expect(page.locator("#message")).not_to_have_class("visible")


def test_a_picture_that_arrives_too_late_is_closed(visit, tmp_path):
    """Pictures of a recording that is no longer on the screen would fill the memory."""
    page = visit(start.StartPage(tmp_path))
    late_is_closed, now_is_open = page.evaluate("""async () => {
      const { Viewer } = await import(new URL("viewer.js", document.baseURI));
      const made = [], real = createImageBitmap, answers = {};
      window.createImageBitmap = async blob => { const bitmap = await real(blob); made.push(bitmap); return bitmap; };
      window.fetch = address => new Promise(done => (answers[address] = done));
      const canvas = new OffscreenCanvas(8, 8);
      canvas.getContext("2d");
      const picture = await canvas.convertToBlob();
      const viewer = new Viewer(document.body.appendChild(document.createElement("div")),
        { paint() {}, shown() {}, played() {} });
      const recording = name => ({ frames: 1, width: 8, height: 8, fps: 1, address: () => name });
      const first = viewer.open(recording("first")), second = viewer.open(recording("second"));
      answers.second(new Response(picture)); await second;
      answers.first(new Response(picture)); await first;
      return [made[1].width === 0, made[0].width === 8 && viewer.bitmap === made[0]]; // a closed one has no size
    }""")
    assert late_is_closed and now_is_open


def test_the_first_file_can_arrive_in_an_open_overview(visit, tmp_path):
    visit.expected = "404"  # the made-up file has no picture
    page = visit(start.StartPage(tmp_path))
    number = page.evaluate("""async () => {
      const { Overview } = await import(new URL("overview.js", document.baseURI));
      const files = [], overview = new Overview(files, () => {});
      overview.show(0, 1);
      files.push({ old: "file 1", status: "to review", shape: "Rectangle", drawn: 0 });
      overview.update([0], 0);
      return document.querySelectorAll("#images-there button").length;
    }""")
    assert number == 1


def test_an_empty_or_earlier_folder_becomes_the_output_folder_itself(visit, raw_scans, tmp_path, monkeypatch):
    """Whoever makes a new folder in the window wants the results in it, and not in another folder inside."""
    (tmp_path / "results").mkdir()
    (tmp_path / "full" / "something").mkdir(parents=True)
    (tmp_path / "earlier").mkdir()
    (tmp_path / "earlier" / "patients.csv").touch()  # from an earlier run
    chosen = []
    monkeypatch.setattr(
        folder_window,
        "ask",
        lambda title, folder: folder_window.FolderWindow([sys.executable, "-c", f"print({str(chosen[-1])!r})"]),
    )
    page = visit(start.StartPage(tmp_path))
    for button, folder, field, expected in (
        ("from", raw_scans, "#from", raw_scans),
        ("to", tmp_path / "results", "#to", tmp_path / "results"),
        ("to", tmp_path / "full", "#to", tmp_path / "full" / "clean_files"),
        ("to", tmp_path / "earlier", "#to", tmp_path / "earlier"),
    ):
        chosen.append(folder)
        page.locator(f"[data-for={button}]").click()
        expect(page.locator(field)).to_have_value(str(expected))


def test_all_files_of_the_deidentification_at_once(visit, raw_scans, tmp_path):
    """An area that is wrong stands out among all others, and a click leads to it."""
    folder = shutil.copytree(raw_scans, tmp_path / "scans")
    session = load_files(folder)
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group='0 1 2 3']")
    until(page, lambda: page.locator("#coming").is_hidden())
    page.keyboard.press("a")
    tiles = page.locator("#images-there button")
    expect(tiles).to_have_count(4)
    expect(page.locator("#grid-count")).to_have_text("4 files")
    assert not any(name in page.locator("#all-of-them").inner_html() for name in ("echo", "TESTCASE"))
    yellow = """image => { const c = document.createElement("canvas"); [c.width, c.height] = [200, 150];
      const at = c.getContext("2d"); at.drawImage(image, 0, 0, 200, 150);
      const p = at.getImageData(0, 0, 200, 150).data; let n = 0;
      for (let i = 0; i < p.length; i += 4) n += p[i] - p[i + 2] > 70 && p[i + 1] - p[i + 2] > 40; return n; }"""
    for i in range(4):
        image = tiles.nth(i).locator("img")
        until(page, lambda image=image: image.evaluate("image => image.complete"))
        assert image.evaluate(yellow) > 30
    page.keyboard.press("Enter")  # nothing is approved here: this opens the file that has the focus
    page.wait_for_selector("body[data-scan='0']:not(.several)")
    assert all(item.status == TO_REVIEW for item in session.items)

    # What is decided or changed is to be seen the next time
    before = session.items[0].corners
    page.keyboard.press("r")
    until(page, lambda: session.items[0].corners != before)
    page.wait_for_timeout(300)
    press_until(page, "s", lambda: session.items[0].status == SKIPPED)
    page.locator("#all").click()
    expect(page.locator("#grid-count")).to_have_text("4 files, 1 skipped")
    expect(tiles.first).to_contain_text("Skipped")
    tiles.nth(2).click()
    page.wait_for_selector("body[data-scan='2']:not(.several)")
    expect(page.locator("#all-of-them")).to_be_hidden()
    page.keyboard.press("Escape")  # back to the six files
    page.wait_for_selector("body.several")


def test_all_files_are_as_large_as_the_slider_says(visit, raw_scans):
    """Every image is a button, and the buttons of this page have a height of their own: all images once had it, too."""
    page = visit(CleanPage(load_files(raw_scans)))
    page.wait_for_selector("body[data-group='0 1 2 3']")
    page.keyboard.press("a")
    slider, image = page.locator("#image-size"), page.locator("#images-there button").first
    for size in (int(slider.input_value()), 100, 400):
        slider.fill(str(size))
        box = image.bounding_box()
        assert box["width"] >= size >= 100 and box["height"] == pytest.approx(box["width"] * 3 / 4, abs=1)


def test_files_that_arrive_later_join_the_overview(visit, raw_scans, tmp_path, monkeypatch):
    folder, opens = shutil.copytree(raw_scans, tmp_path / "scans"), InOrder(monkeypatch)
    opens.release(2)
    page = visit(start.StartPage(folder))
    choose(page, folder)
    page.wait_for_selector("body[data-group='0 1']")
    page.locator("#all").click()
    expect(page.locator("#images-there button")).to_have_count(2)
    expect(page.locator("#grid-count")).to_have_text("2 of 4 files opened")
    opens.release(2)
    expect(page.locator("#images-there button")).to_have_count(4)
    expect(page.locator("#grid-count")).to_have_text("4 files")
    page.locator("#images-there button").nth(3).click()
    page.wait_for_selector("body[data-scan='3']:not(.several)")


@pytest.mark.parametrize("which", ["start", "clean"])
@pytest.mark.parametrize("browser_is", ["usual", "slow", "without scripts", "too old for the scripts"])
def test_a_browser_that_cannot_run_the_scripts_says_so_and_no_other_does(
    browser_is, which, browser, raw_scans, tmp_path
):
    """Otherwise the page shows buttons that do nothing, and no word about it."""
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    server = Server(start.StartPage(tmp_path) if which == "start" else CleanPage(load_files(scans)))
    context = browser.new_context(java_script_enabled=browser_is != "without scripts")
    try:
        page = context.new_page()
        if browser_is == "too old for the scripts":  # as with a word of the language that it does not know
            page.route("**/common.js", lambda route: route.fulfill(content_type="text/javascript", body="let a = ;"))
        if browser_is == "slow":
            page.route("**/common.js", lambda route: time.sleep(1) or route.continue_())
        page.goto(server.url)
        shown = page.locator(".no-scripts:visible")
        if browser_is in ("usual", "slow"):
            page.wait_for_selector("body[data-ready]")
            expect(page.locator("p.no-scripts")).to_have_count(0)  # it is never taken away, so it was never there
            expect(shown).to_have_count(0)
        else:
            expect(shown).to_have_count(1)
            # Asked in the page, because Playwright takes the text of every <noscript> as empty
            assert "needs JavaScript and a current version" in shown.evaluate("element => element.textContent")
            assert shown.bounding_box()["y"] == 0 and shown.bounding_box()["height"] > 20
    finally:
        context.close()
        server.stop()
