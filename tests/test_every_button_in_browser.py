"""Every button, slider and key of the pages does what it says.

Whether the program then works out the right thing is tested elsewhere, without a browser.
"""

import re
import shutil
import time

import pytest

from in_browser import SCALE, expect, on_file, one_by_one, until
from ultrasound_deidentification._slicer.dicom_header import OPTIONS
from ultrasound_deidentification.app import gallery
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.deidentify import (
    APPROVED,
    FAN,
    POINTED,
    RECTANGLE,
    SKIPPED,
    TO_REVIEW,
    WHOLE,
    load_files,
)

SUM = """([canvas, channel]) => {
  const from = document.querySelectorAll("#stage canvas")[canvas], copy = document.createElement("canvas");
  [copy.width, copy.height] = [from.width, from.height];
  const context = copy.getContext("2d", { willReadFrequently: true });
  context.drawImage(from, 0, 0);
  const { data } = context.getImageData(0, 0, copy.width, copy.height);
  let sum = 0;
  for (let at = channel; at < data.length; at += 4) sum += data[at];
  return sum / data.length * 4;
}"""
VIDEO = 1  # of the made-up scans, this one has 32 frames


@pytest.fixture
def session(raw_scans, tmp_path):
    return load_files(shutil.copytree(raw_scans, tmp_path / "scans"))


def light(page):
    """How bright the picture is on the screen, 0 to 255."""
    return page.evaluate(SUM, [0, 0])


def drawn(page):
    """How much is drawn on top of the picture."""
    return page.evaluate(SUM, [1, 3])


def slide(page, name, value):
    page.locator(name).evaluate(
        "(each, value) => { each.value = value; each.dispatchEvent(new Event('input')); }", value
    )


def frame(page):
    return int(page.locator("#frame-now b").text_content())


def frames_in_a_while(page):
    """How many frames the video goes on in half a second. It starts again after the last one."""
    before = frame(page)
    page.wait_for_timeout(500)  # at double speed, less than the whole video
    return (frame(page) - before) % 32


def test_frames_and_views_of_a_video_in_the_deidentification(visit, session):
    page = one_by_one(visit, session)
    on_file(page, 0)
    expect(page.locator("#scan-before")).to_be_disabled()
    page.locator("#scan-after").click()
    on_file(page, VIDEO)
    page.locator("#scan-before").click()
    on_file(page, 0)
    page.locator("#scan-after").click()
    on_file(page, VIDEO)
    now, sign = page.locator("#frame-now b"), page.locator("#play use")
    expect(sign).to_have_attribute("href", "icons.svg#pause")
    page.locator("#speed").select_option("0.25")
    slow = frames_in_a_while(page)
    page.locator("#speed").select_option("2")
    assert frames_in_a_while(page) > 2 * slow > 0
    page.locator("#play").click()
    expect(sign).to_have_attribute("href", "icons.svg#play")
    page.wait_for_timeout(100)  # the last frame is still on its way to the screen
    stopped = frame(page)
    page.wait_for_timeout(300)
    assert frame(page) == stopped
    page.locator("#play").click()
    expect(sign).to_have_attribute("href", "icons.svg#pause")

    for key, shown in {"End": 32, "ArrowLeft": 31, "Home": 1, "ArrowRight": 2}.items():
        page.keyboard.press(key)
        expect(now).to_have_text(str(shown))
    expect(sign).to_have_attribute("href", "icons.svg#play")  # these keys stop it
    box = page.locator("#timeline").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.75, box["y"] + box["height"] / 2)
    until(page, lambda: 20 < frame(page) < 28)

    # All frames in one picture: the brightest values, and the darkest ones with a stronger contrast
    views = page.locator("#views button")
    one = light(page)
    for button, is_right in (
        (1, lambda now: now > one + 1),
        (2, lambda now: abs(now - one) > 1),
        (0, lambda now: now == one),
    ):
        views.nth(button).click()
        until(page, lambda is_right=is_right: is_right(light(page)))
        expect(page.locator("#views button[aria-pressed=true]")).to_have_text(views.nth(button).text_content())


def test_shapes_and_light_and_zoom_in_the_deidentification(visit, session):
    page, item = one_by_one(visit, session), session.items[0]
    on_file(page, 0)
    for what in ("#region", "#light"):
        expect(page.locator(what)).to_be_hidden()
        page.locator(f"{what}-edit").click()
    for shape in (POINTED, RECTANGLE, WHOLE, FAN):
        page.locator(f"#shapes [data-shape='{shape}']").click()
        until(page, lambda shape=shape: item.area_shape == shape)
        expect(page.locator("#shapes button[aria-pressed=true]")).to_have_attribute("data-shape", shape)
    assert all(item.status == TO_REVIEW for item in session.items)

    picture = page.locator("#stage canvas").first
    slide(page, "#brightness", 2)
    slide(page, "#contrast", 0.5)
    expect(picture).to_have_css("filter", "brightness(2) contrast(0.5)")
    slide(page, "#brightness", 1)
    slide(page, "#contrast", 1)
    page.locator("#faint").click()
    expect(picture).to_have_css("filter", re.compile("#faint-text"))
    page.keyboard.press("t")
    expect(picture).to_have_css("filter", "brightness(1) contrast(1)")

    whole = page.evaluate(SCALE)
    for keys, zoom in (("+", 1.25), ("+=", 1.25**2), ("++-", 1.25)):
        for key in keys:
            page.keyboard.press(key)
        until(page, lambda zoom=zoom: page.evaluate(SCALE) == pytest.approx(whole * zoom))
        page.locator("#fit-alone").click() if zoom > 1.3 else page.keyboard.press("0")
        until(page, lambda: page.evaluate(SCALE) == pytest.approx(whole))


def test_two_fingers_zoom_into_the_picture(visit, session):
    page = one_by_one(visit, session)
    if page.context.browser.browser_type.name != "chromium":
        pytest.skip("only Chromium lets a test put two fingers on the screen")
    on_file(page, 0)
    until(page, lambda: page.evaluate(SCALE) > 0)
    whole, box = page.evaluate(SCALE), page.locator("#stage").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    touch = page.context.new_cdp_session(page)
    for kind, apart in (("touchStart", 40), ("touchMove", 60), ("touchMove", 80), ("touchMove", 120), ("touchEnd", 0)):
        fingers = [{"x": x + side * apart, "y": y, "id": side + 1} for side in (-1, 1)] if apart else []
        touch.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": fingers})
    until(page, lambda: page.evaluate(SCALE) == pytest.approx(3 * whole, rel=0.02))
    page.keyboard.press("0")
    until(page, lambda: page.evaluate(SCALE) == pytest.approx(whole))


def test_decisions_with_the_mouse(visit, session, tmp_path):
    page, status = one_by_one(visit, session), lambda: [item.status for item in session.items]
    on_file(page, 0)
    page.locator("#skip").click()
    on_file(page, 1)
    page.locator("#approve").click()
    on_file(page, 2)
    assert status() == [SKIPPED, APPROVED, TO_REVIEW, TO_REVIEW]
    page.locator("#back").click()
    on_file(page, 1)
    page.locator("#back").click()
    on_file(page, 0)
    assert status() == [TO_REVIEW] * 4
    expect(page.locator("#back")).to_be_disabled()

    # One file, all of them, and small pictures of all of them
    page.locator("#six").click()
    page.wait_for_selector("body.several[data-group='0 1 2 3']")
    page.locator("#still").click()
    expect(page.locator("#still")).to_have_attribute("aria-pressed", "true")
    page.locator("#moving").click()
    expect(page.locator("#moving")).to_have_attribute("aria-pressed", "true")
    page.locator("#several .picture").nth(2).click()
    on_file(page, 2)
    page.keyboard.press("Escape")
    page.wait_for_selector("body.several")
    page.locator("#one").click()
    page.wait_for_selector("body:not(.several)")
    on_file(page, 0)
    page.locator("#all").click()
    page.locator("#images-there button").nth(3).click()
    on_file(page, 3)

    # Nothing is saved without a yes
    page.locator("#save").click()
    page.locator("#saving-no").click()
    expect(page.locator("#saving")).to_be_hidden()
    assert [path.name for path in tmp_path.iterdir()] == ["scans"]


def test_what_a_folder_has_besides_scans_that_can_be_used(visit, raw_scans, tmp_path):
    folder = shutil.copytree(raw_scans, tmp_path / "scans")
    (folder / "damaged.dcm").write_bytes(b"\0" * 128 + b"DICM" + b"nothing more")
    page = one_by_one(visit, load_files(folder))
    expect(page.locator("#rest")).to_contain_text("1 file cannot be processed and will not be exported:")
    assert "damaged" not in page.locator("#rest").text_content()  # a name of a file can be that of a patient


def test_the_list_of_keys_covers_the_page(visit, session):
    page = visit(CleanPage(session))
    page.locator("#help-button").click()
    expect(page.locator("#help")).to_be_visible()
    page.keyboard.press("Enter")
    expect(page.locator("#help")).to_be_hidden()
    page.keyboard.press("?")
    expect(page.locator("#help")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#help")).to_be_hidden()
    assert all(item.status == TO_REVIEW for item in session.items)  # Enter was for the window


def test_a_window_that_is_closed_gives_the_keys_back_to_the_files(visit, session):
    """The list of keys says that Enter approves. After a click on the button of that list, it opened the list again."""
    page = visit(CleanPage(session))
    page.wait_for_selector("body[data-group]")
    for close in (lambda: page.keyboard.press("Escape"), page.locator("#help form button").click):
        page.locator("#help-button").click()
        expect(page.locator("#help")).to_be_visible()
        close()
        expect(page.locator("#help")).to_be_hidden()
        assert page.evaluate("document.activeElement.id") == "several"
    page.wait_for_timeout(250)  # see DOUBLE in clean.js
    page.keyboard.press("Enter")
    until(page, lambda: all(item.status == APPROVED for item in session.items))


def test_folders_of_the_front_page(visit, clean_scans, tmp_path):
    page = visit(StartPage(tmp_path))
    expect(page.locator("#begin")).to_be_disabled()

    # A folder that somebody typed stays when the scans change
    page.locator("#to").fill(str(tmp_path / "results"))
    page.locator("#from").fill(str(clean_scans))
    page.locator("#from").press("Tab")
    expect(page.locator("#found")).not_to_have_text("")
    expect(page.locator("#to")).to_have_value(str(tmp_path / "results"))


def test_an_error_about_a_folder_ends_with_the_next_folder(visit, raw_scans, tmp_path):
    page = visit(StartPage(tmp_path))
    visit.expected = "400"
    page.locator("#from").fill(str(tmp_path / "absent"))
    page.locator("#from").press("Tab")
    expect(page.locator("#message.visible")).to_contain_text("does not exist")
    page.locator("#from").fill(str(raw_scans))
    page.locator("#from").press("Tab")
    expect(page.locator("#found")).to_contain_text("file")
    expect(page.locator("#message.visible")).to_have_count(0)


def test_the_metadata_to_keep_and_what_happens_to_the_rest(visit, raw_scans, tmp_path):
    front = StartPage(tmp_path)
    page, folder = visit(front), shutil.copytree(raw_scans, tmp_path / "scans")
    pressed, said = page.locator("#presets [aria-pressed=true]"), page.locator("#field-count")
    ticks = page.locator("#groups input:checked")
    expect(pressed).to_have_text("Standard")
    expect(ticks).to_have_count(5)
    expect(page.get_by_label("Sex", exact=True)).to_be_visible()  # the choices are there before any folder
    expect(said).to_contain_text("Select an input folder")
    expect(page.locator("#see")).to_be_hidden()
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    expect(said).to_contain_text("different fields in your 2 DICOM files")

    def numbers():
        return [int(n) for n in re.findall(r"(\d+) (?:different|removed|replaced|kept|about)", said.text_content())]

    total, removed, replaced, kept, about_the_format = numbers()
    assert total == removed + replaced + kept + about_the_format and removed > kept
    page.locator("#see summary").click()
    lists = page.locator("#fates ul")
    expect(lists.nth(0)).to_contain_text("Patient's Sex")
    expect(lists.nth(1)).to_contain_text("Patient's Name")

    page.locator("#presets").get_by_text("Research").click()
    expect(ticks).to_have_count(12)
    expect(lists.nth(2)).to_contain_text("Patient's Sex")
    assert numbers()[0] == total and numbers()[1] < removed
    # Custom changes nothing by itself, and a tick that fits a preset names that preset
    page.locator("#presets").get_by_text("Custom").click()
    expect(ticks).to_have_count(12)
    page.get_by_label("Sex", exact=True).click()
    expect(pressed).to_have_text("Custom")
    page.get_by_label("Sex", exact=True).click()
    expect(pressed).to_have_text("Research")
    page.get_by_label("Sex", exact=True).click()

    expect(page.locator("#lossless")).not_to_be_checked()
    page.locator("#lossless").check()
    page.locator("#begin").click()
    page.wait_for_selector("body[data-group='0 1 2 3']")
    assert front.keep == tuple(name for name in OPTIONS if name != "sex") and front.lossless
    page.wait_for_timeout(900)
    page.keyboard.press("Enter")
    page.locator("#save:enabled").click()
    expect(page.locator("#saving-fields")).to_contain_text("Study date, shifted")
    expect(page.locator("#saving-setup")).to_contain_text("saved without loss")
    expect(page.locator("#saving-fields")).to_contain_text("Made-up Scanners Model 7")
    expect(page.locator("#saving-fields")).not_to_contain_text("Sex")


def test_going_on_with_an_earlier_review_or_beginning_anew(visit, raw_scans, tmp_path):
    folder = tmp_path / "scans"
    shutil.copytree(raw_scans, folder)
    before = load_files(folder)
    before.remember_decisions()
    before.approve(0, 1)

    def choose():
        page = visit(StartPage(tmp_path))
        expect(page.locator("#before")).to_be_hidden()
        page.locator("#from").fill(str(folder))
        page.locator("#from").press("Tab")
        expect(page.locator("#before-says")).to_have_text("2 files approved, 2 not reviewed. New files are included.")
        expect(page.get_by_role("radio", name="Continue")).to_be_checked()
        return page

    page = choose()
    page.locator("#text").uncheck()
    expect(page.locator("#before-says")).to_contain_text("0 files approved, 4 not reviewed.")
    expect(page.locator("#before-says")).to_contain_text("2 files approved with another choice of what is removed")
    page.locator("#begin").click()
    expect(page.get_by_text("4 of 4 to review")).to_be_visible()

    page = choose()  # nothing is lost
    page.locator("#begin").click()
    expect(page.get_by_text("2 of 4 to review")).to_be_visible()

    page = choose()
    expect(page.locator("#anew-says")).to_be_hidden()
    page.get_by_role("radio", name="Start over").check()
    expect(page.locator("#anew-says")).to_be_visible()
    page.locator("#begin").click()
    expect(page.get_by_text("4 of 4 to review")).to_be_visible()


def test_what_is_removed_and_what_the_folders_are_called(visit, raw_scans, tmp_path):
    folder, front = tmp_path / "scans", StartPage(tmp_path)
    for name in ("healthy/Doe_Jane", "disease/Roe_Richard"):
        shutil.copytree(raw_scans / "Testcase_Anna_1950", folder / name)
    page = visit(front)
    begin, to, says = page.locator("#begin"), page.locator("#to"), page.locator("#image-says")
    expect(page.locator("#tree")).to_be_hidden()
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Tab")
    rows = page.locator("#tree tbody tr")
    expect(rows).to_have_count(4)
    new = [row.locator("td").nth(1).text_content() for row in rows.all()]
    assert new == ["folder_01", "folder_01_01", "folder_02", "folder_02_01"]
    expect(page.locator("#tree input")).to_have_count(2)  # the names of the classes can stay, and no others

    # A kept name is also the first part of the names inside it
    page.get_by_label("Keep the name healthy").check()
    expect(page.locator("#tree")).to_contain_text("healthy_01")
    expect(page.get_by_label("Keep the name healthy")).to_be_focused()

    # One of the two always stays on
    expect(says).to_be_hidden()
    page.locator("#text").uncheck()
    expect(says).to_contain_text("including any names")
    page.locator("#outside").uncheck()
    expect(says).to_contain_text("at least one")
    expect(begin).to_be_disabled()
    page.locator("#outside").check()
    expect(begin).to_be_enabled()

    # The output folder says when it holds the original names, whoever has chosen it
    original, renamed = (page.locator(f"[value={each}]") for each in ("original", "renamed"))
    original.check()
    expect(to).to_have_value(str(tmp_path / "clean_files_MAY_CONTAIN_PHI"))
    expect(page.locator("#folders-say")).to_be_visible()
    expect(page.locator("#tree")).to_be_hidden()
    renamed.check()
    expect(to).to_have_value(str(tmp_path / "clean_files"))
    to.fill(str(tmp_path / "results"))
    original.check()
    expect(to).to_have_value(str(tmp_path / "results_MAY_CONTAIN_PHI"))
    page.locator("[value='one folder']").check()
    expect(to).to_have_value(str(tmp_path / "results"))
    renamed.check()

    begin.click()
    page.wait_for_selector("body[data-group='0 1']")
    assert (front.outside, front.text, front.layout, front.kept_folders) == (True, False, "renamed", ("healthy",))
    expect(page.locator("#approve")).to_have_text(re.compile("Approve all 2"))
    expect(page.get_by_text("Text was not searched for")).to_have_count(2)  # each of the two says so
    page.keyboard.press("g")
    expect(page.locator("#text-how")).to_have_text("Text detection is off, as selected in Setup.")
    expect(page.locator("#notes")).to_contain_text("Text was not searched for")
    expect(page.locator("#all-text")).to_be_hidden()
    page.keyboard.press("g")
    page.wait_for_selector("body.several")
    page.wait_for_timeout(900)
    page.keyboard.press("Enter")
    page.locator("#save:enabled").click()
    expect(page.locator("#saving-setup")).to_contain_text("Text was not removed")
    page.locator("#saving-yes").click()
    expect(page.locator("#saved-now")).to_be_visible()
    copies = {path.relative_to(tmp_path / "results").parts[0] for path in (tmp_path / "results").rglob("*.dcm")}
    assert "healthy" in copies and len(copies) == 2 and not copies & {"disease", "Doe_Jane"}


def test_a_folder_without_dicom_files_has_no_metadata_to_keep(visit, tmp_path):
    page = visit(StartPage(tmp_path))
    page.locator("#from").fill(str(tmp_path))
    page.locator("#from").press("Tab")
    expect(page.locator("#field-count")).to_contain_text("No DICOM files in this folder")
    expect(page.locator("#see")).to_be_hidden()
    page.locator("#from").fill("")
    page.locator("#from").press("Tab")
    expect(page.locator("#field-count")).to_contain_text("Select an input folder")


def test_a_page_of_a_program_that_has_ended_says_so(visit, session):
    visit.expected = "Failed to load resource"
    page = one_by_one(visit, session)
    on_file(page, 0)
    page.evaluate("() => { window.fetch = () => Promise.reject(new TypeError('no connection')); }")
    page.locator("#approve").click()
    expect(page.locator("#message")).to_contain_text(
        "The application does not respond. Check that it is still running."
    )
    assert session.items[0].status == TO_REVIEW


def test_a_video_of_a_folder_plays_on_a_browser_with_a_coarse_clock(visit, clean_scans):
    """Two pictures of the screen can have the same time, also on a busy computer. The video once stood still then."""
    page = visit(StartPage(clean_scans))
    page.evaluate("""() => {
      const real = requestAnimationFrame.bind(window);
      window.requestAnimationFrame = f => real(now => f(100 * Math.floor(now / 100)));
    }""")
    page.locator("#from").fill(str(clean_scans))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    page.locator("#images-there button").first.click()
    for k in range(4):
        expect(page.locator("#one-number")).to_have_text(f"{k + 1} of 4")
        page.wait_for_timeout(300)
        if page.locator("#one-playing").is_visible():
            for _ in range(3):
                expect(page.locator("#one-frame-number")).not_to_have_text(
                    page.locator("#one-frame-number").text_content()
                )
        page.keyboard.press("ArrowRight")


def test_the_images_of_a_folder_one_after_the_other(visit, clean_scans):
    page = visit(StartPage(clean_scans))
    page.locator("#from").fill(str(clean_scans))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    tiles, name, number = page.locator("#images-there button"), page.locator("#one-name"), page.locator("#one-number")
    expect(tiles).to_have_count(4)
    with page.expect_response("**/about/**") as answer:
        tiles.first.click()
    expect(page.locator("#one-before")).to_be_disabled()
    seen, videos = [], 0
    for k in range(4):
        expect(number).to_have_text(f"{k + 1} of 4")
        is_video = answer.value.json()["frames"] > 1
        expect(page.locator("#one-playing")).to_be_visible(visible=is_video)
        seen.append(name.text_content())
        if is_video:
            videos += 1
            shown = page.locator("#one-frame-number")
            before = shown.text_content()
            expect(shown).not_to_have_text(before)  # it plays by itself
            page.locator("#one-play").click()
            page.wait_for_timeout(100)
            before = shown.text_content()
            page.wait_for_timeout(300)
            expect(shown).to_have_text(before)
            slide(page, "#one-frame", 2)
            expect(shown).to_contain_text("Frame 3 of")
        if k < 3:
            with page.expect_response("**/about/**") as answer:
                page.locator("#one-after").click() if k % 2 else page.keyboard.press("ArrowRight")
    assert len(set(seen)) == 4 and videos == 2
    expect(page.locator("#one-after")).to_be_disabled()
    page.locator("#one-before").click()
    expect(name).to_have_text(seen[2])
    page.keyboard.press("ArrowLeft")
    expect(name).to_have_text(seen[1])
    page.locator("#one-of-them .title button").last.click()
    expect(page.locator("#one-of-them")).to_be_hidden()
    expect(tiles.nth(1)).to_be_focused()


def test_a_folder_from_the_terminal_opens_by_itself(visit, raw_scans, tmp_path):
    page = visit(StartPage(shutil.copytree(raw_scans, tmp_path / "scans"), begin=True))
    expect(page.locator("#several .picture").first).to_be_visible()


def test_the_buttons_of_the_large_image_stay_where_they_are(visit, clean_scans, monkeypatch):
    """The row for playing came with the video and moved Close by half its height, just as somebody clicked on it: the
    window stayed open."""
    really = gallery.Gallery.about
    monkeypatch.setattr(gallery.Gallery, "about", lambda self, i: time.sleep(0.5) or really(self, i))
    page = visit(StartPage(clean_scans))
    page.locator("#from").fill(str(clean_scans))
    page.locator("#from").press("Tab")
    page.locator("#view").click()
    close = page.locator("#one-of-them").get_by_role("button", name="Close")
    for i in range(4):
        page.locator("#images-there button").nth(i).click()
        before = close.bounding_box()
        page.wait_for_timeout(900)
        assert close.bounding_box() == before
        close.click()
