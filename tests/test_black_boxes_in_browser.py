"""Drawing a black box on the page, and taking it away."""

import re
import shutil

import numpy as np
import pytest

from in_browser import drag, expect, on_screen, one_by_one, open_file, until
from ultrasound_deidentification.deidentify import APPROVED, SKIPPED, TO_REVIEW, load_files

BLACK_THERE = """([x, y]) => {
  const canvas = document.querySelector("#result canvas"), box = canvas.getBoundingClientRect();
  const context = canvas.getContext("2d"), view = context.getTransform();
  const [red, green, blue] = context.getImageData(x * view.a + view.e - 3, y * view.d + view.f - 3, 6, 6).data;
  return red + green + blue === 0;
}"""


@pytest.fixture
def opened(visit, raw_scans, tmp_path):
    """The page with a video, the number of that video, and a place in its scan that is not black."""
    session = load_files(shutil.copytree(raw_scans, tmp_path / "scans"))
    i = next(i for i, item in enumerate(session.items) if item.n_frames > 1 and item.corners)
    item = session.items[i]
    rows, columns = np.nonzero(item.keep)
    x, y = int(np.median(columns)), int(np.median(rows))
    page = one_by_one(visit, session)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(500)
    return page, session, i, (x, y)


def test_a_box_is_drawn_seen_and_taken_away(opened):
    page, session, i, (x, y) = opened
    item, stage, draw, how = (
        session.items[i],
        page.locator("#stage"),
        page.locator("#box-draw"),
        page.locator("#box-how"),
    )
    expect(how).to_have_text("Covers text that was missed, in all frames.")
    corners, view = (
        item.corners,
        page.evaluate("document.querySelector('#stage canvas').getContext('2d').getTransform().e"),
    )
    start, end, middle, beside = on_screen(page, [(x - 40, y - 25), (x + 40, y + 25), (x, y), (x + 60, y)])

    page.keyboard.press("x")
    expect(draw).to_have_text("Cancel")
    expect(draw).to_have_attribute("aria-pressed", "true")
    expect(stage).to_have_class(re.compile("drawing"))
    drag(page, [start, middle, end])
    expect(how).to_contain_text("1 black box in all frames")
    expect(draw).to_have_text("Draw")
    ((left, top, right, bottom),) = item.black_boxes
    assert (
        np.abs(np.subtract((left, top, right, bottom), (x - 40, y - 25, x + 40, y + 25))).max() <= 4
    )  # the mouse is on whole pixels of the screen
    assert not item.keep[top:bottom, left:right].any() and item.corners == corners
    assert page.evaluate("document.querySelector('#stage canvas').getContext('2d').getTransform().e") == view
    until(page, lambda: page.evaluate(BLACK_THERE, [x, y]))

    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    until(page, lambda: item.status == APPROVED)
    open_file(page, i)
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(500)
    expect(how).to_contain_text("1 black box")
    page.mouse.move(*beside)
    expect(stage).not_to_have_attribute("title", re.compile("Black box"))
    drag(page, [middle, (middle[0] + 30, middle[1])])  # moves the picture, and not the box
    page.keyboard.press("0")
    page.wait_for_timeout(300)
    assert item.black_boxes and item.status == APPROVED
    page.mouse.move(*middle)
    expect(stage).to_have_attribute("title", "Black box. Click to remove")
    page.mouse.click(*middle)
    expect(how).to_have_text("Covers text that was missed, in all frames.")
    assert not item.black_boxes and item.status == TO_REVIEW


def test_drawing_can_be_cancelled_and_begins_on_the_corners_too(opened):
    page, session, i, (x, y) = opened
    item, stage, draw = session.items[i], page.locator("#stage"), page.locator("#box-draw")
    start, end = on_screen(page, [(x - 40, y - 25), (x + 40, y + 25)])
    draw.click()
    page.mouse.click(*start)  # no box, but the next drag can draw one
    expect(draw).to_have_text("Cancel")
    page.keyboard.press("Escape")
    expect(draw).to_have_text("Draw")
    page.keyboard.press("x")
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move(*end)
    page.keyboard.press("Enter")  # nothing is approved in the middle of a box
    page.wait_for_timeout(300)
    page.keyboard.press("x")
    page.mouse.up()
    page.wait_for_timeout(300)
    assert not item.black_boxes and item.status == TO_REVIEW
    expect(stage).not_to_have_class(re.compile("drawing"))

    # A box over a corner of the region, which is not moved
    corners = item.corners
    handle = page.locator(".corner:visible").first.bounding_box()
    x0, y0 = handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2
    page.keyboard.press("b")  # only the original
    page.keyboard.press("b")  # only the result: the original comes back to draw on it
    page.keyboard.press("x")
    expect(stage).to_be_visible()
    page.wait_for_timeout(300)
    drag(page, [(x0, y0), (x0 + 30, y0 + 30)])
    until(page, lambda: item.black_boxes)
    assert item.corners == corners


def test_a_box_is_not_carried_to_the_next_file(opened):
    page, session, i, _ = opened
    page.keyboard.press("x")
    page.keyboard.press("s")
    until(page, lambda: session.items[i].status == SKIPPED)
    page.wait_for_selector(f"body[data-scan]:not([data-scan='{i}'])")
    expect(page.locator("#box-draw")).to_have_text("Draw")
    expect(page.locator("#stage")).not_to_have_class(re.compile("drawing"))
