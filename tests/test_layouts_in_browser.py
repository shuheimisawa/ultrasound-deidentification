"""The buttons for two pictures on one screen and for upside-down ones, as a person uses them."""

import re

import numpy as np

from in_browser import drag, expect, on_file, on_screen, one_by_one, until
from test_layouts import LAYOUTS, is_right, opened
from ultrasound_deidentification.deidentify import APPROVED, TO_REVIEW

HANDLE = "Distance of the second image"


def pressed(page):
    return tuple(page.locator(name).get_attribute("aria-pressed") == "true" for name in ("#upside-down", "#two"))


def test_the_layout_is_shown_and_can_be_changed(visit, tmp_path):
    session, truth = opened(tmp_path, "two upside down")
    session.set_layout(0, False, False)
    page, item = one_by_one(visit, session), session.items[0]
    on_file(page, 0)
    handle = page.get_by_label(HANDLE)
    assert pressed(page) == LAYOUTS["plain"]
    page.locator("#region-edit").click()
    expect(handle).to_be_hidden()
    for change, layout in (
        (lambda: page.locator("#two").click(), "two"),
        (lambda: page.keyboard.press("u"), "two upside down"),
        (lambda: page.keyboard.press("d"), "upside down"),
        (lambda: page.locator("#upside-down").click(), "plain"),
        (lambda: page.keyboard.press("d"), "two"),
        (lambda: page.locator("#upside-down").click(), "two upside down"),
    ):
        change()
        until(page, lambda layout=layout: (item.upside_down, item.has_two) == LAYOUTS[layout] == pressed(page))
        expect(handle).to_be_visible(visible=item.has_two)
        assert item.status == TO_REVIEW
    assert is_right(item.corners, truth)
    expect(page.locator("#how")).to_contain_text("Both images have the same shape")
    page.wait_for_timeout(300)  # the new line has to be seen before an approval counts
    page.locator("#approve").click()
    until(page, lambda: item.status == APPROVED)


def test_the_second_image_has_one_corner_of_its_own(visit, tmp_path):
    session, _ = opened(tmp_path, "two")
    page, item = one_by_one(visit, session), session.items[0]
    on_file(page, 0)
    handle, before = page.get_by_label(HANDLE), item.corners
    (right, top), (across, down) = before["upper_right"], before["second_image"]
    place = [right + across, top + down]
    box = handle.bounding_box()
    middle = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert np.allclose(middle, on_screen(page, [place])[0], atol=2)
    drag(page, on_screen(page, [place, [place[0] + 6, place[1]], [place[0] + 12, place[1] + 3]]))
    until(page, lambda: abs(item.corners["second_image"][0] - across - 12) < 2)
    assert {**item.corners, "second_image": before["second_image"]} == before  # the first image stays
    after = item.corners["second_image"]
    handle.focus()
    for key in ("ArrowLeft", "Shift+ArrowLeft", "ArrowUp"):
        page.keyboard.press(key)
    until(page, lambda: np.allclose(item.corners["second_image"], np.subtract(after, (11, 1))))
    # The second image goes with the first one
    corner = page.get_by_label("Lower left corner")
    corner.focus()
    page.keyboard.press("Shift+ArrowUp")
    until(page, lambda: item.corners["lower_left"][1] < before["lower_left"][1] - 9)
    assert np.allclose(item.corners["second_image"], np.subtract(after, (11, 1)))


def test_corners_are_named_as_a_person_sees_them(visit, tmp_path):
    session, _ = opened(tmp_path, "upside down")
    page, item = one_by_one(visit, session), session.items[0]
    on_file(page, 0)
    for name, corner in {"Upper left": "lower_right", "Lower right": "upper_left"}.items():
        x, y = item.corners[corner]
        box = page.get_by_label(f"{name} corner").bounding_box()
        assert np.allclose(on_screen(page, [[x, y]])[0], (box["x"] + 11, box["y"] + 11), atol=2)
    left, right = (page.get_by_label(f"Upper {side} corner").bounding_box() for side in ("left", "right"))
    lower = page.get_by_label("Lower left corner").bounding_box()
    assert left["x"] < right["x"] and left["y"] < lower["y"]
    page.keyboard.press("p")
    expect(page.locator("#how")).to_have_text(re.compile("^Sector. Drag the apex or an upper corner"))
