"""What the tests in a real browser share: small steps that many of them take. The fixture `visit` is in conftest.py."""

import functools
import time

import pytest

from ultrasound_deidentification.app.clean import CleanPage

expect = pytest.importorskip("playwright.sync_api").expect
expect.set_options(timeout=20_000)  # milliseconds: a busy computer takes a while to save and to search

TO_SCREEN = """([x, y]) => {
  const canvas = document.querySelector("#stage canvas:nth-of-type(2)"), box = canvas.getBoundingClientRect();
  const view = canvas.getContext("2d").getTransform();
  return [box.left + (x * view.a + view.e) / devicePixelRatio, box.top + (y * view.d + view.f) / devicePixelRatio];
}"""


SCALE = "document.querySelector('#stage canvas:nth-of-type(2)').getContext('2d').getTransform().a"


def choose(page, folder):
    """On the front page: the folder with the scans."""
    page.locator("#from").fill(str(folder))
    page.locator("#from").press("Enter")


def one_by_one(visit, session):
    """The page for cleaning with one file after the other on the screen. It begins with six at once."""
    page = visit(CleanPage(session))
    if len(session.items) > 1:
        page.wait_for_selector("body[data-group]")
        page.keyboard.press("g")
        page.wait_for_selector("body:not(.several)[data-scan]")
    return page


def until(page, happened):
    """Waits for something that page and server do together. A busy computer needs much longer for it than others."""
    for _ in range(400):
        if happened():
            return
        page.wait_for_timeout(50)
    pytest.fail("This did not happen")


def press_until(page, key, happened):
    """Presses a key again and again, because a press soon after something has changed does not count."""
    for _ in range(10):
        page.wait_for_timeout(900)
        page.keyboard.press(key)
        page.wait_for_timeout(100)
        if happened():
            return
    pytest.fail(f"{key} did nothing")


def open_file(page, i):
    """Opens file i from the overview of all files."""
    page.locator("#all").click()
    page.locator("#images-there .images > button").nth(i).click()


def on_file(page, i):
    """Waits until file i is on the screen, and for so long that a decision counts, see DOUBLE in clean.js."""
    page.wait_for_selector(f"body[data-scan='{i}']")
    page.wait_for_timeout(250)


def on_screen(page, points):
    return [page.evaluate(TO_SCREEN, [float(x), float(y)]) for x, y in points]


def drag(page, points, **keys):
    page.mouse.move(*points[0])
    page.mouse.down()
    for point in points[1:]:
        page.mouse.move(*point)
    page.mouse.up()


def slower(monkeypatch, owner, name, seconds):
    """Makes a method take longer, as on an old computer."""
    fast = getattr(owner, name)

    @functools.wraps(fast)
    def slow(*args, **kwargs):
        time.sleep(seconds)
        return fast(*args, **kwargs)

    monkeypatch.setattr(owner, name, slow)
