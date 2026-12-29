"""Made-up scans that several tests share. They are made once and never changed."""

import os
import shutil
import tempfile
from pathlib import Path

import pytest

import synthetic
from ultrasound_deidentification import graphics, known_patients
from ultrasound_deidentification.app.server import Server
from ultrasound_deidentification.deidentify import load_files

# Nothing in the settings folder of whoever runs the tests is read or changed: also not by a program that a test starts,
# by a fixture of a whole module, or by a thread that goes on after its test
SETTINGS = tempfile.TemporaryDirectory(prefix="settings_of_the_tests_", ignore_cleanup_errors=True)
os.environ |= dict.fromkeys(("XDG_CONFIG_HOME", "APPDATA", "LOCALAPPDATA"), SETTINGS.name)
known_patients.known_patients_file = lambda: Path(SETTINGS.name, "PRIVATE_known_patients.json")

graphics.turn_off("these are tests")  # the tests do the same on every computer. `test_graphics.py` switches it on again


@pytest.fixture(autouse=True)
def no_real_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The folder window of the system would open on the screen of whoever runs the tests, and wait for them."""
    monkeypatch.setattr("ultrasound_deidentification.app.folder_window.ask", lambda title, folder: None)
    monkeypatch.setattr("ultrasound_deidentification.app.folder_window.show", lambda folder: False)


@pytest.fixture(autouse=True)
def no_real_settings(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The lists of labels and the known patients of whoever runs the tests stay as they are, and every test begins
    without any."""
    place = tmp_path_factory.mktemp("settings")
    monkeypatch.setattr("ultrasound_deidentification.app.label_lists.settings_file", lambda: place / "labels.json")
    monkeypatch.setattr(known_patients, "known_patients_file", lambda: place / "PRIVATE_known_patients.json")


@pytest.fixture(scope="session")
def raw_scans(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four files with the names of made-up patients in the pictures, the headers and the file names."""
    return synthetic.make_scans(tmp_path_factory.mktemp("made_up") / "scans")


@pytest.fixture(scope="session")
def clean_scans(raw_scans: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The clean copies of `raw_scans`."""
    # Of a copy, because the private table is written into the folder of the originals
    session = load_files(shutil.copytree(raw_scans, tmp_path_factory.mktemp("cleaned") / "scans"))
    for i in range(len(session.items)):
        session.approve(i)
    return session.export().out_dir


@pytest.fixture(scope="module")
def browser():
    """Chromium, or what TEST_BROWSER names: firefox or webkit. Without Playwright, as in an installation for users, the
    tests with it are left out."""
    playwright, name = pytest.importorskip("playwright.sync_api"), os.environ.get("TEST_BROWSER", "chromium")
    with playwright.sync_playwright() as p:
        try:
            browser = getattr(p, name).launch()
        except playwright.Error:
            pytest.skip(f"The test browser is not installed: uv run --group full playwright install {name}")
        yield browser
        browser.close()


@pytest.fixture
def visit(browser):
    """Opens a page of the app. At the end, nothing may have gone wrong in the browser that is not `visit.expected`."""
    problems, servers, pages = [], [], []

    def heard(page, message):
        of_the_test = "debugger eval code" in message.text  # Firefox about what Playwright does
        if message.type in ("error", "warning") and not of_the_test:
            problems.append((page, message.text, message.location["url"]))

    def is_late(page, text, url):
        # The server refuses (409) every page but the newest. A page that still waits for an answer when the next one
        # takes its place is refused as well, which nobody notices. The addresses of a page begin with its number
        return "409" in text and not url.startswith(page.locator("base").evaluate("base => base.href"))

    def open_page(page_of_app, size=(1400, 900)):
        servers.append(Server(page_of_app))
        page = browser.new_page(viewport={"width": size[0], "height": size[1]})
        pages.append(page)
        page.set_default_timeout(20_000)
        page.on("console", lambda message: heard(page, message))
        page.on("pageerror", lambda error: problems.append((page, str(error), "")))
        page.goto(servers[-1].url)
        page.wait_for_selector("body[data-ready]")
        return page

    open_page.expected = "nothing"
    yield open_page
    wrong = [
        (text, url) for page, text, url in problems if open_page.expected not in text and not is_late(page, text, url)
    ]
    for page in pages:
        page.close()  # or all of them, with their pictures, stay in memory until the last test
    for server in servers:
        server.stop()
    assert not wrong
