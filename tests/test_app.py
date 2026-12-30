"""The app: its server lets nobody else in, and its pages do what their buttons say."""

import contextlib
import errno
import http.client
import json
import math
import os
import re
import shutil
import socket
import struct
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest
from pydicom.uid import JPEG2000Lossless

import synthetic
from test_trouble import needs_rights
from ultrasound_deidentification import __main__ as command
from ultrasound_deidentification import privacy_check
from ultrasound_deidentification._slicer.dicom_header import OPTIONS, STANDARD
from ultrasound_deidentification.app import folders, run, server, start
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.app.folders import scans_in
from ultrasound_deidentification.app.last_search import LastSearch
from ultrasound_deidentification.app.server import OldPage, Page, Server, changes, reads
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.deidentify import (
    APPROVED,
    FAN,
    POINTED,
    RECTANGLE,
    SKIPPED,
    TO_REVIEW,
    WHOLE,
    check_folder,
    load_files,
)
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.item import BRIGHTEST, GLANCE, MOVING, SHAPES, overview
from ultrasound_deidentification.output_folders import BY_PATIENT
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

SECRET = "Testcase_Anna_1950"


class Browser:
    """Asks a server like the browser does."""

    def __init__(self, server: Server):
        self.server = server
        self.load()

    def load(self) -> None:
        """Open the page, or load it again. Its addresses begin with the number of this visit."""
        page = self.raw("GET", self.server.path)[2].decode()
        self.path = self.server.path + re.search(r'<base href="(\d+/)">', page)[1]

    def raw(
        self, method: str, path: str, body: bytes | None = None, headers: dict | None = None
    ) -> tuple[int, dict, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=30)
        connection.request(method, path, body, headers or {})
        answer = connection.getresponse()
        content = answer.read()
        connection.close()
        return answer.status, dict(answer.getheaders()), content

    def get(self, name: str) -> object:
        status, headers, content = self.raw("GET", self.path + name)
        assert status == 200, content
        return json.loads(content) if headers["Content-Type"] == "application/json" else content

    def send(self, address: str, /, **values: object) -> dict:
        status, _, answer = self.raw(
            "POST", self.path + address, json.dumps(values).encode(), {"Content-Type": "application/json"}
        )
        assert status in (200, 400), answer
        return json.loads(answer)


def when(happened: Callable[[], bool], seconds: float = 60) -> None:
    """Waits for something that goes on in the background."""
    end = time.monotonic() + seconds
    while not happened():
        assert time.monotonic() < end, "This did not happen"
        time.sleep(0.01)


def test_no_page_replaces_a_private_function_of_the_page_it_builds_on():
    """Two functions with the same name by chance: the first one would be gone, and nothing says so."""

    def below(page: type) -> list[type]:
        return [each for one in page.__subclasses__() for each in (one, *below(one)) if one.__module__ != __name__]

    pages = below(Page)
    assert {StartPage, CleanPage} <= set(pages)
    for page in pages:
        for above in page.__mro__[1:]:
            shared = {name for name in vars(page).keys() & vars(above).keys() if re.match("_[a-z]", name)}
            assert not shared, (page, above)


class Small(Page):
    """A page with one method of each kind."""

    html = "start.html"

    @reads
    def number(self, i: int) -> dict:
        """Something to get."""
        return {"i": i}

    @changes
    def store(self, word: str) -> dict:
        """Something to change."""
        return {"word": word}

    @reads
    def broken(self, i: int) -> None:
        """An error whose text names a patient."""
        raise (RuntimeError, KeyError, FileNotFoundError)[i](f"cannot open /scans/{SECRET}.dcm")

    def hidden(self) -> dict:
        """Not marked, so the browser must not reach it."""
        return {"secret": SECRET}


@pytest.fixture
def small():
    with Server(Small()) as server:
        yield Browser(server)


def test_only_the_right_key_and_name_open_the_app(small):
    path = small.server.path
    assert small.raw("GET", path)[0] == 200
    for wrong in ("/", "/wrong/1/number/1", f"{path[:-2]}/1/number/1", "/1/number/1"):
        assert small.raw("GET", wrong)[0] == 403
    # A page on the internet can make the browser ask under its own name (DNS rebinding), but not under ours
    assert small.raw("GET", path, headers={"Host": "example.org"})[0] == 403
    assert small.raw("GET", path, headers={"Host": f"localhost:{small.server.port}"})[0] == 200
    assert small.server._http.server_address[0] == "127.0.0.1"


def test_the_address_for_the_browser_works_once(small, monkeypatch):
    opened = []
    monkeypatch.setenv("DISPLAY", ":0")  # a computer with a desktop
    monkeypatch.setattr("webbrowser.open", lambda address: opened.append(address) or True)
    assert small.server.open_browser()
    once = opened[0].partition(str(small.server.port))[2]
    assert small.server.key not in opened[0]
    status, headers, _ = small.raw("GET", once)
    assert (status, headers["Location"]) == (302, small.server.path)
    assert small.raw("GET", once)[0] == 403
    assert small.raw("GET", "/open/%C3%A9")[0] == small.raw("GET", "/open/")[0] == 403


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux shows the address to other users")
def test_the_address_for_the_browser_is_only_for_us(small, monkeypatch):
    # Another user of the computer can see it in the list of programs, and could be faster than the browser
    opened = []
    monkeypatch.setenv("DISPLAY", ":0")  # a computer with a desktop
    monkeypatch.setattr("webbrowser.open", lambda address: opened.append(address) or True)
    small.server.open_browser()
    once = opened[0].partition(str(small.server.port))[2]
    with socket.create_connection(("127.0.0.1", small.server.port)) as line:
        assert server._user_at(line.getsockname()[1], small.server.port) == os.getuid()
        assert server._user_at(line.getsockname()[1], small.server.port + 1) == server.NOBODY
        line.shutdown(socket.SHUT_WR)  # after this and `close`, Linux lists the connection under user 0
        assert server._user_at(line.getsockname()[1], small.server.port) == server.NOBODY
    with socket.create_connection(("127.0.0.1", small.server.port), source_address=("127.0.0.2", 0)) as line:
        # The same port at another address of this computer is another program
        assert server._user_at(line.getsockname()[1], small.server.port) == server.NOBODY
    monkeypatch.setattr(server.platform, "release", lambda: "6.6.87.2-microsoft-standard-WSL2")
    assert server._user_at(1, small.server.port) is None  # there, the browser of Windows may not be listed
    monkeypatch.setattr(server, "_user_at", lambda *_: server.NOBODY)
    assert small.raw("GET", once)[0] == 403
    monkeypatch.setattr(server, "_user_at", lambda *_: os.getuid() + 1)
    assert small.raw("GET", once)[0] == 403
    monkeypatch.setattr(server, "_user_at", lambda *_: None)
    assert small.raw("GET", once)[0] == 302  # the attempt has not used it up


def test_of_two_who_ask_at_once_only_one_gets_in(small, monkeypatch):
    small.server._once.add("key")
    both = threading.Barrier(2)

    def asks(*_: object) -> None:
        with contextlib.suppress(threading.BrokenBarrierError):  # the second one has to wait for the first
            both.wait(0.5)

    monkeypatch.setattr(server, "_user_at", asks)
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(small.server.use_up, ["key"] * 2, [1, 2])) == [False, True]


def test_only_the_newest_copy_of_a_page_is_listened_to(small):
    first = small.path
    assert small.get("number/3") == {"i": 3}
    small.load()  # as in a second tab
    assert small.get("number/3") == {"i": 3} and small.path != first
    for method, name in (("GET", "number/3"), ("POST", "store")):
        status, _, answer = small.raw(method, first + name, b'{"word": "x"}', {"Content-Type": "application/json"})
        assert status == 409 and b"another tab" in answer
    assert small.raw("GET", first + "app.css")[0] == 200  # it can still show why
    small.server.show(Small())  # another page at the same address
    assert small.raw("GET", small.path + "number/3")[0] == 409
    small.load()
    assert small.get("number/3") == {"i": 3}


def test_a_step_that_took_long_does_not_push_away_what_was_opened_since(small):
    late, page = small.server.page, Small()
    small.server.show(page, after=late)
    assert small.server.page is page
    small.load()
    with pytest.raises(server.OldPage):
        small.server.show(Small(), after=late)
    assert small.server.page is page and small.get("number/3") == {"i": 3}


def test_nothing_is_read_from_somebody_without_the_key(small):
    with socket.create_connection(("127.0.0.1", small.server.port), timeout=5) as line:
        line.sendall(b"POST /wrong/1/store HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % small.server.port)
        line.sendall(b"Content-Length: 60000000\r\n\r\n")  # and nothing after it
        answer = line.recv(4000)
        assert b" 403 " in answer and b"Connection: close" in answer


def test_a_port_that_is_taken(small):
    for port in (small.server.port, 70000):
        with pytest.raises(DataError, match="Choose another, or omit"):
            Server(Small(), port)


def test_only_marked_methods_can_be_called(small):
    assert small.get("number/3") == {"i": 3}
    assert small.send("store", word="x") == {"word": "x"}
    for method, name in (
        ("GET", "hidden"),
        ("GET", "store"),
        ("POST", "number/3"),
        ("GET", "number"),
        ("GET", "number/3/4"),
        ("GET", "number/x"),
        ("GET", "__init__"),
        ("GET", "answer"),
        ("GET", "../server.py"),
        ("GET", "..%2fserver.py"),
        ("GET", "app.css/1"),
        ("GET", "nothing.js"),
        ("GET", "nothing"),
        ("GET", "start.html"),
        ("GET", ""),
        ("GET", "../x/number/3"),
    ):
        status, _, content = small.raw(method, small.path + name)
        assert status == 404, name
        assert SECRET.encode() not in content
    assert small.raw("POST", small.path + "store", b"[1]", {"Content-Type": "application/json"})[0] == 404
    assert small.raw("POST", small.path + "store", b"{", {"Content-Type": "application/json"})[0] == 404
    assert small.raw("POST", small.path + "store", b'{"word": "x"}', {"Content-Type": "text/plain"})[0] == 404
    assert small.raw("POST", small.path + "store", headers={"Content-Length": str(1 << 40)})[0] == 400
    for odd in ({"Content-Length": "many"}, {"Content-Length": "-1"}, {"Transfer-Encoding": "chunked"}):
        assert small.raw("POST", small.path + "store", headers=odd)[0] == 404


def test_unexpected_errors_reveal_nothing(small, capsys):
    for number, kind in enumerate((b"RuntimeError", b"KeyError", b"FileNotFoundError")):
        status, _, content = small.raw("GET", f"{small.path}broken/{number}")
        assert status == 500 and kind in content and SECRET.encode() not in content
    said = capsys.readouterr()
    assert SECRET not in content.decode() + said.out + said.err


def test_a_browser_that_hangs_up_is_no_error(small, capsys):
    line = socket.create_connection(("127.0.0.1", small.server.port), timeout=5)
    line.sendall(b"GET / HTTP/1.1\r\n")
    line.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # hang up at once
    line.close()
    time.sleep(0.3)
    assert small.get("number/3") == {"i": 3}
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "error, is_told", [(ConnectionResetError(), False), (OSError(errno.EINVAL, "macOS"), False), (ValueError(), True)]
)
def test_only_what_no_browser_causes_by_hanging_up_is_told(error, is_told, small, capsys):
    try:
        raise error
    except Exception:
        small.server._http.handle_error(None, ("127.0.0.1", 1))
    assert bool(capsys.readouterr().err) == is_told


def test_the_browser_keeps_and_loads_nothing(small):
    for address in (small.server.path, *(small.path + n for n in ("app.css", "start.js", "icons.svg", "number/1"))):
        headers = small.raw("GET", address)[1]
        assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]  # not covered by default-src


def test_every_page_finds_its_files_and_loads_nothing_from_elsewhere():
    from importlib import resources

    folder = resources.files("ultrasound_deidentification.app").joinpath("static")
    icons = folder.joinpath("icons.svg").read_text(encoding="utf-8")
    for page in ("start.html", "clean.html"):
        text = folder.joinpath(page).read_text(encoding="utf-8")
        script = folder.joinpath(page.replace(".html", ".js")).read_text(encoding="utf-8")
        assert "http" not in text.replace("http://www.w3.org/2000/svg", "") and "http" not in script
        used = [part.split('"')[0] for part in text.split('href="icons.svg#')[1:]]
        assert all(f'id="{name}"' in icons for name in used)
        assert bool(used) == (page == "clean.html")  # the front page has words only
        ids = [part.split('"')[0] for part in text.split(' id="')[1:]]
        assert len(ids) == len(set(ids))
        assert not [name for name in (part.split('"')[0] for part in script.split('get("')[1:]) if name not in ids]


def test_several_files_at_once(cleaning):
    page, session = cleaning
    for i, item in enumerate(session.items):
        small = cv2.imdecode(np.frombuffer(page.get(f"glance/{i}"), np.uint8), cv2.IMREAD_UNCHANGED)
        height, width = small.shape[:2]
        assert max(small.shape) <= GLANCE and width / height == pytest.approx(item.shape[1] / item.shape[0], rel=0.02)
        brightest = cv2.resize(overview(session.frames(i), BRIGHTEST), (width, height), interpolation=cv2.INTER_AREA)
        assert np.abs(small.astype(float) - brightest).mean() < 4  # of a video, all frames in one picture
    seen = {i: {"corners": page.get(f"facts/{i}")["corners"], "stays": []} for i in range(len(session.items))}
    wrong = {**seen, 1: {"corners": {**seen[0]["corners"], "upper_left": [0, 0]}, "stays": []}}
    assert "changed elsewhere" in page.send("approve_all", files=wrong)["error"]
    assert {item.status for item in session.items} == {TO_REVIEW}  # all of them, or none
    answer = page.send("approve_all", files={i: seen[i] for i in (0, 2)})
    assert {i: each["status"] for i, each in answer.items()} == {"0": APPROVED, "2": APPROVED}
    assert page.send("back").keys() == {"0", "2"} and {item.status for item in session.items} == {TO_REVIEW}
    for files in ({}, {"-1": None}, {"x": None}, {"99": None}, {"0": None}):
        sent = json.dumps({"files": files}).encode(), {"Content-Type": "application/json"}
        assert page.raw("POST", page.path + "approve_all", *sent)[0] == 404


def test_a_video_among_several_files_plays_with_every_frame(cleaning):
    page, session = cleaning
    i = next(i for i, item in enumerate(session.items) if item.n_frames > 1)
    item = session.items[i]

    def small():
        about, pictures = page.get(f"moving/{i}").split(b"\n", 1)
        about, at, seen = json.loads(about), 0, []
        for size in about["sizes"]:
            seen.append(cv2.imdecode(np.frombuffer(pictures[at : at + size], np.uint8), cv2.IMREAD_UNCHANGED))
            at += size
        assert at == len(pictures)
        return about["pace"], seen

    frames = session.frames(i)
    for fps, together in ((20, 1), (30, 2)):
        item.fps = fps
        pace, seen = small()
        assert pace == pytest.approx(fps / together) and len(seen) == math.ceil(len(frames) / together)
        for n in (0, len(seen) - 1):
            expected = frames[n * together : (n + 1) * together].max(axis=0)
            expected = cv2.resize(expected, seen[n].shape[1::-1], interpolation=cv2.INTER_AREA)
            assert max(seen[n].shape) <= MOVING and np.abs(seen[n].astype(float) - expected).mean() < 5
    # It comes although somebody holds the session, and says in plain words when the file is gone
    with session.lock:
        small()
    session.forget_frames()
    item._open = lambda: None
    item.source.rename(item.source.with_suffix(".away"))
    status, _, answer = page.raw("GET", page.path + f"moving/{i}")
    assert status == 400 and b"This file cannot be displayed" in answer


@pytest.fixture
def cleaning(raw_scans, tmp_path):
    folder = shutil.copytree(raw_scans, tmp_path / "scans")
    (folder / "report.dcm").write_bytes(b"not a scan")
    with Server(CleanPage(load_files(folder))) as server:
        yield Browser(server), server.page.session


def test_approving_and_taking_it_back(cleaning):
    page, session = cleaning
    state = page.get("state")
    assert len(state["files"]) == 4 and len(state["problems"]) == 1
    assert not any(word in json.dumps(state) for word in ("Anna", "Testcase", "TESTCASE", "4711-0815"))
    assert page.send("back") == {}
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 32)
    session.items[i].text[480, 400, 560, 420] = [3]  # as if a word was found over the tissue
    words = [text for text in page.get(f"open/{i}")["text"] if text["inside"]]
    assert words and not any(text["stays"] for text in words)
    file = page.send(f"text/{i}", boxes=[text["box"] for text in words], keep=True)
    assert all(text["stays"] for text in file["text"] if text["inside"]) and 5 <= file["fps"] <= 30
    assert "changed elsewhere" in page.send(f"approve/{i}", corners=None, stays=[])["error"]
    assert session.items[i].status == TO_REVIEW
    stays = [text["box"] for text in file["text"] if text["stays"]]
    assert page.send(f"approve/{i}", corners=file["corners"], stays=stays)["status"] == APPROVED
    # A change of the area takes the approval back
    assert page.send(f"text/{i}", boxes=[words[0]["box"]], keep=False)["status"] == TO_REVIEW
    assert "No text was detected" in page.send(f"text/{i}", boxes=[[1, 2, 3, 4]], keep=True)["error"]
    # Going back takes the newest decision back, and then the one before
    other = (i + 1) % 4
    page.send(f"approve/{i}", corners=file["corners"], stays=stays)
    assert page.send(f"skip/{other}")["status"] == SKIPPED
    for expected in (other, i):
        [(number, answer)] = page.send("back").items()
        assert (int(number), answer["status"]) == (expected, TO_REVIEW)
    assert page.send("back") == {}


@needs_rights
def test_the_page_is_told_if_a_decision_could_not_be_saved(cleaning):
    page, session = cleaning
    session.remember_decisions()
    private = session.folder / PRIVATE_FOLDER
    assert page.send("skip/0")["unsaved"] is False
    files = [*private.glob("PRIVATE_review_decisions*")]
    for path in files:
        path.chmod(0o400)  # as if the disk were full
    private.chmod(0o500)
    try:
        assert page.send("skip/1")["unsaved"] is True
        assert page.send("shape/2", shape=RECTANGLE)["unsaved"] is True
    finally:
        private.chmod(0o700)
        for path in files:
            path.chmod(0o600)
    assert [answer["unsaved"] for answer in page.send("back").values()] == [False]
    later = load_files(session.folder)
    later.remember_decisions()
    assert [item.status for item in later.items[:2]] == [SKIPPED, TO_REVIEW] and later.items[2].area_shape == RECTANGLE


def test_the_page_shows_the_area_that_will_be_kept(cleaning):
    page, session = cleaning
    for i, item in enumerate(session.items):
        file = page.get(f"open/{i}")
        shown = np.zeros(item.shape, np.uint8)
        # Pixel centers are at .5 on the page
        lines = [np.round((np.array(line) - 0.5) * 16).astype(np.int32) for line in file["area"]]
        cv2.fillPoly(shown, lines, 1, shift=4)
        assert (shown != item.keep).mean() < 0.004
    fan = next(i for i, item in enumerate(session.items) if item.area_shape == FAN)
    x, y = session.items[fan].corners["lower_right"]
    look = page.send(f"look/{fan}", corner="lower_right", x=x - 50, y=y - 30)
    assert session.items[fan].corners["lower_right"] == (x, y)  # looking changes nothing
    moved = page.send(f"move/{fan}", corner="lower_right", x=x - 50, y=y - 30)
    assert moved["corners"] == look["corners"] and moved["corners"]["lower_right"] == [x - 50, y - 30]
    assert page.send(f"shape/{fan}", shape=RECTANGLE)["shape"] == RECTANGLE
    corners = page.send(f"move/{fan}", corner="upper_left", x=20, y=30)["corners"]
    assert corners["upper_left"] == [20, 30] and corners["lower_left"][0] == 20 and corners["upper_right"][1] == 30
    assert page.send(f"shape/{fan}", shape=WHOLE)["corners"] is None
    heart = next(i for i, item in enumerate(session.items) if item.area_shape == POINTED)
    corners = page.send(f"move/{heart}", corner="upper_right", x=500, y=90)["corners"]
    assert corners["upper_left"] == corners["upper_right"] == [500, 90]
    assert page.send(f"shape/{heart}", shape=FAN)["shape"] == FAN and page.get("state")["shapes"] == list(SHAPES)
    star = b'{"shape": "Star"}', {"Content-Type": "application/json"}
    assert page.raw("POST", f"{page.path}shape/{fan}", *star)[0] == 404


def test_overviews_show_letters_of_a_single_frame(cleaning):
    page, session = cleaning
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 32)
    frames = session.frames(i)
    brightest = cv2.imdecode(np.frombuffer(page.get(f"brightest/{i}"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(brightest, frames.max(axis=0))
    assert (
        cv2.imdecode(np.frombuffer(page.get(f"darkest/{i}"), np.uint8), cv2.IMREAD_UNCHANGED).shape == frames.shape[1:]
    )
    assert page.raw("GET", f"{page.path}frame/{i}/32")[0] == 404


def remove(path):
    """Windows deletes no file that is being read, as the app does ahead of the person, or a virus scanner."""
    for _ in range(100):
        try:
            return path.unlink()
        except PermissionError:
            time.sleep(0.1)
    path.unlink()


@pytest.mark.parametrize("gone", [False, True])
def test_a_file_that_was_damaged_after_loading_is_not_named(gone, cleaning, capfd):
    page, session = cleaning
    page.get(f"open/{len(session.items) - 1}")  # the pictures of this file are in memory, those of the others are not
    for item in session.items:
        item.source.write_bytes(f"broken {SECRET}".encode())
        if gone:
            remove(item.source)
    for i, item in enumerate(session.items[:-1]):
        for address in ("open/{}", "frame/{}/0", "brightest/{}"):
            status, _, answer = page.raw("GET", page.path + address.format(i))
            assert status == 400 and b"This file cannot be displayed" in answer
            assert not any(word in answer.decode() for word in (item.source.name, str(item.source.parent), SECRET))
        assert page.raw("GET", f"{page.path}glance/{i}")[0] == 200  # made while the file was open
        for address in ("metadata", "originals") if item.kind == "DICOM" else ():
            status, _, answer = page.raw("GET", f"{page.path}{address}/{i}")
            assert status == 400
            assert not any(word in answer.decode() for word in (item.source.name, str(item.source.parent), SECRET))
    printed = "".join(capfd.readouterr())
    assert not any(word in printed for word in ("Anna", "Testcase", "TESTCASE"))


def test_a_change_waits_for_the_approval_before_it(cleaning, monkeypatch):
    # Both can be under way at once. The approval was meant for the area before the change, so it must not outlast it
    page, session = cleaning
    i = next(i for i, item in enumerate(session.items) if item.n_frames == 1 and item.area_shape == FAN)
    file, really_approve, changes = page.get(f"open/{i}"), session.approve, []

    def approve(i):
        changes.append(threading.Thread(target=page.send, args=(f"shape/{i}",), kwargs={"shape": WHOLE}))
        changes[0].start()
        changes[0].join(1)
        really_approve(i)

    monkeypatch.setattr(session, "approve", approve)
    page.send(f"approve/{i}", corners=file["corners"], stays=[])
    changes[0].join(30)
    assert (session.items[i].area_shape, session.items[i].status) == (WHOLE, TO_REVIEW)


def test_no_warning_of_a_library_quotes_a_header(tmp_path, recwarn, caplog):
    (tmp_path / "scans").mkdir()
    path = tmp_path / "scans" / "a.dcm"
    synthetic.write_dicom(path, synthetic.gallbladder().frames, "A", "1", "19500201", "F")
    file = pydicom.dcmread(path)
    file.SpecificCharacterSet = "ISO_IR 100"
    file.save_as(path)
    path.write_bytes(path.read_bytes().replace(b"ISO_IR 100", b"Testcase A"))
    session = load_files(tmp_path / "scans")
    assert len(session.items) == 1
    with Server(CleanPage(session)) as here:
        Browser(here).raw("GET", Browser(here).path + "glance/0")
        Browser(here).get("metadata/0")
    assert not any("Testcase" in str(warning.message) for warning in recwarn) and "Testcase" not in caplog.text


def test_saving(cleaning):
    page, session = cleaning
    page.server.page.options = frozenset(OPTIONS)  # as chosen on the front page
    assert "error" in page.send("save")
    for i in range(len(session.items)):
        file = page.get(f"open/{i}")
        page.send(f"approve/{i}", corners=file["corners"], stays=[])
    before = page.get("before_saving")
    assert before["scanners"] == ["Made-up Scanners Model 7"]
    assert (before["approved"], before["waiting"], before["problems"], before["dicom"]) == (4, 0, 1, True)
    assert before["preset"] == "Research" and "Sex" in before["fields"]
    saved = page.send("save")
    assert saved["written"] == 4 and "KEEP PRIVATE" in saved["summary"]
    found = follow_the_last_search(page)
    assert not any(word in json.dumps([saved["summary"], found]) for word in ("Anna", "Testcase", "4711-0815"))
    assert page.get("before_saving")["withdrawn"] == 0
    for i in range(len(session.items)):
        page.send(f"skip/{i}")
    before = page.get("before_saving")
    assert (before["approved"], before["withdrawn"]) == (0, 4)
    assert page.send("save")["written"] == 0 and page.get("before_saving")["withdrawn"] == 0


def test_the_front_page_counts_the_fields_of_a_folder_and_shows_no_value(raw_scans, tmp_path):
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    path = next(path for path in scans.rglob("*") if path.is_file() and path.suffix == "")
    file = pydicom.dcmread(path)
    for number in (1, 2):  # beside the one that is there already
        file.private_block(0x0011, "ACME", create=number == 1).add_new(number, "LO", "Testcase")
    file.save_as(path)
    (scans / "damaged.dcm").write_bytes(b"Testcase")
    with Server(StartPage(tmp_path)) as here:
        page = Browser(here)
        assert page.raw("GET", page.path + "fields")[0] == 404
        page.send("read_fields", folder=str(scans))
        when(lambda: page.get("fields")["over"])
        found = page.get("fields")
        assert (found["done"], found["dicom"], found["unread"]) == (5, 2, 1)
        fields = {field["label"]: field for field in found["fields"]}
        assert fields["Private fields"]["count"] == 3 and fields["Private fields"]["what"] == "removed"
        assert fields["Patient's Name"]["what"] == "replaced" and fields["Patient's Birth Date"]["what"] == "removed"
        assert fields["Patient's Sex"]["option"] == "sex"
        said = json.dumps(found)
        assert not any(word in said for word in ("Testcase", "Anna", "4711", "Made-up"))
        assert "error" in page.send("read_fields", folder=str(tmp_path / "nowhere"))


def test_a_chosen_folder_is_looked_at_once(raw_scans, tmp_path, monkeypatch):
    """On a network drive, or with a virus scanner, every file that is asked for or opened takes some milliseconds."""
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    (scans / "masks").mkdir()
    shutil.copy(raw_scans / "IM_0001", scans / "masks" / "IM_0001")  # not counted as a scan, but its fields are shown
    (scans / "notes").write_text("Testcase")
    files = {str(path) for path in scans.rglob("*") if path.is_file()}
    asked, opened, walks, stat, open_file = [], [], [], os.stat, Path.open
    monkeypatch.setattr(os, "stat", lambda path, *a, **k: asked.append(str(path)) or stat(path, *a, **k))
    monkeypatch.setattr(Path, "open", lambda path, *a, **k: opened.append(str(path)) or open_file(path, *a, **k))
    for module in (folders, start):
        monkeypatch.setattr(module, "scans_in", lambda folder: walks.append(folder) or scans_in(folder))
    page = StartPage(tmp_path)
    assert page.usual(str(scans))["scans"] == "2 DICOM files, 1 image, 1 video and 1 mask file"
    assert not files & {*asked}
    page.read_fields(str(scans))
    when(lambda: page.fields()["over"])
    assert (page.fields()["done"], page.fields()["dicom"], page.fields()["unread"]) == (6, 3, 0)
    assert len(walks) == 1
    for path, times in Counter(path for path in opened if path in files).items():
        # Once for the header. Without an ending, a file also has to be opened to see what it is
        assert times <= (1 if Path(path).suffix else 2)
    page.read_fields(str(scans))  # asked again later, when there can be other files
    assert len(walks) == 2


def test_the_answers_come_without_a_wait(small):
    """Over a connection that stays open, each answer took 40 ms, because its second part waited for the first."""
    line, times = http.client.HTTPConnection("127.0.0.1", small.server.port, timeout=30), []
    for i in range(30):
        begin = time.perf_counter()
        line.request("GET", f"{small.path}number/{i}")
        assert json.loads(line.getresponse().read()) == {"i": i}
        times.append(time.perf_counter() - begin)
    line.close()
    assert sorted(times)[10] < 0.03


def test_the_fields_chosen_on_the_front_page_are_what_is_written(raw_scans, tmp_path):
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    with Server(StartPage(tmp_path)) as here:
        page = Browser(here)
        wrong = json.dumps({"folder": str(scans), "keep": ["name"]}).encode(), {"Content-Type": "application/json"}
        assert page.raw("POST", page.path + "clean", *wrong)[0] >= 400
        page.send("clean", folder=str(scans), keep=["sex", "model"])
        page.load()
        when(lambda: page.get("state")["complete"])
        session = here.page.session
        when(lambda: not any(item.search == "searching" for item in session.items))
        for i in range(len(session.items)):
            session.approve(i)
        assert page.get("before_saving")["preset"] == "Custom"
        folder = page.send("save")["folder"]
        copies = [pydicom.dcmread(path) for path in Path(folder).rglob("*.dcm")]
        assert len(copies) == 2
        for copy in copies:
            assert copy.PatientSex and copy.ManufacturerModelName == "Model 7" and not copy.Manufacturer
            assert "PatientAge" not in copy and "SequenceOfUltrasoundRegions" not in copy and not copy.StudyDate
        page.send("leave")
        page.load()
        assert page.get("state")["keep"] == ["sex", "model"]  # as it was left


def test_the_output_chosen_on_the_front_page_is_what_is_written(raw_scans, tmp_path):
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    with Server(StartPage(tmp_path)) as here:
        page = Browser(here)
        told = page.send("usual", folder=str(scans))
        assert told["marked"] == str(tmp_path / "clean_files_MAY_CONTAIN_PHI")
        assert [(row["name"], row["number"], row["may_stay"]) for row in told["tree"]] == [
            ("Testcase_Anna_1950", 1, False)
        ]
        for wrong in ({"layout": "other"}, {"kept_folders": ["Testcase_Anna_1950"]}):
            sent = json.dumps({"folder": str(scans), **wrong}).encode(), {"Content-Type": "application/json"}
            assert page.raw("POST", page.path + "clean", *sent)[0] >= 400
        assert "at least one" in page.send("clean", folder=str(scans), outside=False, text=False)["error"]
        assert "MAY_CONTAIN_PHI" in page.send("clean", folder=str(scans), to=told["to"], layout="original")["error"]
        here.page.classes = ("Echo",)  # given with the command; the page sends the name as the folder has it
        page.send("clean", folder=str(scans), text=False, layout="original", kept_folders=["echo"])
        page.load()
        when(lambda: page.get("state")["complete"])
        session = here.page.session
        for i in range(len(session.items)):
            session.approve(i)
        before = page.get("before_saving")
        assert (before["folders"], before["keeps_text"], before["keeps_outside"]) == ("original", True, False)
        assert (Path(page.send("save")["folder"]) / "Testcase_Anna_1950" / "echo_a4c.dcm").is_file()
        page.send("leave")
        page.load()
        state = page.get("state")
        assert (state["layout"], state["text"], state["outside"]) == ("original", False, True)


def follow_the_last_search(page: Browser) -> str:
    when(lambda: page.get("searched")["over"])
    said = page.get("searched")
    assert said["done"] == said["total"] > 0
    return said["found"]


@pytest.fixture
def saved(cleaning, monkeypatch) -> Iterator[tuple[Browser, threading.Event]]:
    """A page whose clean files are written. The last search in them waits for the event."""
    page, session = cleaning
    go_on, really = threading.Event(), privacy_check._details
    monkeypatch.setattr(privacy_check, "_details", lambda *asked: go_on.wait(60) and really(*asked))
    for i in range(len(session.items)):
        session.approve(i)
    page.send("save")
    yield page, go_on
    go_on.set()


def test_the_last_search_ends_with_the_app(saved):
    page, go_on = saved
    search = page.server.page.last_search
    page.server.stop()
    go_on.set()
    when(lambda: not any(thread.name == "ultrasound_deidentification last search" for thread in threading.enumerate()))
    assert not search.state()["over"]


def test_no_last_search_begins_if_the_app_ends_during_the_saving(cleaning, monkeypatch):
    page, session = cleaning
    page, is_saving, go_on, really = page.server.page, threading.Event(), threading.Event(), session.export
    monkeypatch.setattr(session, "export", lambda *a, **k: is_saving.set() or go_on.wait(60) and really(*a, **k))
    session.approve(0)
    saves, ends = threading.Thread(target=page.save), threading.Thread(target=page.close)
    saves.start()
    assert is_saving.wait(60)
    ends.start()
    ends.join(0.2)
    go_on.set()
    ends.join(60)
    assert page.last_search._stopped


def test_saving_again_begins_a_new_last_search(saved):
    page, go_on = saved
    first = page.server.page.last_search
    page.send("save")
    go_on.set()
    follow_the_last_search(page)
    assert page.server.page.last_search is not first and not first.state()["over"]


def test_a_last_search_that_fails_says_so(clean_scans, monkeypatch):
    def broken(*_, **__):
        raise OSError("Testcase_Anna.dcm")

    monkeypatch.setattr("ultrasound_deidentification.app.last_search.find_patient_details", broken)
    search = LastSearch(clean_scans)
    when(lambda: search.state()["over"])
    said = search.state()
    assert not said["clean"] and "ended early" in said["found"] and "Testcase" not in said["found"]


def test_the_front_page_leads_to_the_files(raw_scans, tmp_path):
    with Server(StartPage(raw_scans)) as server:
        page = Browser(server)
        state = page.get("state")
        assert (state["begin"], state["folders"], state["folder"]) == (False, [], str(raw_scans))
        assert state["keep"] == state["presets"]["Standard"] == [*STANDARD]
        assert "2 DICOM files, 1 image and 1 video" in page.send("usual", folder=str(raw_scans))["scans"]
        assert "does not exist" in page.send("usual", folder=str(tmp_path / "nowhere"))["error"]
        (tmp_path / "empty").mkdir()
        assert page.send("usual", folder=str(tmp_path / "empty"))["scans"] == "No scans found"
        (tmp_path / "empty" / "letter.txt").write_text("no scan")
        assert "no image or video" in page.send("clean", folder=str(tmp_path / "empty"))["error"]
        time.sleep(0.5)  # nothing is written into a folder that was chosen by mistake, also not a moment later
        assert [path.name for path in (tmp_path / "empty").iterdir()] == ["letter.txt"]
        scans = shutil.copytree(raw_scans, tmp_path / "scans")
        assert page.send("usual", folder=str(scans))["to"] == str(tmp_path / "clean_files")
        page.send("clean", folder=str(scans))
        assert isinstance(server.page, CleanPage)
        page.load()
        assert page.get("steps") is True
        page.send("leave")
        assert server.page.folders == (scans, tmp_path / "clean_files")


def test_the_review_stays_open_behind_the_front_page(raw_scans, tmp_path):
    scans, front = shutil.copytree(raw_scans, tmp_path / "scans"), StartPage(tmp_path)
    with Server(front) as server:
        page = Browser(server)
        assert page.get("state")["review"] is False
        assert page.raw("POST", page.path + "resume", b"{}", {"Content-Type": "application/json"})[0] == 404
        page.send("clean", folder=str(scans))
        first = server.page

        def back():
            page.load()
            page.send("leave")
            page.load()
            assert server.page is front and page.get("state")["review"] is True

        back()
        when(lambda: first.session.is_complete)  # it goes on
        assert not first.session.stopped
        page.send("resume")
        assert server.page is first
        for more in (
            {"to": str(tmp_path / "clean_files")},
            {"keep": ["sex"]},
            {"to": str(tmp_path / "other"), "layout": BY_PATIENT},
        ):  # the pictures are the same
            back()
            page.send("clean", folder=str(scans), may_resume=True, **more)
            assert server.page is first and (first.options == {"sex"}) == ("keep" in more)
        assert (first.out_dir, first.folders) == (tmp_path / "other", BY_PATIENT)
        opened = [first]
        for more in ({}, {"may_resume": True, "anew": True}, {"may_resume": True, "outside": False}):
            back()
            page.send("clean", **{"folder": str(scans)} | more)
            assert server.page not in opened and opened[-1].session.stopped and not server.page.session.stopped
            opened.append(server.page)
        back()
        (tmp_path / "empty").mkdir()
        assert "no image or video" in page.send("clean", folder=str(tmp_path / "empty"))["error"]
        assert opened[-1].session.stopped and page.get("state")["review"] is False
        page.send("clean", folder=str(scans), may_resume=True)
        last = server.page
        back()
    assert last.session.stopped  # the app has ended


def test_other_choices_for_the_copies_keep_the_review(raw_scans, tmp_path):
    """With 20,000 files, it took most of a minute until all of them were open again."""
    scans, front, other = shutil.copytree(raw_scans, tmp_path / "scans"), StartPage(tmp_path), tmp_path / "other"
    with Server(front) as server:
        page = Browser(server)
        page.send("clean", folder=str(scans))
        review = server.page
        when(lambda: review.session.is_complete)
        for i, item in enumerate(review.session.items):
            if not item.undecided:
                review.session.approve(i)
        review.save()
        page.load()
        page.send("leave")
        page.load()
        page.send(
            "clean", folder=str(scans), to=str(other), keep=["sex"], layout=BY_PATIENT, lossless=True, may_resume=True
        )
        page.load()
        said = page.get("before_saving")
        assert said["lossless"] is True and front.lossless
        assert (said["to"], said["folders"], said["withdrawn"]) == (str(other), BY_PATIENT, 0)
        assert said["fields"] == [OPTIONS["sex"].label] and said["approved"] == review.save()["written"] > 0
        copies = [*other.rglob("*.dcm")]
        assert copies and all(path.parent.name.startswith("patient") for path in copies)
        assert not any(pydicom.dcmread(path).get("Manufacturer") for path in copies)
        assert {pydicom.dcmread(path).file_meta.TransferSyntaxUID for path in copies} == {JPEG2000Lossless}


def test_a_review_that_a_second_tab_opened_meanwhile_keeps_its_choices(raw_scans, tmp_path, monkeypatch):
    scans, really = shutil.copytree(raw_scans, tmp_path / "scans"), start.check_folder
    asked, goes_on = threading.Event(), threading.Event()
    with Server(StartPage(tmp_path)) as server:
        first = Browser(server)
        first.send("clean", folder=str(scans), to=str(tmp_path / "one"))
        first.load()
        first.send("leave")
        first.load()
        monkeypatch.setattr(start, "check_folder", lambda *a, **k: asked.set() or goes_on.wait(10) and really(*a, **k))
        with ThreadPoolExecutor(1) as pool:
            sent = {"folder": str(scans), "to": str(tmp_path / "two"), "may_resume": True}
            kind = {"Content-Type": "application/json"}
            answer = pool.submit(first.raw, "POST", first.path + "clean", json.dumps(sent).encode(), kind)
            assert asked.wait(10)
            second = Browser(server)
            second.send("resume")
            goes_on.set()
            assert answer.result()[0] == 409
        second.load()
        assert second.get("before_saving")["to"] == str(tmp_path / "one")


def test_the_app_ends_during_a_review_that_was_left_once(raw_scans, tmp_path):
    scans = shutil.copytree(raw_scans, tmp_path / "scans")
    with Server(StartPage(tmp_path)) as server:
        page = Browser(server)
        page.send("clean", folder=str(scans))
        review = server.page
        for step in ("leave", "resume"):
            page.load()
            page.send(step)
        assert server.page is review and not review.session.stopped
    assert review.session.stopped


def test_who_asks_twice_for_the_same_page_does_not_close_it(raw_scans, tmp_path):
    scans, front = shutil.copytree(raw_scans, tmp_path / "scans"), StartPage(tmp_path)
    with Server(front) as server:
        Browser(server).send("clean", folder=str(scans))
        review = server.page
        review.leave()
        with pytest.raises(OldPage):
            review.leave()
        front.resume()
        with pytest.raises(OldPage):
            front.resume()
        assert server.page is review and not review.session.stopped


@needs_rights
def test_what_counts_is_the_place_that_was_chosen_for_the_copies(raw_scans, tmp_path):
    """An output folder without write permission was noticed only after all files were reviewed, and a good one was
    refused if the place next to the scans was closed."""
    folder, other = shutil.copytree(raw_scans, tmp_path / "ward/scans"), tmp_path / "other"
    other.mkdir()
    for shut, out, said in (
        (other, other / "new", "The output folder is read-only"),
        (other, other, "The output folder is read-only"),
        (other, folder.parent / "new", ""),
        (folder.parent, other / "new", ""),
        (folder.parent, folder.parent / "new", "The new files are saved next to this folder"),
    ):
        shut.chmod(0o555)
        try:
            with Server(StartPage()) as server:
                page = Browser(server)
                assert page.send("clean", folder=str(folder), to=str(out)).get("error", "").startswith(said)
                assert isinstance(server.page, CleanPage) == (not said)
        finally:
            shut.chmod(0o755)


def test_two_folders_are_opened_at_once(raw_scans, tmp_path, monkeypatch):
    folders = [shutil.copytree(raw_scans, tmp_path / name) for name in ("slow", "fast")]
    has_begun, go_on, really_load = threading.Event(), threading.Event(), start.load_in_background

    def load(folder, *args):
        if folder.name == "slow":
            has_begun.set()
            assert go_on.wait(60)
        return really_load(folder, *args)

    monkeypatch.setattr(start, "load_in_background", load)
    with Server(StartPage()) as here:
        first = Browser(here)
        slow = threading.Thread(
            target=first.raw,
            args=(
                "POST",
                f"{first.path}clean",
                json.dumps({"folder": str(folders[0])}).encode(),
                {"Content-Type": "application/json"},
            ),
        )
        slow.start()
        assert has_begun.wait(60)
        second = Browser(here)
        second.send("clean", folder=str(folders[1]))
        second.load()
        go_on.set()
        slow.join(60)
        when(lambda: second.get("state")["complete"])
        assert here.page.session.folder == folders[1] and len(second.get("state")["files"]) == 4


def test_ending_the_app_ends_the_opening_of_files(raw_scans, tmp_path, monkeypatch):
    folder, go_on, sessions = shutil.copytree(raw_scans, tmp_path / "scans"), threading.Event(), []
    monkeypatch.setattr("ultrasound_deidentification.deidentify.kind_of", lambda path: go_on.wait(60) and "")
    really = start.load_in_background
    monkeypatch.setattr(start, "load_in_background", lambda *a: sessions.append(really(*a)) or sessions[-1])
    here = Server(StartPage())
    asks = threading.Thread(target=Browser(here).send, args=("clean",), kwargs={"folder": str(folder)})
    asks.start()
    when(lambda: here.page._opening)
    here.stop()
    assert sessions[0].stopped
    asks.join(10)  # the answer comes although no file is open yet
    assert not asks.is_alive()
    go_on.set()


def test_the_app_runs_until_it_is_ended(tmp_path, capsys):
    page = StartPage(tmp_path)
    running = threading.Thread(target=run, args=(page, False))
    running.start()
    said = ""
    while "Ctrl+C" not in said:
        time.sleep(0.01)
        said += capsys.readouterr().out
    assert running.is_alive() and page.server.url in said
    assert Browser(page.server).get("state")["folder"] == str(tmp_path)
    page.server.stop()
    running.join(5)
    assert not running.is_alive()


def test_the_home_folder_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    with Server(StartPage()) as server:
        assert "more than scans" in Browser(server).send("clean", folder=str(tmp_path))["error"]


def test_the_home_folder_is_refused_also_with_other_capital_letters(monkeypatch, tmp_path):
    """As on macOS, where both names lead to one folder, and `resolve` leaves the name as it was typed."""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path.with_name(tmp_path.name.upper()))
    monkeypatch.setattr("pathlib.Path.samefile", lambda one, other: str(one).lower() == str(other).lower())
    with pytest.raises(DataError, match="more than scans"):
        check_folder(tmp_path)


def test_the_command_starts_and_ends_the_app(raw_scans, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(Server, "wait", lambda server: started.append(server.page) or threading.Event().wait(0))
    assert command.main(["clean", str(raw_scans), "--classes", "healthy, disease", "--no-browser"]) == 0
    assert (started[0].begin, started[0].classes) == (True, ("healthy", "disease"))
    assert command.main(["--no-browser", "--port", "0"]) == 0
    assert "http://127.0.0.1:" in capsys.readouterr().out


def test_a_command_can_be_stopped(tmp_path, capsys, monkeypatch):
    """Ctrl+C gave twenty lines about threads."""

    def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("ultrasound_deidentification.privacy_check.find_patient_details", interrupted)
    assert command.main(["check", str(tmp_path)]) == 130
    assert capsys.readouterr().err == "\nStopped before the end.\n"


def test_the_command(raw_scans, tmp_path, capsys, monkeypatch):
    assert command.main(["check", str(raw_scans)]) == 2
    assert command.main(["clean", str(tmp_path / "nowhere")]) == 1
    capsys.readouterr()
    (tmp_path / "empty").mkdir()
    assert command.main(["check", str(tmp_path / "empty")]) == 1
    assert capsys.readouterr().err == "The folder contains no files, so nothing was checked.\n"
    for word in ("clean", "check"):  # it said that the folder does not exist
        assert command.main([word, str(raw_scans / "IM_0001")]) == 1
        assert capsys.readouterr().err == "This is a file. Choose the folder that contains it.\n"
    with pytest.raises(SystemExit):
        command.main(["--nonsense"])
    capsys.readouterr()
    monkeypatch.setattr(
        "ultrasound_deidentification.privacy_check.find_patient_details", lambda *_: (tmp_path / SECRET).read_bytes()
    )
    assert command.main(["check", str(tmp_path)]) == 1
    assert (said := capsys.readouterr().err) and SECRET not in said
