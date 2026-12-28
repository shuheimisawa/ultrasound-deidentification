"""The web server of the app, based on the standard library of Python.

It serves images of patients, which must not leave the computer. Therefore, it
  * is reachable from this computer only (127.0.0.1), never from the network,
  * answers only requests that contain the random key of the address, and only under its own host name: otherwise a page
    on the internet could make the browser request images,
  * listens only to the newest copy of a page: in an older tab, a decision could refer to images that are not displayed,
  * instructs the browser to keep no copies and to load nothing from other sources,
  * never repeats an unexpected error to the browser or the terminal, because it can contain file names and header
    values.
"""

from __future__ import annotations

import errno
import hmac
import inspect
import json
import os
import platform
import re
import secrets
import socket
import sys
import threading
import traceback
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from itertools import count
from pathlib import Path, PurePath

import cv2
import numpy as np

from ultrasound_deidentification.app.folder_window import has_screen
from ultrasound_deidentification.app.last_search import LastSearch
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.originals import quiet

# Hardly packed: the way from server to browser is short, and packing would make playing jerky. The second pair is
# IMWRITE_PNG_FILTER, IMWRITE_PNG_FILTER_NONE, by number because OpenCV 4.11 has no such names, and then ignores them
QUICKLY = [cv2.IMWRITE_PNG_COMPRESSION, 1, 19, 8]
LARGEST_REQUEST = 1 << 20  # bytes; the approval of six files with all their text is a few thousand
KINDS = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
HTML = "text/html; charset=utf-8"
ELSEWHERE = (
    "The application was opened again in another tab or window, and only the most recent one is active. To continue "
    "here instead, reload this page."
)
RULES = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
        "connect-src 'self'; base-uri 'self'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
}


class OldPage(DataError):
    """Something was asked by a page that was opened again since, or that was followed by another one."""


@dataclass(frozen=True)
class File:
    """An answer that is not JSON."""

    content: bytes
    kind: str = "application/octet-stream"


def picture(frame: np.ndarray, longest: int | None = None) -> File:
    """A grey or RGB frame as PNG, without loss. `longest`: shrink it to so many pixels, for a list."""
    if longest and max(frame.shape[:2]) > longest:
        scale = longest / max(frame.shape[:2])
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.ndim == 3 else frame
    return File(cv2.imencode(".png", frame, QUICKLY)[1].tobytes(), "image/png")


def where_it_happened(error: Exception) -> str:
    """For an unexpected error: enough to find it, without its message, which can hold a name."""
    where = traceback.extract_tb(error.__traceback__)[-1]
    return f"{type(error).__name__} in {PurePath(where.filename).name}, line {where.lineno}"


def reads(method: Callable) -> Callable:
    """Marks a method of a `Page` that the browser may call to get something: /frame/3/12 calls frame(3, 12)."""
    method.verb = "GET"
    return method


def changes(method: Callable) -> Callable:
    """Marks a method of a `Page` that the browser may call to change something. What it sends along are named
    arguments, as JSON."""
    method.verb = "POST"
    return method


class Page:
    """One page of the app. The browser can call only the methods that are marked with `reads` or `changes`."""

    html = ""  # its file in the folder static
    server: Server  # set by `Server.show`
    last_search: LastSearch | None = None  # of the clean files, which goes on when another page takes over
    front: Page | None = None  # the front page, if the app began there

    def __init__(self) -> None:
        self._progress = (0, 0)

    def close(self) -> None:
        """Another page takes over, or the app ends. What still goes on in the background is not needed any more."""
        if self.last_search:
            self.last_search.stop()

    def end(self) -> None:
        """The app ends, and with it what goes on in the background of this page and of those behind it."""
        self.close()
        if self.front is not None and self.front is not self:
            self.front.end()

    def keeps_open(self, page: Page) -> bool:
        """Whether `page` stays open behind this one, which follows it."""
        return False

    def hand_over(self, page: Page) -> None:
        """Another page takes over. If the last search still goes on, its result is told there."""
        page.front = page.front or self.front
        if self.last_search and not self.last_search.was_told:
            page.last_search, self.last_search = self.last_search, None
        self.server.show(page, after=self)

    @reads
    def steps(self) -> bool:
        """False if there is no front page to go back to."""
        return self.front is not None

    @changes
    def leave(self) -> None:
        """Back to the front page."""
        if self.front is None:
            raise LookupError
        self.hand_over(self.front)

    def report(self, done: int, total: int) -> None:
        """For functions that tell how far they are."""
        self._progress = (done, total)

    @reads
    def progress(self) -> list[int]:
        """How far the long step is that runs right now."""
        return list(self._progress)

    @reads
    def searched(self) -> dict:
        """How far the last search of the clean files is. Nothing if there is none."""
        return self.last_search.state() if self.last_search else {}

    def answer(self, verb: str, name: str, numbers: list[int], sent: dict) -> object:
        """Call one marked method."""
        method = getattr(self, name, None) if re.fullmatch(r"[a-z][a-z_]*", name) else None
        if getattr(method, "verb", None) != verb:
            raise LookupError
        try:
            inspect.signature(method).bind(*numbers, **sent)
        except TypeError:
            raise LookupError from None
        with quiet:
            return method(*numbers, **sent)


class Server:
    """Shows one page until `stop`. Can be used with `with`."""

    def __init__(self, page: Page, port: int = 0):
        self.key, self._once = secrets.token_urlsafe(24), set()
        self._visits, self._changing = count(1), threading.Lock()
        self.show(page)
        try:
            self._http = _Http(("127.0.0.1", port), _handler(self))
        except (OSError, OverflowError):
            raise DataError(
                f"Port {port} is not available. Another program may be using it. Choose another, or omit the option."
            ) from None
        self.port = self._http.server_address[1]
        self.names = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self._thread = threading.Thread(
            target=self._http.serve_forever, name="ultrasound_deidentification app", daemon=True
        )
        self._thread.start()

    def show(self, page: Page, after: Page | None = None) -> None:
        """Another page from now on, at the same address. The browser has to load it again.

        `after`: the page that this one follows. A folder can take so long to open that the user has gone on with
        another one in a second tab. That one then stays.
        """
        page.server = self
        with self._changing:
            if after is not None and after is not self.page:
                if page is not self.page:  # asked twice for the same one, it is on the screen already
                    page.close()
                raise OldPage(ELSEWHERE)
            before, self.page, self._visit = getattr(self, "page", None), page, next(self._visits)
        if before is not None and not page.keeps_open(before):
            before.close()

    def load(self) -> File:
        """The page for the browser. From now on, only this copy of it is listened to.

        Its addresses begin with the number of this visit. So a second tab cannot answer for something that only the
        first one has shown, and a page that was followed by another one cannot act on the files of that one.
        """
        with self._changing:
            page, self._visit = self.page, next(self._visits)
            text = _static(page.html).content.decode()
            return File(text.replace("<head>", f'<head>\n<base href="{self._visit}/">', 1).encode(), HTML)

    def page_in(self, visit: int) -> Page:
        """The page that was loaded at this visit."""
        with self._changing:
            if visit != self._visit:
                raise OldPage(ELSEWHERE)
            return self.page

    @property
    def path(self) -> str:
        """The part of the address after the port. It holds the key."""
        return f"/{self.key}/"

    @property
    def url(self) -> str:
        """The address of the page while the server runs. Anyone who has it, on this computer, can see the pictures."""
        return f"http://127.0.0.1:{self.port}{self.path}"

    def open_browser(self) -> bool:
        """Open the page in the usual browser. Returns False if there is none."""
        if not has_screen():  # Python would start a browser for text inside the terminal, which cannot show the page
            return False
        # Other users of this computer can see the address with which a program is started, so it works only once
        once = secrets.token_urlsafe(24)
        with self._changing:
            self._once.add(once)
        return webbrowser.open(f"http://127.0.0.1:{self.port}/open/{once}")

    def use_up(self, once: str, port: int) -> bool:
        """True for a one-time key that was not used before. `port`: where the one who asks sits on this computer.

        Another user, who has read the key in the list of running programs, is turned away, and the key stays good.
        """
        with self._changing:  # of two who ask at the same moment, only one gets in
            known = next((key for key in self._once if hmac.compare_digest(key.encode(), once.encode())), None)
            if known is None or not _may_be_us(_user_at(port, self.port)):
                return False
            self._once.discard(known)
            return True

    def wait(self) -> None:
        """Until `stop` is called somewhere else, or Ctrl+C is pressed."""
        while self._thread.is_alive():
            self._thread.join(0.5)  # in short steps, because Windows does not interrupt a long one

    def stop(self) -> None:
        """End the server. The page stays open in the browser but gets no answers any more."""
        self.page.end()
        self._http.shutdown()
        self._http.server_close()

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


class _Http(ThreadingHTTPServer):
    daemon_threads = True
    # Connections that may wait until they are taken. The usual 5 are too few for a browser that opens several at once
    # while this program is busy: one that finds no room tries again only after a second
    request_queue_size = 128
    # On Windows, this setting would let another program listen at the same address and get the pictures
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request: object, client_address: object) -> None:
        """A browser that hangs up in the middle, for example when its tab is closed, is no error to tell about."""
        error = sys.exc_info()[1]
        # On macOS, "invalid argument" if it has hung up before this program looks at the connection
        if not isinstance(error, ConnectionError) and getattr(error, "errno", None) != errno.EINVAL:
            super().handle_error(request, client_address)


NOBODY = -1  # in place of the number of a user: the system lists all connections, and this one is not among them
CONNECTED = "01"  # after a program has hung up, Linux gives its connection to user 0


def _user_at(port: int, ours: int) -> int | None:
    """The number of the user whose program is connected from `port` to `ours`, or NOBODY. None if the system does not
    tell."""
    here = f"{int.from_bytes(socket.inet_aton('127.0.0.1'), sys.byteorder):08X}"
    found = None
    # Linux. Elsewhere, others do not see the address: Windows shows it to nobody else, and on macOS, Python hands it to
    # osascript through a pipe
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(table).read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        found = NOBODY
        for _, its_end, our_end, state, *more in map(str.split, lines):
            ends = its_end.endswith(f"{here}:{port:04X}") and our_end.endswith(f"{here}:{ours:04X}")
            if ends and state == CONNECTED:
                return int(more[3])
    # Under WSL, the browser of Windows can be connected without being listed here
    return None if "microsoft" in platform.release().lower() else found


def _may_be_us(user: int | None) -> bool:
    # The administrator can read everything anyway, and WSL passes on what the browser of Windows asks under this name
    return user is None or user in (0, os.getuid())


def _handler(server: Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keeps the connection open, which makes playing a video much smoother
        server_version, sys_version = "ultrasound_deidentification", ""
        # An answer goes out in two parts. Without this, the second one waits until the browser has confirmed the first,
        # which takes 40 ms or more, for every request
        disable_nagle_algorithm = True
        timeout = 120  # seconds; the browser opens a new connection when it needs one

        def do_GET(self) -> None:
            self._respond("GET")

        def do_POST(self) -> None:
            self._respond("POST")

        def log_message(self, *_: object) -> None:
            pass  # the addresses hold the key

        def _respond(self, verb: str) -> None:
            try:
                if self.headers.get("Host", "").lower() not in server.names:
                    return self._turn_away("Unknown host address.")
                first, _, rest = self.path.partition("?")[0].lstrip("/").partition("/")
                if first == "open" and verb == "GET" and server.use_up(rest, self.client_address[1]):
                    return self._send(302, {}, {"Location": server.path})
                if first == "open":
                    return self._turn_away("This address works only once. Open the address shown in the terminal.")
                if not hmac.compare_digest(first.encode(), server.key.encode()):
                    return self._turn_away("The address is incomplete. Restart the application to obtain a new one.")
                sent = self._sent() if verb == "POST" else {}
                if not rest and verb == "GET":
                    return self._send(200, server.load())
                visit, _, rest = rest.partition("/")
                name, *more = rest.split("/")
                if verb == "GET" and not more and PurePath(name).suffix in KINDS:
                    return self._send(200, _static(name))
                if not all(re.fullmatch(r"\d{1,9}", number, re.ASCII) for number in (visit, *more)):
                    raise LookupError
                result = server.page_in(int(visit)).answer(verb, name, [int(number) for number in more], sent)
                self._send(200, {} if result is None else result)
            except (KeyError, IndexError) as error:  # a mistake in this program, unlike the plain LookupError of a page
                self._send_unexpected(error)
            except LookupError:
                self._send(404, {"error": "Nothing exists at this address."})
            except OldPage as error:
                self._send(409, {"error": str(error)})
            except DataError as error:  # its messages are written for people and hold nothing about a patient
                self._send(400, {"error": str(error)})
            except (ConnectionError, TimeoutError):
                self.close_connection = True  # the browser has moved on, for example to the next scan
            except Exception as error:  # noqa: BLE001 - the page has to say something, and the app has to go on
                self._send_unexpected(error)

        def _send_unexpected(self, error: Exception) -> None:
            what = where_it_happened(error)
            print(f"Unexpected error: {what}", file=sys.stderr)
            self._send(500, {"error": f"The operation failed ({what}). Previously saved data are not affected."})

        def _turn_away(self, why: str) -> None:
            # Whatever was sent along is not even read
            self._send(403, {"error": why}, {"Connection": "close"})

        def _sent(self) -> dict:
            length = self.headers.get("Content-Length") or "0"
            if "Transfer-Encoding" in self.headers or not re.fullmatch(r"\d{1,20}", length, re.ASCII):
                self.close_connection = True
                raise LookupError
            if int(length) > LARGEST_REQUEST:
                self.close_connection = True
                raise DataError("The request is too large.")
            if not (content := self.rfile.read(int(length))):
                return {}
            try:
                # Only JSON that says it is JSON: a form on another website cannot send that kind
                is_json = self.headers.get("Content-Type", "").startswith("application/json")
                sent = json.loads(content) if is_json else None
            except ValueError:
                sent = None
            if not isinstance(sent, dict):
                raise LookupError
            return sent

        def _send(self, status: int, answer: object, more: dict[str, str] | None = None) -> None:
            file = answer if isinstance(answer, File) else File(json.dumps(answer).encode(), "application/json")
            try:
                self.send_response(status)
                headers = RULES | (more or {}) | {"Content-Type": file.kind, "Content-Length": str(len(file.content))}
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(file.content)
            except (ConnectionError, TimeoutError):
                self.close_connection = True

    return Handler


def _static(name: str) -> File:
    if not re.fullmatch(r"[a-z][a-z_]*\.[a-z]+", name):
        raise LookupError
    kind = KINDS.get(PurePath(name).suffix, HTML)
    try:
        return File(resources.files("ultrasound_deidentification.app").joinpath("static", name).read_bytes(), kind)
    except FileNotFoundError:
        raise LookupError from None
