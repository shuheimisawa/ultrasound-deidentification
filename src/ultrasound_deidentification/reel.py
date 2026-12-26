"""The file on the screen. Its first frames can be looked at while the others are still being opened."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ultrasound_deidentification.item import Item
from ultrasound_deidentification.originals import CHANGED, CHANGING, FileProblem, opened, quiet, stamp
from ultrasound_deidentification.who_is_who import digest_of


class Closed(BaseException):
    """Nobody looks at the file any more. No Exception, because those are taken for a damaged file."""


class Replaced(FileProblem):
    """The file was closed while somebody waited for it."""


class Reel:
    """The frames of a file, uint8 (T, H, W) or RGB (T, H, W, 3), from a thread that opens them in their order.

    Several threads can ask for them at once. An error that says what is wrong with the file reaches whoever asks.
    """

    def __init__(self, item: Item):
        self._item, self._news = item, threading.Condition()
        self._error: Exception | None = None
        self._is_closed = False
        frames = item._open()  # those that are open for the search anyway
        self._is_whole = frames is not None
        self._frames = np.empty((0, 0, 0), np.uint8) if frames is None else frames  # as many as there are
        if self._is_whole:
            return
        # A file with the same stamp was hardly changed, so its frames are shown while its bytes are still compared
        self._stamp = stamp(item.source)
        self._is_checked = self._stamp != item._stamp
        if self._is_checked and digest_of(item.source) != item._digest:
            raise FileProblem(CHANGED)
        threading.Thread(target=self._fill, name="ultrasound_deidentification reel", daemon=True).start()

    @property
    def has_failed(self) -> bool:
        """Whether some of the frames could not be opened, so that nobody can have seen them."""
        return self._error is not None

    def frame(self, t: int) -> np.ndarray:
        """One frame, as soon as it is there."""
        return self._once(lambda: t < len(self._frames))[t]

    def frames(self) -> np.ndarray:
        """All of them."""
        return self._once(lambda: False)

    def close(self) -> None:
        """Open no more frames, and free the memory."""
        with self._news:
            self._is_closed, self._frames = True, self._frames[:0].copy()
            self._news.notify_all()

    def _once(self, is_there: Callable[[], bool]) -> np.ndarray:
        with self._news:
            self._news.wait_for(lambda: self._is_closed or self._error or self._is_whole or is_there())
            if self._error:
                raise self._error
            if self._is_closed:
                raise Replaced("another file was opened in the meantime")
            return self._frames

    def _came(self, frames: np.ndarray, is_whole: bool = False) -> None:
        with self._news:
            if self._is_closed:
                raise Closed
            self._frames, self._is_whole = frames, is_whole
            self._news.notify_all()

    def _fill(self) -> None:
        item = self._item
        try:
            with ThreadPoolExecutor(1) as beside, quiet:
                digest = None if self._is_checked else beside.submit(digest_of, item.source)
                with opened(item.source, item.kind, waits=False, came=self._came) as picture:
                    frames = picture.frames
                if digest and digest.result() != item._digest:
                    raise FileProblem(CHANGED)
                if stamp(item.source) != self._stamp:
                    raise FileProblem(CHANGING)
            self._came(frames, is_whole=True)
        except Closed:
            pass
        except Exception as error:  # noqa: BLE001 - damaged files fail in many ways
            with self._news:
                self._error = error
                self._news.notify_all()
