"""The folder dialog of the operating system.

A page in a browser may not learn the path of a chosen folder, so the program opens the dialog itself, in a separate
process: the app continues meanwhile, and the page can close the dialog. Where a system has none, such as a computer
that is accessed over the network, `ask` returns None, and a person enters the path on the page. `show` opens the file
manager with a folder that was written.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

SHOWN = 3  # seconds after which a file manager that still runs has opened
SOON = 0.6  # seconds; no person closes a window faster, so it was never there
CANCELLED_ON_A_MAC = b"-128"  # the number of this answer; any other error means that there was no window
ON_A_MAC = (
    "on run argv",
    "tell me to activate",  # or the window opens behind the browser
    "set beginning to POSIX file (item 2 of argv) as alias",
    "POSIX path of (choose folder with prompt (item 1 of argv) default location beginning)",
    "end run",
)


class FolderWindow:
    """One open window."""

    def __init__(self, command: list[str]):
        self._began, self._reading = time.monotonic(), threading.Lock()
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # on Windows, no black window beside it
        )

    def answer(self, patience: float) -> str | None:
        """The path of the folder, or "" if the window was closed. None if it is still open after `patience`
        seconds. Raises OSError if the window could not be shown."""
        try:
            with self._reading:
                said, complaint = self._process.communicate(timeout=patience)
        except subprocess.TimeoutExpired:
            return None
        if self._process.returncode == 0:
            return os.fsdecode(said).rstrip("\r\n")
        if sys.platform == "win32":
            was_shown = False  # `_show_on_windows` ends without an error if somebody closes the window
        elif sys.platform == "darwin":
            was_shown = CANCELLED_ON_A_MAC in complaint
        else:
            was_shown = self._process.returncode == 1 and time.monotonic() - self._began > SOON
        if not was_shown:
            raise OSError("The folder window did not open.")
        return ""

    def close(self) -> None:
        """Take the window away, if it is still there."""
        for end in (self._process.terminate, self._process.kill):  # the second one if it does not listen to the first
            if self._process.poll() is None:
                end()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._process.wait(SOON)
        # Reads the rest and closes the pipes. If `answer` is still reading in another thread, it does that itself
        if self._reading.acquire(timeout=SOON):
            try:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._process.communicate(timeout=SOON)
            finally:
                self._reading.release()


def has_screen() -> bool:
    """False on a computer without a desktop, such as a server that is used over the network."""
    return sys.platform in ("win32", "darwin") or bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"))


def ask(title: str, folder: Path) -> FolderWindow | None:
    """Open the window, which begins in `folder`. None if this computer has none."""
    command = _command(title, folder)
    try:
        return FolderWindow(command) if command else None
    except OSError:
        return None


def show(folder: Path) -> bool:
    """Show what is in a folder, in the file manager of the system. False if this computer has none."""
    if not folder.is_dir():
        return False
    try:
        if sys.platform == "win32":
            os.startfile(folder)
            return True
        if sys.platform != "darwin" and not has_screen():
            return False
        opener = subprocess.Popen(
            ["open" if sys.platform == "darwin" else "xdg-open", str(folder)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # it stays open after the program has ended
        )
        return opener.wait(SHOWN) == 0
    except subprocess.TimeoutExpired:
        return True  # some file managers run until their window is closed
    except OSError:
        return False


def _command(title: str, folder: Path) -> list[str] | None:
    if sys.platform == "win32":  # Python comes with a library that opens the window of the Explorer
        return [sys.executable, "-I", __file__, title, str(folder)]
    if sys.platform == "darwin":
        return ["osascript", *(part for line in ON_A_MAC for part in ("-e", line)), title, str(folder)]
    if not has_screen():
        return None
    inside = os.path.join(folder, "")  # without the slash, the folder around it opens
    windows = {
        "zenity": ["zenity", "--file-selection", "--directory", f"--title={title}", f"--filename={inside}"],
        "kdialog": ["kdialog", "--title", title, "--getexistingdirectory", inside],
    }
    is_kde = "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
    wanted = sorted(windows, reverse=not is_kde)  # each desktop comes with its own
    return next((windows[name] for name in wanted if shutil.which(name)), None)


def _show_on_windows(title: str, folder: str) -> None:
    # Runs in the process of the window. Its answer is what it prints
    import ctypes
    import tkinter
    from tkinter import filedialog

    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # or the letters are blurred on a sharp screen
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # or the window opens behind the browser
    chosen = filedialog.askdirectory(parent=root, title=title, initialdir=folder, mustexist=True)
    sys.stdout.buffer.write(os.fsencode(chosen or ""))


if __name__ == "__main__":
    _show_on_windows(*sys.argv[1:])
