"""The command on the computers where it runs: their terminals, their letters, their folders."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from ultrasound_deidentification.__main__ import _parser
from ultrasound_deidentification.app.server import Page, Server, _handler, _Http

SOURCE = Path(__file__).parents[1] / "src"


def ultrasound_deidentification(*words: str, **settings: str) -> subprocess.CompletedProcess:
    """The command as a person starts it, in a process of its own, on a computer with these `settings`."""
    told = os.environ | {"PYTHONPATH": str(SOURCE)} | settings
    return subprocess.run(
        [sys.executable, "-m", "ultrasound_deidentification", *words], capture_output=True, env=told, timeout=120
    )


def test_the_check_needs_only_the_letters_of_every_terminal(raw_scans, tmp_path):
    """Windows cannot write Chinese letters into a file if the computer is set to western Europe."""
    folder = tmp_path / "Ärzte 医生"
    folder.mkdir()
    shutil.copy(raw_scans / "IM_0001", folder / "超声、医生.dcm")
    shutil.copy(raw_scans / "IM_0001", folder / "Müller.医生")
    done = ultrasound_deidentification("check", str(folder), PYTHONIOENCODING="ascii")
    assert done.returncode == 2 and done.stdout.isascii() and not done.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells a program whether its memory may be saved")
def test_the_command_leaves_no_memory_behind_and_an_import_changes_nothing(tmp_path):
    code = (
        "import ctypes; from ultrasound_deidentification.__main__ import main; "
        "may_be_saved = lambda: ctypes.CDLL(None).prctl(3, 0, 0, 0, 0); "
        f"before = may_be_saved(); main(['check', {str(tmp_path)!r}]); print(before, may_be_saved())"
    )
    told = os.environ | {"PYTHONPATH": str(SOURCE)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=told, timeout=120)
    assert done.stdout.split() == ["1", "0"]


def test_help_needs_only_the_letters_of_every_terminal():
    for words in (["--help"], ["clean", "--help"], ["check", "--help"]):
        done = ultrasound_deidentification(*words, PYTHONIOENCODING="ascii")
        assert done.returncode == 0 and done.stdout.isascii() and not done.stderr


@pytest.mark.parametrize("word", ["clean", "check"])
def test_an_empty_path_is_not_the_current_folder(word, capsys):
    """A script whose variable had no value got the result of another folder."""
    with pytest.raises(SystemExit) as end:
        _parser().parse_args([word, ""])
    assert end.value.code == 2 and "the path is empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("system", "screen", "opens"),
    [
        ("linux", "", False),
        ("linux", "DISPLAY", True),
        ("linux", "WAYLAND_DISPLAY", True),
        ("win32", "", True),
        ("darwin", "", True),
    ],
)
def test_without_a_desktop_no_browser_is_started(monkeypatch, system, screen, opens):
    """On a server, Python would start a browser for text, such as w3m, inside the terminal. It cannot show the page,
    and the address would never be printed."""
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda address: opened.append(address) or True)
    monkeypatch.setattr(sys, "platform", system)
    for name in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.setenv(name, ":0") if name == screen else monkeypatch.delenv(name, raising=False)
    with Server(Page()) as server:
        assert server.open_browser() == opens == bool(opened)


def test_many_connections_at_once_find_room():
    """A browser opens several at the same moment. One that finds the queue full tries again only after a second."""
    with Server(Page()) as server, _Http(("127.0.0.1", 0), _handler(server)) as busy:
        lines = [socket.create_connection(busy.server_address, timeout=0.5) for _ in range(40)]
        for line in lines:
            line.close()
