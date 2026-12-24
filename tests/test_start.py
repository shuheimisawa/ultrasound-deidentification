"""The command on the computers where it runs: their terminals, their letters, their folders."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ultrasound_deidentification.app.server import Page, Server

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


def test_help_needs_only_the_letters_of_every_terminal():
    for words in (["--help"], ["clean", "--help"], ["check", "--help"]):
        done = ultrasound_deidentification(*words, PYTHONIOENCODING="ascii")
        assert done.returncode == 0 and done.stdout.isascii() and not done.stderr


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
