"""The folder window of the operating system. No real one opens here: other commands take its place."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from pathlib import Path

import pytest

from test_trouble import needs_rights
from ultrasound_deidentification.app import folder_window
from ultrasound_deidentification.app.folder_window import (  # `ask` as it is, before conftest.py replaces it
    FolderWindow,
    ask,
    show,
)
from ultrasound_deidentification.app.folders import existing_folder, look_at
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.files import DataError


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


@pytest.fixture
def computer(monkeypatch):
    """A made-up computer: its system, its desktop, and the programs that it has."""

    def set_up(system: str, desktop: str = "GNOME", programs: tuple[str, ...] = (), screen: bool = True) -> None:
        monkeypatch.setattr(folder_window.sys, "platform", system)
        monkeypatch.setattr(
            folder_window.shutil, "which", lambda name: f"/usr/bin/{name}" if name in programs else None
        )
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", desktop)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.setenv("DISPLAY", ":0") if screen else monkeypatch.delenv("DISPLAY", raising=False)

    return set_up


@pytest.mark.parametrize(
    ("system", "desktop", "programs", "opened"),
    [
        ("linux", "ubuntu:GNOME", ("zenity", "kdialog"), "zenity"),
        ("linux", "KDE", ("zenity", "kdialog"), "kdialog"),
        ("linux", "KDE", ("zenity",), "zenity"),
        ("linux", "XFCE", ("kdialog",), "kdialog"),
        ("darwin", "", (), "osascript"),
        ("win32", "", (), sys.executable),
    ],
)
def test_every_system_opens_its_own_window(computer, tmp_path, system, desktop, programs, opened):
    computer(system, desktop, programs)
    command = folder_window._command("Input folder", tmp_path)
    assert command[0] == opened and any("Input folder" in part for part in command)
    assert any(str(tmp_path) in part for part in command)


@pytest.mark.parametrize("programs", [(), ("zenity",)], ids=["no program", "no screen"])
def test_without_a_window_there_is_nothing_to_wait_for(computer, tmp_path, programs):
    computer("linux", programs=programs, screen=not programs)
    assert ask("Input folder", tmp_path) is None


def test_a_name_never_becomes_part_of_a_program(computer, tmp_path):
    """Titles and folders are handed over as they are, also where the window is opened by a script."""
    name = tmp_path / '"; quit; --'
    for system in ("linux", "darwin", "win32"):
        computer(system, programs=("zenity",))
        command = folder_window._command("Scans", name)
        assert str(name) in command[-1] and not any(str(name) in part for part in command[:-1])


def test_the_chosen_folder_is_the_answer(tmp_path):
    folder = tmp_path / "Ärzte und Bilder"
    said = f"import sys; sys.stdout.buffer.write({str(folder)!r}.encode() + b'\\n')"
    assert Path(FolderWindow(python(said)).answer(20)) == folder


def test_a_window_that_somebody_closes_gives_no_folder(monkeypatch):
    monkeypatch.setattr(folder_window, "SOON", 0)
    closed = "import sys; sys.exit('execution error: User canceled. (-128)')"  # as on a Mac, and 1 as on Linux
    if sys.platform == "win32":
        closed = "pass"  # there, a program that fails was no window
    assert FolderWindow(python(closed)).answer(20) == ""


def test_a_window_that_never_opened_is_told_from_one_that_was_closed(monkeypatch):
    monkeypatch.setattr(folder_window, "SOON", 60)
    with pytest.raises(OSError, match="did not open"):
        FolderWindow(python("import sys; sys.exit(1)")).answer(20)
    with pytest.raises(OSError, match="did not open"):
        FolderWindow(python("import sys; sys.exit(5)")).answer(20)


def test_on_windows_a_program_that_fails_was_no_window(monkeypatch):
    """There, a closed window ends without an error. A slow computer can take longer than SOON until Python reports that
    a part for windows is missing, and the click would have done nothing."""
    monkeypatch.setattr(folder_window, "SOON", 0)
    window = FolderWindow(python("import a_part_that_is_missing"))
    monkeypatch.setattr(folder_window.sys, "platform", "win32")
    with pytest.raises(OSError, match="did not open"):
        window.answer(20)


def test_an_open_window_is_waited_for_and_can_be_closed():
    window = FolderWindow(python("import time; time.sleep(60)"))
    assert window.answer(0.1) is None
    window.close()
    assert window._process.wait(20) != 0
    window.close()  # a second time does no harm


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal that a program could ignore")
def test_nothing_is_left_of_a_closed_window():
    """Neither the process nor its pipes, also if it does not listen or its answer is waited for at that moment."""
    deaf = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"
    for code, is_read in (("import time; time.sleep(60)", False), ("import time; time.sleep(60)", True), (deaf, False)):
        window = FolderWindow(python(code))
        reader = threading.Thread(target=lambda window=window: suppressed(window), daemon=True)
        if is_read:
            reader.start()
        time.sleep(0.5)
        began = time.monotonic()
        window.close()
        assert time.monotonic() - began < 5
        if is_read:
            reader.join(5)
            assert not reader.is_alive()
        assert window._process.returncode is not None  # not asked for here: somebody has waited for its end
        assert window._process.stdout.closed and window._process.stderr.closed


def suppressed(window: FolderWindow) -> None:
    with contextlib.suppress(OSError):
        window.answer(20)


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The front page. Its window is the program in `page.program`, and `page.began` has the folders it began in."""
    page = StartPage(tmp_path)
    page.program, page.began = "", []

    def opened(title: str, folder: Path) -> FolderWindow:
        page.began.append(folder)
        return FolderWindow(python(page.program))

    monkeypatch.setattr(folder_window, "ask", opened)
    monkeypatch.setattr("ultrasound_deidentification.app.folders.PATIENCE", 0.2)
    yield page
    page.close()


def test_the_page_learns_what_was_chosen(page, tmp_path):
    full = tmp_path / "full"
    (full / "inside").mkdir(parents=True)
    for chosen, is_empty in ((full, False), (full / "inside", True)):
        page.program = f"import time; time.sleep(0.5); print({str(chosen)!r})"
        assert page.open_window("Input folder", str(full / "not there" / "deeper")) == {"opens": True}
        assert page.window() == {"waits": True}
        while (answer := page.window()).get("waits"):
            pass
        assert answer == {"folder": str(chosen), "takes": is_empty}
    assert page.began == [full, full]  # the nearest folder that exists


def test_the_files_of_this_program_are_no_scans(tmp_path, monkeypatch):
    private, hidden = tmp_path / "scans" / "PRIVATE_do_not_share", tmp_path / "scans" / ".hidden"
    for folder in (private, hidden, tmp_path / "scans" / "liver"):
        folder.mkdir(parents=True)
        for i in range(3):
            (folder / f"{i}.png").touch()
    monkeypatch.setattr("ultrasound_deidentification.app.folders.ENOUGH", 4)
    assert look_at(tmp_path / "scans").in_words == "3 images"


def test_choosing_begins_in_a_folder_that_exists(page, tmp_path):
    """Where the last folder was, there may be nothing any more: a drive that was unplugged, a home folder that is
    on the network. What a person has typed is never replaced by another folder."""
    page.folder = tmp_path / "unplugged" / "scans"
    page.open_window("Input folder")
    assert page.began == [tmp_path]
    with pytest.raises(DataError, match="does not exist"):
        page.usual(str(tmp_path / "unplugged"))


def test_a_folder_whose_name_ends_with_a_space_is_not_taken_for_another(page, tmp_path):
    """What is typed can have spaces around it, but a folder that was chosen has the name that it has."""
    if sys.platform == "win32":
        pytest.skip("Windows has no such names")
    (tmp_path / "scans").mkdir()
    (tmp_path / "scans ").mkdir()
    assert existing_folder(f"{tmp_path / 'scans'} ").name == "scans "
    (tmp_path / "scans ").rmdir()
    assert existing_folder(f' "{tmp_path / "scans"}" ').name == "scans"


def test_a_mistyped_path_is_no_unexpected_error(page, tmp_path, monkeypatch):
    """The home folder of nobody, a name that is too long, and a place that this user may not enter."""
    odd = ["~nobody_has_this_name/scans", str(tmp_path / ("a" * 5000)), "/a\0b"]
    for path in odd:
        with pytest.raises(DataError, match="does not exist|cannot be opened"):
            page.usual(path)
        with pytest.raises(DataError, match="cannot be saved there"):
            page.clean(str(tmp_path), f"{path}/copies")
        assert page.open_window("Input folder", path) == {"opens": True}
    assert page.began[1] == tmp_path

    def closed(*_: object, **__: object) -> None:
        raise PermissionError

    monkeypatch.setattr("pathlib.Path.stat", closed)
    with pytest.raises(DataError, match="denied|cannot be opened"):  # Python 3.14 does not tell them apart
        page.usual(str(tmp_path / "closed" / "scans"))
    monkeypatch.undo()


@needs_rights
def test_no_output_goes_into_a_folder_that_this_user_may_not_open(page, tmp_path):
    closed = tmp_path / "closed"
    closed.mkdir(mode=0)
    try:
        for path in (closed / "copies", closed / "inside" / "copies", tmp_path / ("a" * 300)):
            with pytest.raises(DataError, match="cannot be saved there"):
                page.clean(str(tmp_path), str(path))
    finally:
        closed.chmod(0o700)


def test_no_window_stays_open_when_the_page_ends(page):
    page.program = "import time; time.sleep(60)"
    page.open_window("Input folder")
    first = page._window._process
    page.open_window("Input folder")  # a second one takes the place of the first
    second = page._window._process
    assert first.wait(20) != 0 and second.poll() is None
    page.close()
    assert second.wait(20) != 0


def file_manager(folder: Path, code: str) -> None:
    """A made-up program that stands for the file manager of a system with Linux."""
    program = folder / "xdg-open"
    program.write_text(f"#!{sys.executable}\n{code}\n")
    program.chmod(0o755)


@pytest.mark.skipif(sys.platform in ("win32", "darwin"), reason="These have a file manager of their own")
def test_the_folder_with_the_copies_is_shown(monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("PATH", str(tmp_path))
    folder = tmp_path / "Ärzte & Bilder; ls"
    folder.mkdir()
    assert not show(folder)  # this computer has no file manager
    file_manager(tmp_path, "import sys, pathlib; pathlib.Path(__file__).with_name('said').write_text(sys.argv[1])")
    assert show(folder) and (tmp_path / "said").read_text() == str(folder)
    assert not show(tmp_path / "gone")
    file_manager(tmp_path, "import sys; sys.exit(3)")
    assert not show(folder)
    monkeypatch.setattr(folder_window, "SHOWN", 0.2)
    file_manager(tmp_path, "import time; time.sleep(1)")
    assert show(folder)  # it is still open
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert not show(folder)
