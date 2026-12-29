"""The command ultrasound-deidentification. `python -m ultrasound_deidentification` does the same."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from ultrasound_deidentification import __version__
from ultrasound_deidentification.decoder import leave_no_memory
from ultrasound_deidentification.files import DataError

ABOUT = """De-identify ultrasound images in the browser.
All data are processed locally. Without a command, the app starts with its front page."""


def main(words: Sequence[str] | None = None) -> int:
    """Run the command. Returns 0 if all went well, 1 if something is wrong, 2 if the check found something, 130
    after Ctrl+C."""
    asked = _parser().parse_args(words)
    leave_no_memory()
    try:
        return asked.do(asked) or 0
    except KeyboardInterrupt:
        print("\nStopped before the end.", file=sys.stderr)
        return 130  # as the shell says it for a command that Ctrl+C has ended
    except DataError as error:
        print(error, file=sys.stderr)
    except OSError as error:  # without the name of the file, which could be the name of a patient
        why = error.strerror or type(error).__name__
        print(f"A file or folder could not be read or written: {why}.", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "ultrasound-deidentification", description=ABOUT, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.set_defaults(do=_app, begin=False, folder=None, classes="")
    parser.add_argument("--version", action="version", version=__version__)
    browser = argparse.ArgumentParser(add_help=False)
    for each in (parser, browser):
        each.add_argument(
            "--no-browser",
            action="store_true",
            default=argparse.SUPPRESS,
            help="only print the address, for example if the browser runs on another computer",
        )
        each.add_argument(
            "--port", type=int, default=argparse.SUPPRESS, help="a fixed port, for example for an SSH tunnel"
        )
    commands = parser.add_subparsers(title="commands", metavar="command")

    clean = commands.add_parser("clean", parents=[browser], help="de-identify the scans of a folder")
    clean.add_argument("folder", type=_folder)
    clean.add_argument(
        "--classes", default="", metavar="A,B", help="names of class folders to preserve, for example healthy,disease"
    )
    clean.set_defaults(begin=True)

    check = commands.add_parser("check", help="search a folder for residual identifiers before sharing it")
    check.add_argument("folder", type=_folder)
    check.set_defaults(do=_check)
    return parser


def _folder(text: str) -> Path:
    if not text.strip():  # such as a variable of a script that has no value. Python takes "" for the current folder
        raise argparse.ArgumentTypeError("the path is empty")
    return Path(text)


def _names(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


def _app(asked: argparse.Namespace) -> None:
    from ultrasound_deidentification.app import run
    from ultrasound_deidentification.app.start import StartPage
    from ultrasound_deidentification.originals import no_folder

    if asked.folder and not asked.folder.is_dir():
        raise no_folder(asked.folder)
    run(
        StartPage(asked.folder, asked.begin, _names(asked.classes)),
        not getattr(asked, "no_browser", False),
        getattr(asked, "port", 0),
    )


def _check(asked: argparse.Namespace) -> int:
    from ultrasound_deidentification.originals import list_files
    from ultrasound_deidentification.privacy_check import find_patient_details

    with _progress("Searching") as progress:
        found = find_patient_details(asked.folder, progress)
    if not found and not list_files(asked.folder):  # "no findings" would sound as if something had been checked
        raise DataError("The folder contains no files, so nothing was checked.")
    print(found)
    return 2 if found else 0


@contextmanager
def _progress(what: str) -> Iterator[Callable[[int, int], None]]:
    # One line that is written over again, and nothing if the output goes into a file
    def show(done: int, total: int) -> None:
        if sys.stderr.isatty():
            print(f"\r{what}: {done} of {total}", end="", file=sys.stderr, flush=True)

    yield show
    if sys.stderr.isatty():
        print("\r" + " " * 60 + "\r", end="", file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
