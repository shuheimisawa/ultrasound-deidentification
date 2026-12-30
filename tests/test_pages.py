"""What the pages of this repository say: links lead somewhere, commands exist, and the examples run."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from ultrasound_deidentification import __version__
from ultrasound_deidentification.__main__ import _parser
from ultrasound_deidentification.clean_copies import CLEAN_FOLDER
from ultrasound_deidentification.output_folders import FOLDERS_FILE
from ultrasound_deidentification.search import FOUND_FILE
from ultrasound_deidentification.session import DECISIONS_FILE
from ultrasound_deidentification.who_is_who import KEY_FILE, PRIVATE_FOLDER, UID_KEY_FILE

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / "src").rglob("*.md")])


def anchors(page: Path) -> list[str]:
    """The names that GitHub gives to the headings of a page."""
    titles = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), re.MULTILINE)
    return [re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles]


def test_links_lead_somewhere():
    assert len(PAGES) >= 6
    for page in PAGES:
        for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
            if not link.startswith("http"):
                name, _, part = link.partition("#")
                target = page.parent / name if name else page
                assert target.exists() and (not part or part in anchors(target)), f"{link} in {page.name}"


def test_the_code_map_names_every_module():
    page = (ROOT / "docs" / "how_it_works.md").read_text(encoding="utf-8").split("\n## Modules\n")[1]
    table = "\n".join(line for line in page.splitlines() if line.startswith("|"))
    named, package = set(re.findall(r"`([\w/]+\.(?:py|js))`", table)), ROOT / "src" / "ultrasound_deidentification"
    modules = {
        path.relative_to(package).as_posix() for folder in (package, package / "app") for path in folder.glob("*.py")
    }
    assert not {name for name in modules if "__" not in name} - named
    assert not {name for name in named if not (package / name).is_file()}


def test_all_files_name_the_same_version():
    for name, line in (("pyproject.toml", r'^version = "(.+)"$'), ("CITATION.cff", r"^version: (.+)$")):
        assert re.search(line, (ROOT / name).read_text(encoding="utf-8"), re.MULTILINE)[1] == __version__, name


def test_the_command_says_its_version(capsys):
    with pytest.raises(SystemExit):
        _parser().parse_args(["--version"])
    assert capsys.readouterr().out.strip() == __version__


def test_commands_exist():
    commands = [
        shlex.split(line, comments=True)
        for page in PAGES
        for block in re.findall(r"```bash\n(.+?)```", page.read_text(encoding="utf-8"), re.DOTALL)
        for line in block.splitlines()
    ]
    commands = [words[2:] if words[:2] == ["uv", "run"] else words for words in commands]
    ours = [words[1:] for words in commands if words[:1] == ["ultrasound-deidentification"]]
    assert {words[0] for words in ours if words} >= {"clean", "check"}
    for words in ours:
        _parser().parse_args(words)  # ends the test if a command or an option is unknown
    files = [word for words in commands for word in words if re.fullmatch(r"(scripts|tests)/\S+\.py", word)]
    assert len(files) >= 3 and all(any(ROOT.glob(name)) for name in files)


@pytest.mark.skipif(not (ROOT / ".git").exists() or not shutil.which("git"), reason="needs git and the repository")
def test_git_leaves_out_what_links_copies_to_patients():
    private = [
        f"my_scans/{PRIVATE_FOLDER}/{name}"
        for name in (KEY_FILE, UID_KEY_FILE, DECISIONS_FILE, FOUND_FILE, FOLDERS_FILE)
    ]
    paths = [*private, f"{CLEAN_FOLDER}/patient1.png"]
    done = subprocess.run(["git", "check-ignore", *paths], cwd=ROOT, capture_output=True, text=True)
    assert done.stdout.split() == paths


def test_the_examples_of_the_readme_run(raw_scans, tmp_path, monkeypatch, capsys):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    mask_of_a_copy, example = re.findall(r"```python\n(.+?)```", readme, re.DOTALL)
    shutil.copytree(raw_scans, tmp_path / "my_scans")
    monkeypatch.chdir(tmp_path)
    exec(example, {})
    copies = [path for path in (tmp_path / CLEAN_FOLDER).rglob("*") if path.suffix in (".dcm", ".png", ".avi")]
    assert len(copies) == 4 and "4 approved files" in capsys.readouterr().out
    name = copies[0].relative_to(tmp_path / CLEAN_FOLDER).as_posix()
    exec(mask_of_a_copy.replace("patient482913_1f0c9a7e.png", name), made := {})
    assert made["mask"].any()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_leaves_out_private_files_and_nothing_of_the_program(tmp_path):
    """A rule for the folders of a person once hid the networks of the program as well."""
    ours = [
        path.relative_to(ROOT).as_posix()
        for folder in ("src", "tests", "docs", "scripts", ".github")
        for path in (ROOT / folder).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and ".ipynb_checkpoints" not in path.parts
    ]
    private = [
        "scan.dcm",
        "PRIVATE_do_not_share/PRIVATE_names.csv",
        "clean_files/scan_1.png",
        "clean_files_2/scan_1.png",
        "clean_files_MAY_CONTAIN_PHI/scan_1.png",
    ]
    shutil.copy(ROOT / ".gitignore", tmp_path)
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    found = subprocess.run(
        ["git", "-C", tmp_path, "check-ignore", "--stdin"],
        input="\n".join([*ours, *private]).encode(),  # as text, Windows would end the lines in another way
        capture_output=True,
    )
    assert found.stdout.decode().split("\n")[:-1] == private
    assert "src/ultrasound_deidentification/_models/ultrasound_area.onnx" in ours
