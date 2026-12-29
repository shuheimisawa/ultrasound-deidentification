# Contributing

Reports, questions and changes are welcome. **Never attach patient files**, not even de-identified ones.

## Setup

```bash
uv sync
uv run pytest -n 4
uv run ruff check .
uv run ruff format .
```

`pytest -n 4` runs all tests without further requirements in four processes, which takes about 5 minutes. After a change
to a page, `npx prettier@3.10.3 --write "src/ultrasound_deidentification/app/static/*.js"` formats it; this requires
Node.js.

Some tests require a browser or dicom-validator. They are skipped if these are missing:

```bash
uv run --group full playwright install chromium firefox
uv run --group full pytest -n 4
TEST_BROWSER=firefox uv run --group full pytest -n 4 tests/test_*_in_browser.py
```

Run them before a commit. The workflow in `.github/workflows` runs them on Linux, Windows and macOS, and those in a browser
on Linux, but is switched off while the repository is private.

## Code structure

[docs/how_it_works.md](docs/how_it_works.md) follows one file through the program: the functions, the three networks, the
work in the background, the rules that the code enforces with their tests, and the list of modules.

**Dependencies point one way.** No module imports itself through others, and `config.py` imports no other module. The
program needs numpy, OpenCV, Pillow, pydicom, python-gdcm and nibabel. OpenVINO and ONNX Runtime make it faster, and it
works without them. `tests/test_structure.py` checks these rules.

**Module paths are part of the interface.** The README and the command line name modules by their path. The names in
use are listed in `tests/test_structure.py`. Names with a leading underscore, and the modules `_slicer` and `_models`,
can change at any time.

## Who has contributed

| Contributor | Contribution |
|---|---|
| Shuhei Misawa, author | The idea, the requirements and the decisions about what the program does and how it looks; trials of the program; responsible for the project |
| Claude, an AI model by Anthropic | Under the direction of the author: much of the code, the tests and the documentation, the training of the networks, and the marks in their training images |

The authors of the training images are credited in the
[model card](src/ultrasound_deidentification/_models/README.md#training-images). An AI model cannot take responsibility for
a work, so journals ask to name it like this, and not as an author.

## Principles

- **Nothing is copied by default.** A new field in a de-identified DICOM file requires a reason, a check of its content
  and a test: see [the five places](docs/how_it_works.md#three-frequent-questions).
- **A rule about what may be written has one place.** Add it to the
  [table of rules](docs/how_it_works.md#rules-that-the-code-enforces), with the test that fails without it.
- **Messages contain no identifiers**: no header value, no original file name.
- **Claims require measurements.** [docs/measurements.md](docs/measurements.md) names the script or test behind each
  number, or says that it is not in the repository. If a change affects a number, update it there.
- **Texts use the terms of the literature**, are concise and impersonal, and define a term where it first appears.
