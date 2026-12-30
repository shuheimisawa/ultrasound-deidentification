# Ultrasound de-identification

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10 to 3.14](https://img.shields.io/badge/Python-3.10_to_3.14-blue.svg)](pyproject.toml)

**De-identification of B-mode ultrasound images and cine loops.** A local web application that requires no programming,
and a Python package. The program proposes what to retain of each file, a person approves every file, and only then is
a copy written.

> For research use only. Not a medical device, and not intended for diagnosis.
>
> The same patient can get a different new ID in another batch
> ([when this happens](#several-visits-or-an-exam-in-two-halves)).

![The Setup page: input and output folder, what is removed from the image, and the new names of the folders](docs/pictures/setup.png)

*The Setup page. All names in this picture are made up.*

![The Review page: six files at once, each with its original and its result, their labels, and one button to approve them all](docs/pictures/review_six.png)

![The Review page: the original with the area that is kept outlined in yellow, the result beside it, and labels](docs/pictures/review.png)

*The Review page. Left the original, right what the new file shows. All scans, names and numbers are made up.*

| Location of identifiers | Performed by the program | Decided by a person |
|---|---|---|
| Burned-in text | Detects the scan region and the text in it; sets everything outside the region and every detected text to black | Approval of every file; correction of the region; a click retains a text; a black box, drawn by hand, covers a text that was missed |
| DICOM header | Writes a new header from an allowlist, with random identifiers | Selection of the fields to retain: *Standard* (exam and pixel size), *Research* (also age, sex, scanner and shifted dates) or *Custom*. The new header of every file can be inspected before it is saved |
| Pixels of DICOM files | Saves the retained region as JPEG with quality 95 | *Save without loss* keeps the exact 8-bit values, for example for measurements of pixel values |
| Labels such as zone, view or maneuver, optional | Can suggest a label of your list that is typed on the image | Approval of the labels shown with each file; correction of wrong ones |
| File names, hidden parts of a file | New names; the copy is created from the pixels alone | |
| After writing | Searches the copies for residual identifiers | Review of the result before sharing |

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads), on
Linux, Windows, or macOS (13 and later on Apple silicon, 14 and later on Intel). No GPU is required.

```bash
git clone https://github.com/shuheimisawa/ultrasound-deidentification
cd ultrasound-deidentification
uv sync
uv run ultrasound-deidentification
```

The last command starts the app, which opens in the browser. `uv sync` installs exactly the versions of the packages
that were tested.

In the app, choose the folder with your scans and press *Start*. Look at each file, correct its region if necessary, and
press *Approve* or *Skip*. *Save copies* then writes the approved files.

**With an NVIDIA graphics card**, files are opened about 3 times and checked about 4 times as fast
([measurements](docs/measurements.md#processing-time-and-memory)). This needs a GeForce GTX 16, RTX 20 or a later card,
driver 580 or later, Linux or Windows on a 64-bit Intel or AMD processor, Python 3.11 or later, and additional packages
of 2.3 GB:

```bash
uv sync --extra gpu
```

The app then uses the card by itself, and says so in the terminal. If the card gives other results than the processor,
or fails, the processor does the work, and the terminal shows the reason.

**Update.** Close the app, and run `git pull` in its folder, then `uv sync`, or `uv sync --extra gpu` with a graphics
card. `uv run ultrasound-deidentification --version` says which version is installed, and [CHANGELOG.md](CHANGELOG.md)
what has changed.

Two commands start with a folder. `clean` goes straight to the review with the default settings, and writes to
`clean_files`. `check` searches any folder for residual identifiers, and changes nothing:

```bash
uv run ultrasound-deidentification clean my_scans
uv run ultrasound-deidentification check clean_files
```

For scripts, `check` ends with exit code 2 if it has findings, 0 if it has none and 1 after an error. `--help` lists the
other options, for example for a browser on another computer.

## Output

The copies are written to `clean_files` next to the folder with the originals, or to a folder of your choice. Original
files are never modified. The folder structure is kept, and folders receive neutral names such as `folder_01`, because
their names are often those of patients. Instead, the Setup page offers the original names, one folder for each patient,
or one folder for all files. After saving, *Open folder* shows the new files.

| Written | Content |
|---|---|
| A copy of each approved file | DICOM remains DICOM; single images become PNG; videos become AVI. All at the original resolution (an AVI gets one black row or column if a side is odd) and with 8 bits per channel, with names such as `patient482913_1f0c9a7e.dcm` |
| `patients.csv` | Which copies belong to the same patient, by random patient names |
| `fans.csv` | For each copy with a sector or curvilinear region: apex and radii in pixels, angles in degrees |
| `regions.csv` | For every copy, whatever its shape: the retained region in pixels. [One line of Python](#further-use) makes a mask of it |
| `labels.csv` | The labels of each copy, one column for each group such as `Zone`. Only with labels |
| `fields_report.csv` | What the new files contain, field by field |
| `PRIVATE_do_not_share/`, inside the folder with the originals | The tables that link copies and folders to originals, and the decisions of the review. It keeps the new names the same in a later run. Never share it |

### Which files belong to one patient

The program takes this from the patient ID in the DICOM header or, without one, from name and birth date. For other
files, it takes it from a file or folder name such as `patient012`. A file without any of these counts as a patient of
its own. A table `patients.csv` with the columns `file` and `patient` in the input folder takes precedence.

### Several visits, or an exam in two halves

For a longitudinal study, save every session to the same output folder, from an input folder of its own or from the same
one. A patient who is there already keeps the new name, and the time between the visits stays exact if the dates are
retained (*Research*, or *Custom*). The Setup page says when an output folder holds patients of other input folders, and
*Make one folder for each patient* puts all visits of a patient together. Good to know:

- **The same patient can get a different new ID in another batch**: if it is saved to another output folder or on
  another computer, or if the patient ID is missing or typed in another way. Check this before you count or compare
  patients over several batches. [More about this](docs/safety.md#known-limitations)
- Patients are recognized by the patient ID, by a full name with the birth date if there is no ID, or by their name in
  your `patients.csv`, and never by the name of a file or folder.
- Within one input folder, one ID is one patient. In two input folders, the same ID stands for two patients if the birth
  date or the issuer of the ID is another one, or if the name is another one and no birth date matches. The summary says
  so.
- This computer remembers the patients, so use the same computer and user account for all sessions. For sessions that
  were saved elsewhere or with a version before 0.3.0, open their input folders here once, until all files are loaded.
- Save each session to the output folder of the study first. An input folder that was saved to another place before
  keeps the names from there.

### Labels (optional)

Zones, views and maneuvers are often typed on the image, and are removed with all other text. With two settings on the
Setup page, they are saved in `labels.csv` instead. Both are off at first:

- *Add labels during the review*: a person chooses the labels of each file while looking at the original. You make the
  list on the Setup page, one label at a time, or begin with one of the 15 that come with the program: lung with 8 or 12
  zones, heart, eFAST, abdomen, kidneys, aorta, leg veins, carotid, thyroid, breast, pelvis, obstetrics, scrotum and
  joints. A list in the CSV form of SlicerUltrasound can be imported. The list is kept for the next folder, and can grow
  during the review.
- *Suggest labels from the text on the image*: a third network compares that text with the list, so that `r 1` is
  suggested as `R1`. The suggested labels are shown with each file, with a dashed border, and approving the file accepts
  them. Look at them, because the text can be misread, or be that of the image before. A click removes a wrong one.

Dates, long numbers and the patient names in the DICOM headers are refused as labels, and the app asks before it adds a
word that is also in the name of a file or folder. It cannot recognize other names, so do not type any.

While both are off, the review shows no labels, the third network is not loaded, and no label is added to `labels.csv`.
A table of an earlier export in the same output folder stays, and the summary says so. If you do not want that network
at all, delete `src/ultrasound_deidentification/_models/label_reader.onnx`; everything else works without it.

### Opening a folder again

The Setup page says how many files of an earlier review are approved, and offers to continue with the others, including
files added since, or to start over. Patients and files keep their new names either way.

*Setup* and *Review* at the top of the page lead from one to the other, and the review stays open meanwhile. After a
change of what is removed from the image, the files have to be approved again; the earlier approvals come back with the
earlier choice.

### Further use

The copies are ordinary DICOM, PNG and AVI files, to be opened with annotation and training software of your choice. The
DICOM files conform to the standard as checked by [dicom-validator](https://github.com/pydicom/dicom-validator)
(`tests/test_dicom_standard.py`) and by `dciodvfy` ([De-identification](docs/safety.md#verification)). No specific
annotation software was tested with them.

For training a model, `regions.csv` says which pixels of a copy are ultrasound image. Black pixels alone do not tell,
because fluid and shadow are black, too:

```python
from ultrasound_deidentification.regions import read_regions

regions = read_regions("clean_files/regions.csv")
mask = regions["patient482913_1f0c9a7e.png"].mask()  # bool (height, width), True inside the region
```

Text inside the region that was set to black counts as region, and so does a black box that was drawn by hand. An AVI of an image with an odd side is one pixel larger
than its mask, at the right or lower end. Copies that were saved with a version before 0.3.2 get their line when their
input folder is saved again. To test a model on patients that it has not seen, divide the files by `patients.csv`.

## Use from Python

```python
from ultrasound_deidentification.deidentify import load_files

session = load_files("my_scans")  # detects the region and the text of each file
for i, item in enumerate(session.items):
    ...  # a person has to see each file with its retained region, as `clean my_scans` shows them
    session.approve(i)
summary = session.export()  # writes the approved files to clean_files
print(summary, summary.fields)
```

## Performance

| Component | Test | Result |
|---|---|---|
| New DICOM header | A synthetic identifier in each of about 3,700 attributes, in sequences, and in private attributes | none was transferred |
| Text detection | Synthetic identifiers on the tissue, imitated layouts of 35 scanners: 1,700 typical ones; 1,549 difficult ones, such as faint or slanted text | **none missed; 0.6% missed** |
| Public benchmark | Ultrasound files of [MIDI-B](https://doi.org/10.7937/cf2p-aw56), 4,537 header fields with synthetic identifiers | none was retained |
| Scan region | 1,902 DICOM files with one ultrasound image, each from a different patient | **outline within 2% of the image width at every point in 88%, within 4% in 96%**; Dice 0.99 |
| Speed | Cine loop of 1024 × 768 pixels, uncompressed, on the CPU | 10 ms per frame to read and detect, 1 ms to write, and 9 ms for the final check, which runs in the background. Detection and check take about twice as long without OpenVINO, as on macOS |

[Measurements](docs/measurements.md) describes the methods, and names the script for each measurement that can be
repeated.

## Limitations

- **No algorithm detects all burned-in text.** For this reason, a person approves every file before a copy is written.
  [De-identification](docs/safety.md) lists what is retained, and what can be missed.
- Whether data count as anonymous is determined by local regulations and the institution, not by software.
- Each version is tested on Linux. Windows and macOS are tested from time to time; [CHANGELOG.md](CHANGELOG.md) says
  which state was tested there last.
- 2D images and cine loops only, no 3D volumes.
- The region is a sector, a curvilinear region or a rectangle, also upside down or twice side by side. An image of
  another shape keeps the nearest of these, or the whole image.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) describes the setup and the tests, and
[How it works](docs/how_it_works.md) the code. Report an identifier that remains in a de-identified file as described in
[SECURITY.md](SECURITY.md), and never attach patient data.

## License and acknowledgments

[Apache License 2.0](LICENSE). `src/ultrasound_deidentification/_slicer/` is adapted from
[SlicerUltrasound](https://github.com/SlicerUltrasound/SlicerUltrasound)
([MIT](src/ultrasound_deidentification/_slicer/LICENSE)), with a stricter DICOM header. The three networks, for text,
region and labels, were trained for this project. They are included in the program, and also available on
[Hugging Face](https://huggingface.co/shuheimisawa/ultrasound-deidentification).

**Training images.** The networks were trained on about 11,400 public images. The
[model card](src/ultrasound_deidentification/_models/README.md#training-images) credits their authors and says which
network was trained with which source, and [training_images.csv](docs/training_images.csv) lists every image.

**Written with the help of AI.** Claude, an AI model by Anthropic, helped Shuhei Misawa to develop this project
([who did what](CONTRIBUTING.md#who-has-contributed)).

For citation, see [CITATION.cff](CITATION.cff).
