# Changelog

Tested on Linux: every version. Tested last on Windows and macOS: the state of 2026-12-27, before labels were added.

## 0.2.1 (2026-12-28)

**Fixed**

- A change of what is removed from the image, even for a moment, ended all approvals and lost corrected regions. Now
  each choice has its own decisions, and they come back with it. A skipped file is skipped under all of them.
- If the disk was full, or a table open in Excel, after the copies had been written, the message said that no file had
  been written, and the check of the copies did not start.
- A few images were refused as damaged, because the search for two regions stopped with an error.
- The summary names copies in the output folder that the private table does not list, such as after it was deleted.
- The time between two images keeps four digits, because more could be a date.
- The page shows how many files are to review in narrow windows as well.

## 0.2.0 (2026-12-28)

**Added**

- Labels during the review, such as zone, view or maneuver, saved to `labels.csv`. Optional, and off at first. 15 lists
  come with the program.
- Suggestion of labels that are typed on the image, by a third network. Optional, and off at first.
- The new DICOM header of every file can be inspected before it is saved.
- *Setup* and *Review* at the top of the page lead from one to the other, and the review stays open meanwhile.
- *Open folder* after saving, and `--version`.

**Changed**

- The text detection was trained anew: it removes less of the image where there is no text, such as ECG lines, and no
  longer a single letter such as the mark of the probe.
- The tip of a sector is kept.
- With labels, six files begin with the original and the result side by side.
- An NVIDIA card is used if its packages are installed, and the terminal says why if it is not.

**Fixed**

- A step that is switched off on the Setup page does not run at all, not even in the check after saving.
- A label that turns out to be the name of a patient stops the saving.

## 0.1.0 (2026-12-25)

First version.
