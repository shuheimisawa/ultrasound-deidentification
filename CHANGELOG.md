# Changelog

Tested on Linux: every version. Tested last on Windows and macOS: the state of 2026-12-27, before labels were added.

## 0.3.3 (2026-12-30)

**Added**

- A black box, drawn by hand over text that was missed: *Draw* or X during the review of a single file, then a drag over
  the original. It is black in every frame of the copy, also if text detection is off, and a click on it removes it.
  Before, a missed name inside the scan could only be removed with a smaller region, or by skipping the file.

## 0.3.2 (2026-12-30)

**Added**

- `regions.csv` in the output folder: the retained region of every copy, also of rectangles, two images side by side,
  stretched images and fans that the scanner has cut off, which `fans.csv` leaves out or shows as a whole fan.
  `ultrasound_deidentification.regions` makes a mask of each line, for training models.
- *Save without loss* in Setup: DICOM copies keep the exact 8-bit values of the retained pixels, as lossless JPEG 2000.
  They are about 1.4 times as large. JPEG with quality 95 stays the usual choice, and those copies are the same as before.

**Fixed**

- `labels.csv` in the output folder was deleted or lost labels at the next export, without a message, if Excel had saved
  it with semicolons, as it does in many countries. Such a table is read now. One that cannot be read stays as it is, and
  the summary says so.
- A label that the sonographer typed in the course of a video was never suggested, unless it was there from the first
  of eight frames on. Labels with several numbers, such as `1-2-3-4`, were never suggested either.
- The file of a network is compared with its checksum before OpenVINO or the package for the graphics card loads it, and
  not only afterward. A damaged one was not used before either.
- A request with something else than text as a label is refused. It was an internal error; the page never sends one.

**Documentation**

- The README gives the measurements of the present version for the scan region (within 2% in 88% of the files, not 89%)
  and for the speed, and says when two patients with the same ID stay two.
- The measurements say how often text is missed that is visible in a single frame over moving tissue.

**Changed**

- A part of a video that is frozen is searched once and not four times, with the same result.
- The windows of the review have names for screen readers.
- Search results of reviews that are not finished are computed once more after the update. Decisions stay.

## 0.3.1 (2026-12-29)

**Fixed**

- In the review, *All* showed every file only 53 pixels wide, and *Size* did not change that. They fill the screen again.

**Changed**

- If there are too many files or images for one screen, *All* and *View all images* begin with images of at least 180
  pixels instead of 100.

**Documentation**

- [training_images.csv](docs/training_images.csv) lists every image that trained a network, and the
  [model card](src/ultrasound_deidentification/_models/README.md#training-images) says in one table which source trained
  which network. The numbers were counted again from the training files. For the text network, the card had counted 1,321
  images that were set aside for tests, and for the label network 223 figures of which no part was used.
- The 1,535 case reports were compared with the register of PubMed Central: 31 titles were completed and one year was
  corrected. 36 articles of which no image was used were removed from the list.
- The README and CONTRIBUTING.md say that Claude, an AI model, helped to develop the project.

## 0.3.0 (2026-12-29)

One patient whose scans come in several sessions stays one patient: in a longitudinal study, or if half of an exam is
de-identified today and the other half tomorrow.

**Added**

- A second input folder that is saved to the same output folder continues the study. A patient with the same patient ID
  keeps the new name, the time between the visits stays exact if dates are retained, and two halves of one exam have
  the same study and series UID. The earlier input folder need not be connected. The Setup page and the summary say how
  many patients are there from other input folders.
- For this, the program keeps one private file in the settings folder of the user, with keyed hashes instead of names,
  IDs and birth dates ([Confidential data](docs/safety.md#confidential-data)). The new names stay random, and are not
  derived from the ID.
- Two patients with the same ID, but another birth date or issuer of the ID, or another name without a matching birth
  date, stay two, and the summary says so. Patients who are known only by the name of a file or folder, and newborns
  without a name, are never joined across input folders. The summary also says if somebody seems to be there already
  under another spelling of the ID.
- A fourth choice for the folders of the output: one folder for each patient, with all visits.

**Changed**

- New folders are numbered after those that the output folder has from other input folders. Before, `folder_01` could
  hold scans of two input folders.
- The names of patients from output folders of earlier versions are known once their input folder was opened again.
- Without a graphics card, text detection takes about half the time per picture on Linux and Windows. It runs with
  OpenVINO there, a new package of about 180 MB that `uv sync` installs. It has to give the same scores as before, or
  OpenCV does the work as in earlier versions.
- The header of a DICOM file is read two or three times when it is opened, and no longer up to seven times. Folders with
  many small images open faster.
- Another output folder, folder layout or choice of metadata no longer opens all files again after a review. With 20,000
  files, that took 38 seconds.
- The search of the saved copies skips those of other input folders that this computer has searched before. For 24 new
  files in a study with 20,000 copies, it took nine minutes.
- Saving 20,000 files again without a change takes a quarter of the time.
- The list of articles whose figures trained the networks is installed with them, beside the model card.

**Fixed**

- The package needs OpenCV 5 now. With OpenCV 4, which it allowed, no label could be suggested. `uv sync` has always
  installed version 5.
- In the large view of an image, *Close* and the arrows moved when a video arrived, so a click could miss them.
- Scanners call the first image of every exam `IM_0001`. If the next visit was put into the same input folder in place of
  the last one, saving removed the copies of the last visit. They stay now, once the last visit was saved with this
  version. Photos and videos do not say to which exam they belong: there, the summary warns instead.
- A copy that was withdrawn, but not saved again before another file took the place of its original, stayed in the output.
- After the output folder was renamed, a copy that was withdrawn stayed in it.
- A network file with damaged numbers inside was used, and no text was found. The app now compares each of the three files
  with its checksum, and treats any other content like a missing file.

**Known limitations**

- The same patient can get a different new ID in another batch, for example with another output folder or computer, or if
  the patient ID was typed in another way. The Setup page and the README say so.
- Series and images are counted for each input folder. In an exam that was split over two input folders, the numbers of
  the second half therefore begin with 1 again. The UIDs are right.

## 0.2.3 (2026-12-29)

**Changed**

- Saving again writes only the copies that would change. The others stay, after a comparison of their content with the
  last export. Before, one corrected file of 2,000 recordings meant that all were written again.
- With 20,000 files, saving and *Inspect* no longer take 8 seconds to compare two tables, during which *Approve* had to
  wait.

**Fixed**

- The residual-identifier check named a file by its place in the output folder, and *Review* by its place in the input
  folder. "File 4" could be two different files. Now it has the number of *Review*.
- After a new start, a skipped file was called "excluded from the output" while a copy saved earlier was still there. The
  page says so now, as it did before the new start.
- The residual-identifier check no longer ends without a result: after a saving that was refused, it begins again; the
  check of another folder goes on, and its result is shown with the next one; and a check that ended with the app goes on
  when the folder is opened again, without a second search of the same images.
- A choice that was clicked in *Setup* in the first moment, before the page had its settings, was lost.
- The summary says if a recording had fewer frames than its header specifies, and the message at the end of the check says
  if the images were not searched for text.

## 0.2.2 (2026-12-28)

Faster with many and with large files. What is found and what is removed are the same as before.

**Changed**

- The next files open without waiting for the text detection in earlier ones. With cine loops of 220 frames and 500 MB,
  the first six are there after 3 seconds instead of 15, and somebody who approves quickly no longer waits for up to 20.
- A decision or a label is saved as one line, and not together with all others. With 20,000 files, *Approve* takes
  0.03 seconds instead of 0.1, as with 20 files.
- If a review with 20,000 files goes on, its first six files are there after half the time, and *All files* shows them
  faster and scrolls without delay.
- After saving again, the residual-identifier check searches only the images that have changed. For 20,000 images, that
  is less than a minute instead of 11. Names, headers and tables are checked every time.
- *Two images* and *Upside down* show at once that they were pressed.

**Fixed**

- With labels on, the app became slower with each labeled file, because each label was compared with the names of all
  patients again.

## 0.2.1 (2026-12-28)

**Fixed**

- A change of what is removed from the image, even for a moment, ended all approvals and lost corrected regions. Now
  each choice has its own decisions, and they come back with it. A skipped file is skipped under all of them.
- If the disk was full, or a table open in Excel, after the copies had been written, the message said that no file had
  been written, and the check of the copies did not start.
- Names as labels: birth names, other names and relatives in the DICOM header are refused as well, and the app asks before
  it adds a word that is also in the name of a file or folder, or names a doctor.
- The warnings about a file stand below *Approve*, and not below its labels, where they could be out of sight.
- If labels are off, the window before saving and the summary say that an earlier `labels.csv` stays.
- A few images were refused as damaged, because the search for two regions stopped with an error.
- The summary names copies in the output folder that the private table does not list, such as after it was deleted.
- The time between two images keeps four digits, because more could be a date.
- The page shows how many files are to review in narrow windows as well, six files always stand in the order of their
  numbers, both pages count the fields of the header in the same way, and an error about a folder ends when another one
  is chosen.

**Added**

- `scripts/measure_speed.py` measures the time and the memory of each step.

## 0.2.0 (2026-12-28)

**Added**

- Labels during the review, such as zone, view or maneuver, saved to `labels.csv`. Optional, and off at first. 15 lists
  come with the program.
- Suggestion of labels that are typed on the image, by a third network. Optional, and off at first.
- The new DICOM header of every file can be inspected before it is saved.
- *Setup* and *Review* at the top of the page lead from one to the other, and the review stays open meanwhile.
- *Open folder* after saving, and `--version`.

**Changed**

- The text detection was trained anew: it removes less of the image where there is no text, such as ECG lines. A single
  letter now counts as text, also the mark of the probe, because it could be an initial.
- The tip of a sector is kept.
- With labels, six files begin with the original and the result side by side.
- An NVIDIA card is used if its packages are installed, and the terminal says why if it is not.

**Fixed**

- A step that is switched off on the Setup page does not run at all, not even in the check after saving.
- A label that turns out to be the name of a patient stops the saving.

## 0.1.0 (2026-12-25)

First version.
