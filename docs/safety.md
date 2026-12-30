# De-identification

No software detects every identifier in an image. The program therefore copies nothing by default, and a person reviews
every file before a copy is written. *Protected health information* (PHI) is information about the health or care of an
identifiable person; *identifiers* are the details that link it to the person, such as name, date of birth or record
number.

## Processing of each file

| Possible location of identifiers | Processing |
|---|---|
| Burned-in text (part of the pixel data) | Only the region approved by a person is retained, without the text detected in it. Every pixel outside the region and all such text, with a margin, is set to 0 in every frame before the copy is written. A text can be retained by clicking on it. A black box that a person draws over a text that was missed is set to 0 in the same way, also over retained text and with text detection off. Text that is almost as dark as the surrounding screen is always removed, because a brighter copy would reveal it. |
| DICOM header | A new header is built from an empty one. A field that is not listed below cannot be transferred, whether it is private, nested, a comment, an overlay or unknown to the program. |
| Parts of a file that no viewer displays (EXIF, thumbnails, captions, sound, data after the end) | The copy is created from the pixels alone, as DICOM, PNG or AVI. No byte of the original is transferred, even if its images were already JPEG-compressed. |
| Names of files and folders | The copy receives a name such as `patient482913_1f0c9a7e.dcm`, with random numbers; it begins with `unknown` if the file does not indicate its patient. The structure of the folders is kept, and each folder receives a number: `folder_01/folder_01_02`. With *Make one folder for each patient*, a folder has the new random name of its patient. The numbers are drawn at random, because the order of the original names could reveal something. A folder name such as `healthy` stays only if the user selects it, and the Setup page offers this only for names that consist of known generic words. |
| Order in which the copies are written | The order is random, so the file times do not reveal the order of the original names. |

**Settings that retain more.** All of the above describes the default settings. The Setup page can switch off the
removal of the area around the scan or the removal of text, but not both, and it can keep the original names of folders
and files.

| Setting | Consequences |
|---|---|
| The area around the scan stays | The proposed region is the full image. Detected text is still removed; text that is not detected remains visible. |
| Text stays | The text detection does not run, neither while files are opened and reviewed nor in the check after saving. All text in the retained region stays, also text that is almost as dark as its surroundings: a brighter copy would reveal it. No text is marked, a single text cannot be removed, and every file shows a warning. The residual-identifier check after saving searches names, headers and hidden parts, and says that it did not search the images. `ultrasound-deidentification check FOLDER` always searches them. |
| Original names of folders and files | The name of the output folder has to contain `MAY_CONTAIN_PHI`; otherwise nothing is written. The default output folder is a separate one. In a selected folder, an export with other settings replaces the earlier copies from the same input folder. The residual-identifier check still reports the names. Characters that Windows or a table cannot hold are replaced, very long names are shortened, and files whose names would then count as one get random names. |

The summary after saving states each of these settings. If text stays, or if the area around the scan stays and no region
was chosen for the file, its DICOM copy does not state that the image is free of identifiers (`BurnedInAnnotation`, code
113101). An approval and a corrected region count only for the settings under which they were made: after a change, the
files have to be approved again, and with the first settings, their approval is back. A skipped file is skipped under all
settings.

Before a copy is written, the original is compared with the approved file; if it has changed, no copy is created.
Afterwards, each copy is opened again. It is discarded if frames are missing or if any content remains outside the
approved region. In a PNG file, and in a DICOM file saved without loss, this means a single pixel that is not 0. Other
DICOM files and videos are stored as JPEG, which spreads the retained content within blocks. The check therefore has two limits: a gray level of 80 of 255 in every
block of 8 x 8 pixels without retained content, and a gray level of 8 in blocks of 16 x 16 pixels (DICOM: 16 x 8)
without retained content, except for the 3 pixels next to other blocks. The first limit also applies to the black area
of a removed text inside the region if it is at least 15 pixels high and wide. Not verified are smaller black areas and
the up to 7 pixels next to retained content, where bright content cannot be distinguished from the effect of JPEG.

All omissions are reported. Files that cannot be read are listed with the reason, as are folders without read
permission, broken links, and videos that could be read only in part. Hidden scans, linked folders and segmentation
masks are counted. A file counts as a mask by its name or folder, such as `scan_mask.png` or `labels/scan.png`; rename the
file or folder to include it. 3D volumes, and PNG and TIFF files with several images, are rejected.

## Supported files

| Original | Details | Copy |
|---|---|---|
| DICOM, with or without a file name extension | Ultrasound images, cine loops and secondary captures; uncompressed, deflated, RLE, JPEG, JPEG-LS, JPEG 2000, MPEG-2, H.264, HEVC | DICOM |
| PNG, JPEG, BMP, TIFF | Single images | PNG |
| MP4, M4V, MOV, AVI, WMV, MKV, MPG, MPEG, WebM, GIF | Cine loops | AVI |

Every other file is listed with the reason or counted, and nothing is copied from it: 3D volumes, reports, archives such
as ZIP, DICOM data without the file header of PS3.10, and raw data of the scanners, such as `.vol` (GE Voluson) or
`.FRM` and `.CIN` (Mindray). Export these examinations from the scanner as DICOM.

## Contents of a de-identified DICOM file

The images are saved again as JPEG with quality 95 and 8 bits per channel; images with more bits are converted. In 297
public files, this changed a pixel by 0.3 of 255 gray levels on average, and by 1.5 in the worst file. The file is
always an *Ultrasound Image* or an *Ultrasound Multi-frame Image*.

With *Save without loss* in Setup, the images are saved as lossless JPEG 2000 instead. Every retained pixel then has the
value that it has when this program opens the original. Images with more than 8 bits per channel are converted here, too.
Thirty DICOM files became 1.4 times as large as with JPEG in total, and each of them 1.3 to 2.3 times.

In addition to the description of the file type and the pixels, the header contains only the following fields, and those
selected as described below:

| Fields | Contents |
|---|---|
| `PatientName`, `PatientID` | the new random name |
| `PatientAge`, `PatientSex` | only if selected: the original values, if in standard form; ages from 90 are set to 90 |
| `StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID` | new unique identifiers, see below |
| `SeriesNumber`, `InstanceNumber` | 1, 2, 3 in the original order, because an original number can be that of a patient. Each input folder is counted on its own |
| `ImageType`, `BodyPartExamined`, `Laterality`, `ImageLaterality`, `TransducerType` | type of examination, mode, body part, side and transducer, each only if it is a term defined by the standard |
| `StageNumber`, `NumberOfStages`, `ViewNumber`, `NumberOfViewsInStage` | the stage of a stress test, if these are numbers from 1 to 99 |
| `SequenceOfUltrasoundRegions`, `PixelSpacing` or `PixelAspectRatio` | one region around the approved area with the pixel size, if the applicable size is unambiguous |
| `NumberOfFrames`, `FrameTime` | the frame rate of a cine loop. If the original does not specify it, 20 frames per second are assumed. If the interval between frames varies, every interval is set to the mean. It has four digits, because more could be a date |
| `DerivationDescription`, `LossyImageCompression` and its method and ratio | in fixed sentences: what was set to black, the compression, the assumed frame rate |
| `PatientIdentityRemoved`, `DeidentificationMethod` and its codes, `LongitudinalTemporalInformationModified` | that identifiers were removed, the method, and the treatment of dates |
| `BurnedInAnnotation` | `NO`; omitted if detected text was retained, if a setting retains text, or if one retains the area around the scan and no region was chosen |
| `SpecificCharacterSet` | UTF-8, only if a retained value contains other than English letters |
| `ContrastBolusAgent` | empty, if a contrast agent was used |
| birth date, dates and times, referring physician, accession number and others required by the standard | empty |

**Unique identifiers.** DICOM files use long numbers (UIDs) to indicate which files belong to one study and one series.
The new UIDs of a study and a series are derived from the original ones, and that of an image from the content of the
file, the new name, the region and the settings, each with a secret key and HMAC-SHA-256; without the key, no guess can
be verified. The key is stored in the private folder, so the files of one study remain linked even if some of them are
de-identified later. A patient who comes again in another input folder keeps the key of the first one.

**Selection of the fields.** The Setup page determines which of the following fields are retained. *Standard* is the
default. *Research* retains all of them, and *Custom* any selection.

| Field | Standard | Research | Retained |
|---|---|---|---|
| Body part and exam type; side of the body; transducer type; stage and view of a stress test | yes | yes | terms defined by the standard and small numbers, see above |
| Pixel size | yes | yes | if omitted, a `PixelAspectRatio` preserves the proportions of the image |
| Age, sex | no | yes | in standard form only; ages from 90 are set to 90 |
| Manufacturer, model | no | yes | unless they contain a date, a long number, a title such as *Dr* or a word from the names in the header. The retained values are displayed before saving. |
| Study, acquisition and content date | no | yes | shifted back by 1 to 10 years. The number of days is random and the same for all files of a patient, so intervals between visits are preserved, also between input folders that are saved to the same output folder. |

The original patient name, patient ID and date of birth cannot be selected. The Setup page also lists every field that
occurs in the original files, by name and without its value, and states whether it is removed, replaced or retained.

The codes are those of DICOM PS3.16, context group 7050: 113100 always, 113101 if no detected text is retained, 113108
with age or sex, 113107 with shifted dates. Of the items permitted by 113108, only age and sex are retained, never size,
weight or allergies.

## Responsibilities of the reviewer

The app proposes the region that contains the ultrasound image and sets all text detected in it to black. The reviewer
verifies that no name, date or number of the patient remains inside the yellow line. Cine loops play automatically.

- **Enter approves every file on the screen**, up to six at once, and shows the next ones. *One* shows a single file.
- The proposed region [can be incorrect](measurements.md#retained-region). Correct it by dragging its corners or
  selecting another shape. *Upside down* and *Two images* select the layout of the screen.
- Backspace reverts the last decision and displays its files again.
- **The app does not verify the diligence of the review.** A cine loop can be approved before its end, although an
  identifier may be visible in a single frame only. *Max. projection* and *Min. projection* combine all frames in one
  image; bright tissue can cover short-lived text in them.
- The review does not have to wait for the text detection. Text that is detected in a file after its approval is set to
  black, so less is retained than was displayed, never more. If the detection fails, the approval is withdrawn.

## Confidential data

The folder `PRIVATE_do_not_share` is located inside the folder with the originals. Its table links the new names to the
patients, and its key generates the new UIDs. Both are needed when files are added later or the review is started over.
The folder also stores the decisions and the detected regions and text positions, which accelerates the next start.
Anyone with access to this folder can re-identify every copy, as can anyone with access to the originals, by comparing
the images. On Linux and macOS, only the user can open the folder, or the user's group if it can read all of the
originals. The group receives access when all files are loaded; if the first session ends before that, the folder
remains closed to the group, and its rights must be changed manually. On Windows, only the user and administrators
can open the folder from Python 3.12.4 on; with earlier versions, it has the permissions of the folder that contains it.

The app runs only on the local computer. Its server listens on 127.0.0.1, responds only to requests with the random key
in the address, and instructs the browser to store no copies and to load nothing from other sources. During
de-identification, messages mask the names of files, because terminals and log files store them. The optional package
for graphics cards reports its use to Microsoft on Windows, and OpenVINO, which runs the text detection, can report its
use to Google; the program switches both off.

Outside the two folders, the program saves three files in the settings folder of the user:
`~/.config/ultrasound-deidentification` on Linux and `~/Library/Application Support/ultrasound-deidentification` on
macOS. On Windows, the first is in `%APPDATA%\ultrasound-deidentification`, and the others in
`%LOCALAPPDATA%\ultrasound-deidentification`, which Windows never copies to the server of a hospital.

- `labels.json` holds the lists of labels that were made on the Setup page, and no data of any file. Dates, long numbers
  and titles such as Dr are refused in them.
- `PRIVATE_checked_copies.json` holds the checksums of de-identified copies that were searched for text, with the kind of
  finding and never the text itself, so that a growing study is not searched again as a whole.
- **`PRIVATE_known_patients.json` recognizes patients who come again** in another input folder, and is as confidential as
  the private folder. For every patient, it holds the random new name, the shift of the dates and the key of the UIDs in
  clear text. The patient ID, birth date, issuer, words of the name and checksums of the files are stored only as keyed
  hashes (HMAC-SHA-256): it contains no name, ID, birth date or path that can be read. Its key is in the same file,
  because the program needs it, so anyone who has the file can test whether a known ID is in it, and could try out all
  short IDs. Only the user can open it on Linux and macOS, and on Windows it lies in a folder of the user. If it is ever
  damaged, the program begins a new one, and keeps the old one beside it as `PRIVATE_known_patients_damaged.json`.

None of these hashes and keys enters a copy. The new names are drawn at random and are not derived from the ID, not even
with a key, as 45 CFR 164.514(c) requires of codes in de-identified data. The file can be deleted at any time. The
copies and the private folders stay valid, but patients of earlier sessions are not recognized until their input folders
are opened again, with the original files in them.

## Rationale for removing all burned-in text

The program detects text but does not read it, so it cannot distinguish a name from a scanner setting. If labels are to
be suggested, it compares the text with your list of labels, and removes it all the same. Removing all text usually
causes little loss: of 1,977 complete DICOM files ([retained region](measurements.md#retained-region)), 831 had text
inside the region and lost 0.6% of the region (median). Eleven files lost more than 10%, and at most 36%: in all of
them, labels or measurements lie over the image, which is small in eight. Text may be retained if it is essential to the
image and contains no identifier.

- **Pixel size and frame rate are preserved without the text**, in the header of a DICOM file. Other settings, such as
  the frequency in MHz, are lost. PNG and AVI files contain no scale: if measurements are required, record the depth
  beforehand or retain that text.
- **Text can bias a model.** Models for the fetal standard plane ([Mikolaj et al.,
  2023](https://arxiv.org/abs/2303.13918)) and for segmentation ([Lin et al., 2024](https://arxiv.org/abs/2403.06748))
  depended on text and calipers in the training images. The black areas still indicate where they were located, and a
  model can learn this as well.

## Known limitations

- **Text over tissue can be missed**, in particular if it is hardly brighter than the tissue. The rates are given in
  [Measurements](measurements.md#detection-of-burned-in-text). Handwriting was not tested.
  A person who sees such a text during the review can draw a black box over it.
- **Lone letters count as text**, including the mark of the probe and the letters beside an ECG, because they cannot be
  told from an initial. About one in eighteen remains visible. A lone *I*, *O* or *X* looks like a bar, a ring or a
  cross, and is not a target of the detection.
- **A label can hold a name.** Labels are typed by a person. During the review, the program refuses the names and numbers
  of patients that it finds in the DICOM headers, including birth names and relatives, and asks before it adds a word
  that also stands in the name of a file or folder, or names somebody else in a header, such as a doctor. It compares the
  labels with the headers once more before it writes them. It cannot recognize any other name. The window before saving
  lists every label that will be in the table: read it.
- **Only text is searched for.** Logos, barcodes and photographs inside the retained region are not the target of the
  detection, and their detection was not measured.
- **The proposed region can cut off tissue directly below the probe**, such as the tip of a sector or the pleura: in 4
  of 1,976 files, more than a tenth of the visible tissue there ([measurements](measurements.md#retained-region)).
  Compare the upper border with the original before approval.
- **Very large letters can be missed.** Letters up to a tenth of the shorter side of the image are found, in tests with
  images of up to 4,000 x 3,000 pixels. Larger ones are not found reliably. The text of a scanner has about a fiftieth
  of the height.
- **A click can retain more than intended.** Text that hardly has a gap to its neighbor is retained together with it;
  brackets show the extent before the click. Retained text is visible in every frame of a cine loop, also in those where
  another text takes its place.
- **An interrupted export leaves a folder behind.** If the computer is switched off while copies are written, a folder
  whose name begins with `.ultrasound_deidentification_unfinished` can remain in the output folder. Linux and macOS hide
  it. Its last copies may not be verified yet. An empty file with this beginning and the ending `.lock` can remain as
  well, and a table that was being written, such as `patients.csv.1a2b3c4d.tmp`. The next export to the same output
  folder deletes them; do not share that folder before.
- **A wrong image size in the header can go unnoticed.** If a DICOM file is uncompressed or compressed with RLE and its
  header states another width than the image has, the rows are displayed shifted, and text in them is unreadable but
  present. Skip such files. For the JPEG family, the program compares both sizes and rejects the file.
- **Small characters require a large display.** With six files on the screen, an incorrect border is recognizable, but
  not an identifier in small characters. In case of doubt, open the file alone. The overview of all files serves to find
  incorrect regions; nothing can be approved there.
- **Faces.** A 3D image of a face identifies a person. The program reports a header that indicates a 3D image but does
  not detect faces: skip such files.
- **Files can be assigned to the wrong patient.** The program relies on the patient ID, the name or the file name
  ([README](../README.md#which-files-belong-to-one-patient)). A patient with two IDs becomes two patients, and patients
  who share a placeholder such as `ANONYMOUS` become one. The summary points out such cases where the files show them.
- **A patient can be split over several input folders.** Patients are recognized only if the same way of identification
  is present in both: the patient ID; or the full name with the birth date, if there is no ID; or the name in the user's
  `patients.csv`. A name such as Baby or Twin is not enough. They become two patients if the ID was typed in another
  way, if the birth date is wrong in one of the folders, if one of the sessions was saved with another computer or user
  account, or if the second folder had been saved to another output folder before. The summary reports each case that
  the program can see. To join two of them, copy the scans of the patient into one of the two input folders, where the
  same ID is one patient, skip them in the other one, and save both again. If there is no ID, add a `patients.csv` with
  the same patient name to both input folders instead. Such a table does not join patients whose birth dates in the
  headers differ.
- **Two persons with the same ID can become one.** Between input folders, this happens if the headers contain nothing
  else that tells them apart: no birth date, no other name and no issuer of the ID. If the ID and the birth date are the
  same but the name is another, they become one as well, because names change, and the summary has a caution. Within one
  input folder, the same ID is always one patient, and the summary says if the names, birth dates or institutions
  differ. If the IDs of two sources can overlap, use an input folder and an output folder for each, or a
  `patients.csv`.
- **An exam in two halves is counted twice.** `SeriesNumber` and `InstanceNumber` of the second half begin with 1 again,
  so two images of a series can have the same number. Their UIDs differ, and those of the study and the series match.
  If the order of the images matters, add the second half to the first input folder instead: then all are counted
  together.
- **Scanner names.** If manufacturer and model are retained, short additions can pass the automatic rule, for example
  `E95 SN 4711`, or a surname that occurs nowhere else in the header, as in `E95 Smithers`. The values are displayed for
  this reason.
- **Later steps remove nothing.** Annotation tools and training programs copy the images and names they are given.
  De-identify first.
- **Rare conditions.** An unusual disease in combination with age and sex can identify a person without any name.
- **Legal status.** Whether files are considered anonymous depends on the applicable law and the institution. Consult
  the data protection officer before sharing them.

`ultrasound-deidentification check FOLDER` searches any folder for residual identifiers: names, headers, hidden parts
and burned-in text. It reports its findings and changes nothing. The absence of findings does not prove the absence of
identifiers. The app performs this check automatically after writing the de-identified copies, while the user continues.
Share the copies only after reviewing its result.

The check accounts for every byte of PNG, JPEG and NIfTI files, of DICOM files with uncompressed, JPEG or lossless JPEG
2000 images, and of AVI videos with JPEG images. Other
formats, such as TIFF, GIF or MP4, can contain hidden details. They are not searched for these but reported; create
de-identified copies of them with the app. Data deliberately hidden in the pixel values are not detected.

## Verification

No real identifiers were used: all were synthetic, some of them drawn on public images without names.

| Test | Result | Source |
|---|---|---|
| A synthetic name, date or number in every field of the DICOM standard (about 3,700), again inside every sequence (about 1,300), and in private fields | none was transferred to a de-identified file | `tests/test_dicom_privacy.py` |
| De-identified files checked against the DICOM standard with [dicom-validator](https://github.com/pydicom/dicom-validator) | no error | `tests/test_dicom_standard.py` |
| 461 public ultrasound files from many scanners, de-identified and checked with `dciodvfy` and `dcentvfy` of [dicom3tools](https://www.dclunie.com/dicom3tools.html) | no error, and no inconsistency within a patient, study or series | manually, in December 2026 |
| A synthetic name in 154 hiding places in files and around them | `check` reported all of them: 92 by their location, and 62 because it reports every file of that type | `tests/test_hidden_parts.py` for the typical ones |
| 72 damaged files, truncated or partly overwritten | no interruption, no name in any message | `tests/test_cleaning.py` |
| 1,200 compressed DICOM files, most of them damaged or with an incorrect header | the app continued, even when the library for rare compression formats terminated | `tests/test_files.py` for the typical ones |
| A full disk, folders and files without access permission, files that change while being read, two simultaneous users | no earlier copy was lost, and every omission was reported | `tests/test_trouble.py` |
| Names 3 to 5 of 255 gray levels brighter than a black screen | detected, and black in the copy | `tests/test_text_search.py`, `tests/test_cleaning.py` |
| 1,998 files in imitated layouts of 35 scanners, with synthetic identifiers in the header, around the scan and on the tissue | header and surroundings: none missed; on the tissue: none of the typical and 0.6% of the difficult identifiers missed | [Measurements](measurements.md#detection-of-burned-in-text) |
| The ultrasound files of [MIDI-B](https://doi.org/10.7937/cf2p-aw56), the public benchmark for DICOM de-identification | no synthetic identifier was retained | `scripts/measure_midi_b.py` |

If an identifier is found in a de-identified file, report it as described in [SECURITY.md](../SECURITY.md), and never
attach a patient file.
