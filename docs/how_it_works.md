# How it works

The way of one file through the program, for a reader of the code. What the program removes, and what it cannot
detect, is described in [safety.md](safety.md); how well the networks perform, in
[measurements.md](measurements.md).

Terms: an *original* is a file in the folder that the user chose; a *copy* is the de-identified file that the program
writes; the *retained region* is the part of the image that stays in the copy; a *session* (`session.py`) holds the
files of one folder and the decisions about them.

```mermaid
flowchart LR
    A[Original] --> B[Decode]
    B --> C[Region network]
    B --> D[Text network]
    C --> E[Review by a person]
    D --> E
    E -->|approved| F[Write copy]
    F --> G[Read copy again]
    G --> H[Residual-identifier check]
    E -->|skipped or not reviewed| X[No copy]
```

## The way of a file

`ultrasound-deidentification` starts a local web server (`app/server.py`) and opens the front page (`app/start.py`).
*Start* calls `StartPage.clean`, which calls `deidentify.load_in_background`; after `clean FOLDER`, the page does this
by itself. Paths are relative to `src/ultrasound_deidentification/`.

| Step | Function | Input → output | Decision of the person |
|---|---|---|---|
| 1. List | `originals.look_into`, called in `deidentify._Opening` | folder → sorted files, each with a number; hidden files and the private folder are left out | the folder, and the folder for the copies |
| 2. Decode | `originals.opened`, called in `deidentify._open` | file → `Picture`: frames as uint8 `(T, H, W)` or `(T, H, W, 3)`, frame rate, DICOM header; SHA-256 of the file | none |
| 3. Region | `find_area.by_network` | brightest value of every pixel over all frames, `(H, W)` → four corners, or `None` | none |
| 4. Arrive | `Session.arrived` | `Item` (`item.py`) → the page can display the file | none |
| 5. Text | `text_search.text_in_frames`, `text_search.places`, then `Session.searched` | frames → the pixels of all text, bool `(H, W)`, and a box `(x0, y0, x1, y1)` around each line, with the frames that show it | none |
| 5b. Labels, if they are to be suggested | `label_reader.read`, called in `deidentify._read`; `label_reader.labels_in`, called in `Session.suggested` | the places with text → scores of the letters, float32 `(steps, letters)` → the labels of the list that are in it, or none | none: a suggestion counts only once a person has approved the file with it, in step 6 |
| 6. Review | `CleanPage` in `app/clean.py`, displayed by `app/static/clean.js` | clicks and keys → `Session.set_corners`, `set_shape`, `set_layout`, `keep_text`, `black_out`, `approve`, `skip`, `take_back`, `label` | region, shape, layout, text to retain, black boxes, labels, approve or skip |
| 7. Save | `CleanPage.save` → `Session.export` → `clean_copies.export` | session → `Summary`. `clean_copies._name_patients` gives every patient the new name of earlier exports, see [One patient in several sessions](#one-patient-in-several-sessions) | file names. The DICOM fields to retain are selected on the front page (`dicom_header.OPTIONS`) |
| 8. Write | `clean_copies._write` | approved `Item` → copy in a temporary folder inside the output folder; pixels outside `Item.keep` are 0 | none |
| 9. Read again | `clean_copies._verify` | copy → refused if frames are missing or content remains outside the region | none |
| 10. Tables | end of `clean_copies._export` | copies → private linkage table, then the copies move to their names, then `patients.csv`, `fans.csv`, `regions.csv`, `labels.csv`, `fields_report.csv` | none |
| 11. Check | `LastSearch` in `app/last_search.py` → `privacy_check.find_patient_details` | output folder → findings on the page | reads the result before sharing |

Step 2 decodes in three ways (`files.py`). OpenCV opens image files and videos. Pillow opens the usual JPEG and JPEG
2000 frames of a DICOM file. pydicom opens all other DICOM files, with python-gdcm for the rarer kinds of compression.
GDCM crashes on some damaged images, so `decoder.py` runs it in a separate process: the app continues and lists the file
as damaged. A recording of more than 8 frames is shared among up to 4 such processes (`PROGRAMS`).

In step 6, `reel.Reel` opens the file on the screen. The page shows the first frame as soon as it is decoded, and the
others follow. `CleanPage.open` answers only when the first frame is there, because the page allows an approval from
this answer on, and `CleanPage._approve` refuses a file of which a frame could not be opened when it was on the screen
last (`Session.could_not_be_seen`). A frame is passed on early only if it cannot change any more: the brightness of some
gray images depends on all frames, and those wait for the last one. Meanwhile, the SHA-256 of the file is compared.

With *Text* switched off on the front page, step 5 does not take place: `text_search.py` is not called, `Item.search` is
`"off"`, and the review shows no text regions. `Found.text` is then saved as `null`, not as an empty list, so a later
start with *Text* switched on searches these files. Results of an earlier search stay saved for such a start.

If a file of SlicerUltrasound with the same name and the ending `.json` lies beside the original, its region is proposed
instead (`_slicer/annotation_file.py`).

If the region network is not sure enough in step 3, `find_area.by_rules` proposes a region from brightness and motion
after step 5. If this region leaves out more than 15% of what the network has marked, the network's own shape is
proposed (`find_area.by_both`). If the rules find nothing, the file has no proposal, and the person chooses the region.
The same applies if they would propose the full image and nobody has searched for text, because it could be a screen
full of text.

`Item.keep` is the one definition of what stays: the pixels inside the corners, without the text (`Item.black_text`)
that the person did not mark as retained. The text itself becomes black, not the box around it: the box is the place to
click. Lines that touch are separate places, unless there is hardly a gap between them; text in the same line is one
place if less than about two letter heights apart. The page draws it, `Session.approve` records it, and step 8 applies
it.

A DICOM copy gets a header that `_slicer/dicom_header.py` builds from an empty one (`write_clean_dicom`). A still image
becomes a PNG, and a video an AVI; both contain pixels only.

## The networks

They are ONNX files in `_models/`. On the processor, OpenCV (`cv2.dnn`) runs them, and OpenVINO the one for text
([where there is a package for it](#on-the-processor)). ONNX Runtime runs the first two
[on a graphics card](#on-a-graphics-card).
[The model card](../src/ultrasound_deidentification/_models/README.md) describes their training.

| | Region network | Text network |
|---|---|---|
| File | `ultrasound_area.onnx` | `burned_in_text.onnx` |
| Called in | `find_area.area_map` | `text_search._enlarged` |
| Images per file | 1: the brightest value of every pixel over all frames | of every 8 frames: the darkest values, the brightest values, and every 4th frame. Each comes with the change of every pixel within these 8 frames |
| Preparation | gray, scaled to a long side of 256, centered in a black square (`find_area._in_square`) | long side enlarged to 1024, both sides rounded to multiples of 32, nearly black parts raised (`text_search._as_seen`); further passes at half that size, for large letters, if the enlargement exceeds 2, or as long as the short side exceeds 1200 |
| Input | float32 `(1, 2, 256, 256)`. Channel 0: √(gray / 255) − 0.4, so −0.4 to 0.6. Channel 1: 1 where the square holds image, otherwise 0. The network computes two further channels itself, with the column and the row of each pixel; the caller does not supply them | float32 `(1, 4, H, W)`, values 0 to 255. Channels 0 to 2: RGB as stored. Channel 3: the largest minus the smallest value of the pixel within the 8 frames, in the color that changes most; 0 for a single image |
| Output | 256 × 256 probabilities, 0 to 1 | `(1, 1, H / 4, W / 4)` scores, 0 to 1: one per 4 × 4 pixels |
| Passes | 2: the image and its mirror image; the mean is used, and their overlap says how certain the network is | 1 per image and size |
| After the network | `fit_area.py` fits a sector, a curvilinear region or a rectangle; `find_area.by_network` tries the layouts *upside down* and *two images*; `whole_top.py` moves the upper border outward as long as tissue is visible right behind it | connected cells above 0.4 form a line; where their mean is below 0.6, only the cells above 0.9 do. Each line is text, together with all cells above 0.05 that are connected to it and with gaps of up to 72 pixels of the input in a horizontal or vertical line. It becomes black with a margin of 18% of its height + 2 pixels, and of at least 8 pixels on dark ground, where JPEG leaves traces of the letters (`text_search._mark`). Of a lone letter beside the region, such as the *P* of the probe, 4 pixels less of the margin cover the tissue (`text_search.beside`) |
| No result | score below `find_area.FOUND` (0.8), or fitted shape and map overlap less than `AS_SEEN` (0.75) → the rules | no text |

A third network, `label_reader.onnx`, runs only if labels are to be suggested. It gets each place with text as lines of
32 pixels in height, always on the processor, from the first frame that shows the text (`first_with_text`). For every second column, it returns scores for 37 letters and digits.
`label_reader.labels_in` compares them with the labels of the list and returns nothing else, so what stands on the image
never becomes text. A line counts only if all of its words are labels or stand in `label_reader.BESIDE`, because names,
hospitals and settings are full of words that are labels elsewhere.

### Replacing a network

| Network | Requirement | Steps |
|---|---|---|
| Region | Any model that returns, for a gray image, the probability of each pixel to belong to the ultrasound image | Replace the file and keep input and output as above, or rewrite `find_area.area_map`: nothing else touches the network. Everything behind it needs only the map and the overlap |
| Text | Any model that returns a score map; the pixels of the text and a box around every line are the only results that are used | Replace the file, or rewrite `text_search._enlarged`. `PLANES`, `CELL`, `REACH`, `LIKELY`, `SURE`, `CERTAIN` and `FAINT` belong to the present network |

After either change: write the new SHA-256 into `graphics.NETWORKS` and into the model card (`test_graphics.py` compares
them; any other file counts as damaged), and repeat `scripts/measure_area.py` or `scripts/measure_text_search.py`,
because the numbers in [measurements.md](measurements.md) describe the present networks. Saved results of earlier
searches are discarded automatically: `search.fingerprint` changes with both files.

### On a graphics card

`graphics.run` runs both networks on an NVIDIA card if the packages of `ultrasound-deidentification[gpu]` are installed.
Otherwise it returns `None`, and they run on the processor, as on every Mac. The files of the networks are the
same. Loading happens in the background, and the processor works until it is finished. Three rules keep the result the
same (`test_graphics.py`):

- The card is used for a network only after it gave the same scores as the processor, to within 0.001, for a drawn
  example in which there is something to find.
- After any error, or a score that is no number, the processor does that picture and all later ones.
- With *Text* switched off, the text network is not loaded onto the card either.

### On the processor

Without a card, `processor.run` runs the text network with OpenVINO, in about half the time of OpenCV. The package is
installed on Linux and Windows with a 64-bit Intel or AMD processor and Python 3.11 or later. Everywhere else, and after
any error, OpenCV does it. The same rules apply as for the card (`test_processor.py`): the same scores for the drawn
example first, and OpenCV for all pictures after an error or a score that is no number. Two more:

- The region network stays with OpenCV. With OpenVINO, one of the regions in a test moved by 6 pixels.
- OpenVINO can report its use to Google Analytics, with the package `openvino-telemetry` that is installed with it. The
  program keeps that package from being loaded.

### A missing or damaged network

| Network | Effect | Message |
|---|---|---|
| Region | `find_area._network` returns `None`, `by_network` returns `None`, and the rules propose every region | `deidentify.NO_REGION_NETWORK`, a note of the session |
| Text | `text_search._network` raises, so every search fails and no file can be approved: a file never passes as free of text without a search. With *Text* switched off, it is not needed | `deidentify.NO_TEXT_NETWORK`, a note of the session |

## Order of the work in the background

| What | Where | Order and limit |
|---|---|---|
| Files are opened | thread pool in `deidentify._Opening.run` | at most 32 files open (`FILES`); `_Room` admits a file only while the frames of all open files, the largest not counted, fit into `LOOKS` bytes until the region is known, and into `ROOM` bytes while the file waits for the text search |
| Files without room for that wait are closed, and opened once more for the text search | `_Opening._search_the_most_urgent`, 3 threads (`SEARCHES`) | the file that is due first. So nobody waits for the search of one file to see the next one, also with recordings of 500 MB |
| Files are decoded, and both networks run | `text_search.networks`, 2 or 3 threads (`NETWORKS`), each with its own networks of OpenCV, or up to 4 (`WITH_CARD`) that share those on a graphics card. With OpenVINO, they share one text network, which does one picture at a time with all cores | the task that is due first: the region of the next 11 files (`AHEAD`), then the text of the file on the screen and those after it, then the text of files that the person has passed |
| Files reach the session | `Session.arrived` | in the order of the folder; a file arrives when its region is known, before its text |
| Text of a file is known | `Session.searched`, or `Session.not_searched` after an error | any order; `Session.news` tells the page |
| Decisions are saved | `Session._save_decisions`, with every decision. `tables.Ledger` adds one line about the files that changed to `PRIVATE_review_decisions_changes.jsonl`, so this takes as long with 20,000 files as with 20. At the start and the end of a review, and after another tab has written, everything is written to `PRIVATE_review_decisions.json` anew | regions and text found, in `PRIVATE_found.json`, and labels, in `PRIVATE_labels.json`, are saved in the same way |
| The folder is complete | `Session.complete` | once; `Session.export` refuses before, because patients are counted over all files |
| Copies are written | `clean_copies._write_all`, 2 to 4 threads (`originals.WORKERS`) | random order, so that file times do not reveal the order of the original names. A copy stays if its content is that of the last export and `_written_as` is the same: a fingerprint of the original, the pixels that stay, everything that the new header depends on, and the version of the program |
| The copies are checked | `LastSearch`, one thread | after every save. A later save into the same folder begins the check anew, and one into another folder waits for the check before it. `Checked` saves every 30 seconds what was found in `PRIVATE_checked.json`, and which check has not told its result: if the app ends, that check goes on when the folder is opened again (`CleanPage._continue_check`) |

Five limits keep a small computer usable. Because of them, the memory hardly depends on the number of files: a file is
closed once its text is known, and only its decision and a small picture of about 50 KB stay (`Item._glance`).

| Limit | Where | Value |
|---|---|---|
| Usable cores | `config.CORES`, from `config.usable_cores` | the cores of the computer, or fewer if a container allows fewer or only a share of their time, and at most one for each 512 MB of usable memory. `NETWORKS`, `WITH_CARD`, `WORKERS`, `files.AT_ONCE` and `files.PROGRAMS` are derived from it |
| Usable memory | `config.MEMORY`, from `config.usable_memory` | the memory of the computer, or less if a container allows less. `ROOM` is at most a quarter of it |
| Longest recording | `originals.LONGEST`, checked in `originals.opened` | a file whose frames take more than a third of the usable memory is listed as a problem, with its size and the limit, and is not opened. For a video whose length is not known beforehand, the limit is checked while its frames arrive. With the copies made during the work, it needs twice its size |
| Threads inside OpenCV | `cv2.setNumThreads` in `files.py` | 4 with at least 4 usable cores, otherwise none: with less processor time than threads, the work takes longer |
| Few large pictures at a time | `text_search._score`; `originals.room_if_big`, used when copies are written and checked | a network input of more than 2.5 million pixels (`LARGE`), after which the thread releases its network and a graphics card its memory, and which is searched in overlapping tiles above 4096 × 4096 pixels (`TILE`); open files of more than 100 MB (`BIG_PICTURE`), of which only as many are open as fit into an eighth of the usable memory (`BIG_ONES`), but always one. While files are loaded, `_Room` sets the limit instead |

A file can be approved before its text is known. `Session.searched` then sets the text found to black, and
`Session._check_approval` withdraws the approval if the search failed or nothing would be left.

## One patient in several sessions

The output folder is the study: a second input folder that is saved into it continues it. `clean_copies._name_patients`
chooses the new name, the shift of the dates and the key of the UIDs of a patient from the first of these that has one:

1. the private table of this input folder. It always wins, and one input folder has one name for a patient, whichever
   output folder it is saved to. Exception: somebody else in the output folder has got the same random name by chance;
2. `known_patients.Study`: the patients of other input folders in this output folder, as this computer remembers them;
3. a new random name, which no patient on this computer has ever had.

`known_patients.py` keeps the second one in `PRIVATE_known_patients.json`, after every export and when a folder with a
private table was opened (`clean_copies.remember_patients`). So sessions of earlier versions, or of another computer, are
added once their folder is opened. The output folder says which of the remembered patients belong to the study: a name
counts only if `patients.csv` lists it with a file that this computer has written for this patient. No path is stored,
so the output folder can be moved. The name alone would not do, because there are only a million of them: two studies can
have drawn the same one.

| Patient known by (`Item._patient`) | Recognized in another input folder | Reason |
|---|---|---|
| ID in the DICOM header | yes | not if it stands for nobody, as `ANONYMOUS` or `000`, or is a lone `1` |
| the user's `patients.csv` | yes | a person has said who it is |
| name and birth date in the header, without an ID | yes, if the name has two words and the date is a full one | the same rule joins files within one folder; portable scanners often have no ID |
| name alone, name of a file or folder, nothing | no | `patient01` is somebody else in every folder |

`Traits.contradict` separates two people with the same ID: both have a birth date, or an issuer of the ID, and these
differ. If no birth date agrees, the names separate them as well, unless one has all words of the other, because small
sites count their patients from 1. Of the patients in a `patients.csv`, only the birth dates are compared, because the
table is there where the rest of a header does not say who is who. If the files do not say which of two such patients it
is, the patient gets a new name: nobody guesses.

UIDs are derived with a key, and each input folder has its own (`who_is_who.uid_key`). A patient who comes again keeps
the key of the first session, or the halves of one exam would not belong together. `PRIVATE_uid_key.txt` lists these keys
by the new names (`who_is_who.uid_keys`), so that the private folder is complete without the file of this computer.
`count_anew` sees only the files of one input folder, so the numbers of series and images begin with 1 in each.

## Where identifiers are

| Place | Holds | Leaves the computer |
|---|---|---|
| Folder of the originals | everything; the program opens these files for reading only | no |
| `PRIVATE_do_not_share/` inside it | `PRIVATE_who_is_who.csv` (new name ↔ original file, its exam and patient), `PRIVATE_folder_names.csv` (new ↔ original folder), `PRIVATE_uid_key.txt` (key of the new UIDs, and the keys of patients who came from an earlier session), `PRIVATE_review_decisions.json` (paths of the originals, decisions) and, if a review was started over, `PRIVATE_review_decisions_before.json` (the earlier ones), `PRIVATE_found.json` (SHA-256, regions, position and outline of the text), `PRIVATE_labels.json` (SHA-256, labels), `PRIVATE_checked.json` (SHA-256 of the copies, findings in them). Beside the decisions, the detection results and the labels, a file that ends in `_changes.jsonl` can hold what was added since | no; `.gitignore` lists the folder |
| `PRIVATE_known_patients.json` in the settings folder of the user (`config.settings_folder`) | of every patient saved on this computer: the new name, the shift of the dates, the key of the UIDs, and keyed hashes of the ID (also in one spelling), birth date (also with the name), issuer, words of the name (for each input folder, which can correct what it said), new file names and checksums of the originals. Its key is in it, so it is as private as the folder above | no |
| `PRIVATE_checked_copies.json` beside it | checksums of the copies that were searched for text after a save, and what was found, without the text: `app/last_search.py`. At most 200,000 | no |
| Memory of the program | frames, the DICOM header, the patient of each file (`Item._patient`) and the people in its header (`Item._people`), and with suggested labels the scores of the letters in each place with text (`Item._read`) | no |
| Browser page | frames with their burned-in text, and file names with every word masked that is not known to be harmless (`names.shown_name`). Of the header, the fields of the new file, and the original values only after a click on *Show original values* (`app/inspection.py`). The front page shows the original names of the folders, for the choice of their new names | only to 127.0.0.1, with a random key in the address; the browser is told to store nothing |
| Messages, terminal, exceptions passed to the page | a number and the masked name (`names.label`), and a reason in fixed words (`originals.reason`) | they may: assume that they are copied into reports |
| Output folder | copies with random names, unless the original names were selected, `patients.csv`, `fans.csv`, `regions.csv`, `labels.csv`, `fields_report.csv` | yes, after the review and the check |

## Rules that the code enforces

Each rule has one place that enforces it, and a test that fails without it.

| Rule | Enforced in | Test |
|---|---|---|
| No copy of a file that is not approved | `clean_copies._export`: `item.status == APPROVED` | `test_safety.py::test_only_approved_files_are_written` |
| Nothing is approved without a region, with a failed text search, or with an empty region | `session._why_not_approvable`, used by `Session.approve` and `Session._check_approval`, which `clean_copies._check_approvals` calls again before every export | `test_cleaning.py::test_nothing_is_approved_without_an_area`, `test_background.py::test_a_file_that_could_not_be_searched_is_never_approved`, `test_background.py::test_an_approval_ends_if_nothing_would_be_left`, `test_cleaning.py::test_an_approval_that_is_not_valid_is_never_exported` |
| Every change after an approval withdraws it | `Session._change` | `test_cleaning.py::test_every_change_withdraws_the_approval` |
| An approval covers what the person saw, never more | `CleanPage._approve` compares corners, retained text and black boxes with the page; `Item.shows_more`. The page ignores an approval until a picture, or the line after another shape or layout, was on the screen for 0.2 s (`DOUBLE` in `clean.js`) | `test_impatience_in_browser.py::test_a_region_that_nobody_has_seen_yet_is_not_approved`, `test_app.py::test_approving_and_taking_it_back`, `test_app.py::test_several_files_at_once`, `test_approvals.py` |
| A black box is black in every frame, whatever is below it and whatever is searched, and one that was drawn under one setting counts under all | `Item.black_text`, `Session.black_out`, `Session._apply_saved_decision` | `test_black_boxes.py::test_a_box_is_black_in_every_frame_of_every_kind_of_copy`, `test_black_boxes.py::test_a_box_counts_under_every_setting` |
| A file that could not be displayed as a whole is not approved | `CleanPage._approve`: `Session.could_not_be_seen` | `test_reel.py::test_a_file_that_is_gone_is_not_approved`, `test_reel.py::test_a_failure_is_still_known_after_another_file_was_opened` |
| No copy while files are still being opened | `Session.export`: `is_complete` | `test_background.py::test_what_is_found_after_the_approval_becomes_black` |
| With *Text* switched off, the text network never runs, neither in the review nor in the check of the copies, and both say so | `deidentify._open`, `CleanPage.save`; `item.TEXT_STAYS`, `privacy_check.NOT_SEARCHED` | `test_output.py::test_text_that_stays_is_not_searched_for`, `test_output.py::test_the_check_of_the_copies_does_not_search_for_text_that_stays` |
| A file that nobody searched for text never passes for one without text | `Found.text` is `None`, and `deidentify._open` then searches | `test_output.py::test_a_file_that_was_not_searched_does_not_pass_for_one_without_text` |
| An approval counts only under the setting it was made with, and is not lost under another one | `session._status_under`, `Session._apply_saved_decision` | `test_output.py::test_a_decision_counts_only_under_the_setting_it_was_made_with`, `test_continue.py::test_another_setting_costs_no_decision` |
| Once the copies are there, no message says that nothing was written, and they are always searched | `clean_copies._unless_it_fails` | `test_trouble.py::test_tables_that_fail_after_the_copies_are_there` |
| A copy does not claim to be free of names if a setting leaves more in it | `Item.text_may_stay` | `test_output.py::test_a_copy_with_more_in_it_does_not_claim_to_be_free_of_names` |
| No original folder name in the output, unless it was selected | `output_folders.new_folders` | `test_output.py::test_folders_stay_inside_folders_and_get_new_names` |
| Folders of two input folders do not get the same number | `output_folders.number_folders`, `without_taken` | `test_study.py::test_folders_of_a_later_session_get_the_next_numbers`, `test_study.py::test_folders_that_had_a_number_elsewhere_do_not_get_mixed` |
| A patient who comes again in another input folder keeps name, shift of the dates and UIDs | `clean_copies._name_patients` | `test_study.py::test_a_second_input_folder_goes_on_with_the_study`, `test_study.py::test_two_halves_of_an_exam_stay_one_exam` |
| The next visit does not remove the copies of the last one, although its files have the same names in the same folder | `clean_copies._split`: another exam is another original | `test_study.py::test_a_visit_that_takes_the_place_of_another_leaves_its_copies` |
| A withdrawn copy goes with the next saving, whatever has the place of its original by then | `clean_copies._with_withdrawn` | `test_study.py::test_a_withdrawn_copy_goes_although_the_next_visit_has_its_place` |
| Two people do not become one because of the same ID or the same random name | `known_patients.Traits.contradict`, `who_is_who.can_be_recognised`, `known_patients.Study` | `test_study.py::test_the_same_id_for_two_people`, `test_study.py::test_who_can_be_recognised`, `test_study.py::test_a_new_name_that_somebody_else_got_by_chance` |
| The file of known patients holds no name, ID, birth date or path, and nothing of it enters the output | `KnownPatients.mark` | `test_study.py::test_the_private_file_names_nobody_and_is_for_the_user_alone` |
| Original names go only into an output folder whose name says so | `clean_copies._check_folders`: `MARK` | `test_output.py::test_original_names_go_only_into_a_folder_that_says_so` |
| No copy of an original that changed after the review | `originals.unchanged`: SHA-256; a copy that stays: `originals.stamp` | `test_cleaning.py::test_a_file_that_changed_after_approval_is_not_written` |
| Outside the retained region, every pixel of the copy is black | `clean_copies._write`: `_blacken(frames, keep)`; `clean_copies._verify` reads the copy again | `test_safety.py::test_every_pixel_outside_the_approved_region_is_black_in_the_copy`, `test_cleaning.py::test_a_copy_with_anything_left_outside_the_area_is_refused`, `test_cleaning.py::test_a_copy_with_text_left_in_a_black_box_is_refused`, `test_lossless.py::test_one_pixel_left_outside_the_region_is_refused` |
| *Save without loss* keeps every retained pixel | `dicom_header._jpeg_2000` | `test_lossless.py::test_every_pixel_stays_as_it_is`, `test_lossless.py::test_a_whole_export_keeps_the_pixels_of_the_region` |
| A saved decision counts only for a file with the same content, at the same place or moved from there | `Session._apply_saved_decision`: SHA-256; `Session._decision_before_a_move` | `test_continue.py` |
| No header field that is not listed | `dicom_header.write_clean_dicom` starts from an empty `Dataset` | `test_dicom_privacy.py::test_no_field_of_the_whole_standard_gets_through` |
| A selected field adds only itself, and the front page states correctly what happens to each field | `dicom_header.OPTIONS`; `privacy_check.what_happens` | `test_dicom_privacy.py::test_each_choice_keeps_its_own_fields_and_no_other`, `test_dicom_privacy.py::test_what_the_page_says_about_a_field_is_what_happens_to_it` |
| No original is changed, and nothing is written beside it except the private folder | originals are opened for reading; `clean_copies._check_folders` separates the folders | `test_safety.py::test_no_original_is_changed_by_opening_approving_and_writing`, `test_cleaning.py::test_folders_that_would_mix_private_and_clean` |
| A copy that stays is the one that would be written now | `clean_copies._written_as` | `test_save_again.py::test_what_stays_is_what_would_be_written` |
| No copy is lost if writing fails | temporary folder, then all new copies get their names or none does; earlier copies are set aside and come back (`clean_copies._set_aside`, `_give_names`) | `test_trouble.py::test_a_full_disk_costs_no_clean_file`, `test_output.py::test_trouble_after_the_new_copies_are_written_costs_no_earlier_one` |
| No label names a patient of the folder | `Session.new_label`, `Session._names_someone`, and again before the export; `labels.why_not` for dates and long numbers. A word from a path needs a confirmation (`MayBeAName`) | `test_labels.py::test_a_name_never_becomes_a_label`, `test_labels.py::test_other_names_of_the_patient_never_become_a_label`, `test_labels.py::test_a_word_from_the_path_becomes_a_label_only_if_a_person_is_sure` |
| No identifier in a message | `originals.reason`, `names.label`, `server.where_it_happened`, `clean._in_our_words` | `test_cleaning.py::test_damaged_files_stop_nothing_and_name_nobody`, `test_app.py::test_unexpected_errors_reveal_nothing`, `test_app.py::test_no_warning_of_a_library_quotes_a_header` |
| Only this computer, and only the page with the key, reaches the app | `app/server.py`: 127.0.0.1, key and host name checked for every request | `test_app.py::test_only_the_right_key_and_name_open_the_app`, `test_app.py::test_nothing_is_read_from_somebody_without_the_key` |

## Three frequent questions

**Where is a new DICOM field allowed?** In five places, all of them required:

| Place | What |
|---|---|
| `_slicer/dicom_header.py` | the field in one of the `_describe_…` functions, with a check of its value: a list of permitted words (`WORDS`), a number in a range, or a fixed sentence. Never free text |
| `privacy_check.py`: `STRUCTURE` or `HARMLESS_VALUES` | so that the residual-identifier check does not report the field in the program's own copies |
| `privacy_check.py`: `ROWS` | the row of the field in `fields_report.csv` |
| [safety.md](safety.md#contents-of-a-de-identified-dicom-file) | the row in the table of fields |
| `tests/test_dicom_privacy.py` | a test with an identifier in the field |

**How is the region network replaced?** See [Replacing a network](#replacing-a-network).

**Why was a file not written?** The summary after saving counts the skipped files and those not yet reviewed, and lists
every other one with its number and the reason.

| Reason in the summary | Decided in |
|---|---|
| skipped, or not yet reviewed | `clean_copies._export` |
| listed under "cannot be processed": unsupported format, another modality, damaged | `deidentify._Opening._open_one`, `deidentify._open` |
| "it was changed after loading" | `originals.unchanged` |
| "it was not written completely", "the area outside the retained region is not completely black" | `clean_copies._verify` |
| the approval was withdrawn: the page shows the file as not reviewed | `Session._check_approval` |
| nothing was written at all: files still loading, a full disk, a second export at the same time, a changed private table | `Session.export`, `clean_copies.export`, `clean_copies._only_export`, `clean_copies._alone_in`, `who_is_who.read_keys` |

## Browsers

The pages are plain modules without a build step, so the browser has to know the language that they are written in.
Where it does not, or where JavaScript is switched off, no button works. Both pages then show one line that says so:
the `<noscript>` element, or `app/static/unsupported.js`, which runs after the scripts of the page and is written for
any browser.

| | Chrome, Edge | Firefox | Safari | Decided by |
|---|---|---|---|---|
| The message appears below | 89 | 89 | 15 | [top-level `await`](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/await#browser_compatibility) |
| Every feature in use is available from | 111 | 121 | 16.2 | [`color-mix()`](https://developer.mozilla.org/en-US/docs/Web/CSS/color_value/color-mix#browser_compatibility), [`:has()`](https://developer.mozilla.org/en-US/docs/Web/CSS/:has#browser_compatibility), [`Array.findLast`](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/findLast#browser_compatibility), [`<dialog>`](https://developer.mozilla.org/en-US/docs/Web/API/HTMLDialogElement/showModal#browser_compatibility) |

The versions are those of the compatibility tables of MDN (read in December 2026), for the newest features found in
the scripts and style sheets. No browser of these versions was run. The tests use the current Chromium and Firefox
only, and between the two rows of the table the pages start, but parts of them may fail without a message.

## Modules

All modules are in `src/ultrasound_deidentification/`. Dependencies point one way: no module imports itself through
others, and `config.py` imports no other module. The app only displays; `session.py`, which does not depend on it,
determines what is approved.

| Part | Start here | Further modules |
|---|---|---|
| Shared | `config.py`: shared types, and the number of usable cores | `files.py` reads images and videos, `decoder.py` decodes rare DICOM formats in a separate process, `tables.py` reads and writes tables, `geometry.py` sector and its table `fans.csv`, `regions.py` the table `regions.csv` and its masks |
| De-identification | `deidentify.py`: use from Python; `session.py`: files and decisions | `item.py` one file, `reel.py` the frames of the file on the screen, `originals.py` lists and opens the originals, `search.py` saved results of the detection, `find_area.py` and `fit_area.py` retained region, `whole_top.py` its upper border, `text_search.py` burned-in text, `graphics.py` runs both networks on a graphics card, `processor.py` the text network on the processor, `labels.py` the labels that a person gives, and their table, `label_reader.py` compares text on the image with them, `clean_copies.py` writes the copies, `_slicer/dicom_header.py` new header, `_slicer/image_area.py` corners and pixels of a region, and the rules for finding one, `_slicer/annotation_file.py` regions from SlicerUltrasound, `who_is_who.py` new names and private table, `known_patients.py` the patients of earlier sessions on this computer, `output_folders.py` the folders of the output and their new names, `names.py` file names without identifiers |
| Residual-identifier check | `privacy_check.py`: the check, and the field report | `hidden_parts.py` parts of a file that no viewer displays |
| App | `app/server.py`: web server, `app/start.py`: front page | `app/clean.py` the page for the review. Parts: `app/folders.py`, `app/folder_window.py`, `app/gallery.py`, `app/header_fields.py`, `app/inspection.py` the header of a new file before it is saved, `app/last_search.py` |
| Pages | `app/static/start.js`, `app/static/clean.js` | no external libraries and no build step. On the front page: `app/static/fields.js` metadata, `app/static/output.js` images and folders, `app/static/lists.js` the lists of labels, which `app/label_lists.py` keeps in the settings folder of the user. In the review: `app/static/viewer.js` one file on the screen, `app/static/labels.js` its labels, `app/static/inspect.js` its new header, `app/static/saving.js` the windows before and after an export, `app/static/several.js` six at once, `app/static/kept.js` draws the retained region. On both: `app/static/common.js` requests to the server, `app/static/unsupported.js` the message of a browser that cannot run the others. The other scripts each draw one part of a page |
