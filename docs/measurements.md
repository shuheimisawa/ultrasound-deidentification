# Measurements

Each section names the script or test behind its numbers, or states that these are not in the repository. System:
Ryzen 9 9900X (12 cores), RTX 5080, Ubuntu 26.04, Python 3.12, December 2026.

*CI* is the confidence interval.

## Retained region

The *retained region* is the part of the image that remains after de-identification. The program proposes a curvilinear
region (four corners), a sector (three corners), a rectangle or the full image, and a person reviews it. The region can
be upside down, and it can consist of two images of the same shape side by side. It is *incorrect* if its border
deviates at any point by more than 2% of the image width, or 16 pixels of 800.

**Final test: 151 images from 16 sources, used for neither training nor development.** The images were collected and
marked, and the criteria for the replacement of the previous network defined, before either network was applied to them.
The test was performed once.

| | Previous network | Present network (95% CI) |
|---|---:|---:|
| Incorrect | 23.8% | **15.9%** (11.9 to 19.9) |
| Too large at any point | 12.6% | 4.6% |
| Too small at any point | 17.9% | 11.9% |
| Border deviates by more than 10% | 11.9% | 7.3% |
| Burned-in text outside the true region included, before text removal | 2.0% | 0% |
| No region proposed | 0.7% | 0% |
| Dice / IoU of the region | 0.959 / 0.939 | 0.981 / 0.966 |
| Corner error, median / mean, percent of the image width | 0.33 / 2.64 | 0.25 / 0.58 |
| Corners within 2% (428 corners of 132 images) | 88.1% | 96.5% |

- The difference in incorrect regions is -7.9 percentage points (95% CI -12.6 to -3.3).
- In 13 of the 24 incorrect regions, only a black part without visible tissue is omitted, mostly below the deepest
  tissue. This distinction was made after the test. Without these 13, 7.3% are incorrect (11 of 151).
- The result depends on the source: 0% in seven sources, and 9 of 9 images of one source of ovarian images, whose depth
  scale extends far below the visible tissue.
- Images of other layouts are not included above. Incorrect with the previous and the present network: 12 and 7 of 14
  images of other shapes, 7 and 4 of 9 screens with several images, 5 and 2 of 14 inverted images.
- AI annotators marked the true regions.
- After the test, the fitting of the shape was corrected for two causes of error that these images revealed: a sector
  steered to one side, and a single image at the border of the file that was taken for two. The table shows the result
  before this correction. It changed 2 of 507 test images, both from incorrect to correct, and none of 616 others.

**Complete DICOM files: 1,980 patients of one hospital network.** One file of each patient, 992 cine loops and 988
single images, drawn at random from the
[Clinical Ultrasound Image Repository](https://registry.opendata.aws/clinical-ultrasound-image-data/) of the University
of Iowa. None of its images was used for training. The plan was fixed before the files were downloaded. The tables show
the present version. An earlier version, applied once, had the same share of incorrect regions; its errors led to the
changes named below the tables, so the present numbers are not those of an independent test. The files were also used to
choose between versions of the text network.

| Files with one ultrasound image | All | Single images | Cine loops |
|---|---:|---:|---:|
| Files | 1,902 | 975 | 927 |
| Region proposed | 1,901 | 974 | 927 |
| Incorrect: border deviates by more than 2% of the image width (95% CI) | **11.7%** (10.3 to 13.1) | 7.1% (5.5 to 8.7) | 16.5% (14.2 to 19.0) |
| By more than 4% | 3.7% | 3.4% | 4.0% |
| By more than 10% | 0.8% | 0.6% | 1.1% |
| Too large at any point / too small at any point | 6.1% / 6.0% | 4.1% / 3.5% | 8.2% / 8.7% |
| Dice / IoU of the region | 0.992 / 0.986 | 0.991 / 0.983 | 0.994 / 0.988 |

| Whole program | Result |
|---|---|
| Files opened | 1,980 of 1,980 |
| De-identified copies written | 1,977. In three files no region was proposed |
| Part of the region that was removed as text | 0.5% on average; more than 10% in 11 files |
| Residual-identifier check of the copies | nothing in the headers; findings in 87 images, all inspected: scale and focus marks, peaks of ECG curves, arrows, speckle, and seven single letters and digits, no name |
| Text left in the copies of the earlier version, searched by AI reviewers | no name, date or number of a patient. 12 of 12 names inserted as a control were found |

- The names had been removed from the images before their publication, so this test cannot show how many are found.
- 75% of the files are from Philips scanners. AI annotators marked the true regions, two for each file and a third where
  they disagreed.
- Incorrect by discipline: abdomen 9.4%, obstetrics and gynecology 5.7%, heart 20.8%.
- Changes after the earlier version: where the region network is uncertain, a region that omits more than 15% of what
  the network has marked is replaced. In four files whose image had been omitted entirely, 12 to 30% of it are omitted
  now. The text network was replaced, and the shape of the text becomes black instead of a box around it.

**Partly dark images.** In 63 marked images from the sources of tests 3 and 4 (listed below) and of the final test, the
scan lines at one side were darkened, as where the transducer loses contact with the skin:

| Darkened part | Incorrect, previous network | Incorrect, present network |
|---|---:|---:|
| None | 17% | 8% |
| 20% of the scan lines, gradual | 27% | 10% |
| 35% of the scan lines, gradual | 24% | 10% |
| 20%, black with a sharp edge | 97% | 86% |
| 35%, black with a sharp edge | 94% | 73% |

A black part with a sharp edge cannot be distinguished from the background of the screen and requires a manual
correction.

**Development.** Earlier tests of the previous network, a U-Net with 0.95 million parameters that was trained on 225
images:

| Test | Images | Incorrect (95% CI) |
|---|---:|---:|
| 1. Difficult images, ten sources; each tested with a network that was trained without it | 317 | 16% |
| 2. 16 further sources | 240 | 20% (15 to 24) |
| 3. 14 further sources | 164 | 20% (15 to 26) |
| 4. 12 further sources | 114 | 17% (11 to 22) |

Tests 3 and 4 were used for development afterward. On their 278 images, which none of the networks was trained on, the
candidates were compared, always with the same fitting of the shape:

| Network | Training images | Incorrect |
|---|---:|---:|
| U-Net, 0.95 million parameters (previous) | 225 | 18.7% |
| The same | 3,523 | 14.4% |
| ConvNeXt nano encoder, 17.1 million parameters, pretrained on ImageNet, 18,000 steps (**present**) | 3,523 | **6.5%** |
| The same, 36,000 steps | 3,523 | 6.5% |
| The same, without pretraining | 3,523 | 50.0% |
| ResNet-34 encoder, without pretraining | 3,523 | 15.5% |

- The present network was selected on these images, so its 6.5% are optimistic; the final test is not affected.
- Two earlier candidates with the same encoder and fewer training images did not meet the criteria for a replacement.
- The simple rules that are used without a network were incorrect in 39% of test 1.

**The upper border.** A deviation of less than 2% of the image width counts as correct above, but directly below the
probe it can remove the tip of a sector or the pleura. The program therefore moves the upper border and the sides
outward, as long as tissue is visible right behind them. The table shows how much of the visible tissue in the first 12%
of the depth the proposed region omits, in the 1,976 of the complete DICOM files above that show an image. Tissue is
what is brighter than a gray level of 25, without text and without the thin lines that a scanner draws. The limits of
this step were set on 615 other images.

| Visible tissue below the probe that the region omits | Before | Present version |
|---|---:|---:|
| Median / mean | 1.2% / 1.6% | 0.0% / 0.3% |
| Files in which more than 2% are omitted | 365 | 31 |
| More than 5% | 59 | 10 |
| More than 10% | 13 | 4 |

- In no file does the region omit noticeably more than before (at most one percentage point).
- In the files with more than 10%, the proposed region has the wrong shape: a sector whose tip is almost black, one that
  is steered to one side, an image that is upside down, and a shape with more corners. A person has to correct these.
- By the criterion of 2% of the image width, 255 of these files are now incorrect instead of 238. In the 24 regions that
  became too large, all of the added part is black or contains marks of the depth scale, but no text.

**Two images side by side.** The program also fits the output of the network to the same shape twice, and searches the
line between two images. In tests 3 and 4 and the final test, none of 491 single images was taken for two, and 7 of 16
screens with several images were recognized as two. If more than two images are on the screen, a person has to set the
region. If the second image is black and the line between them is not visible, the distance is estimated and often
incorrect.

The scripts of these studies and the marked regions are not in the repository; the
[model card](../src/ultrasound_deidentification/_models/README.md) describes the training. To repeat the measurement on
other files, review a folder in the app, correct the regions, and run

```bash
uv run python scripts/measure_area.py FOLDER
```

**Shape of the sector.** The scan lines of a phased-array transducer originate from one point, so its image has three
corners; that of a curvilinear transducer has four. The shapes that the program proposed for public files of known
transducer types:

| Transducer | Files | Three corners | Four corners | Rectangle |
|---|---:|---:|---:|---:|
| Phased array, heart | 1,000 cine loops | **1,000** | 0 | 0 |
| Curvilinear, liver | 733 images | 0 | **732** | 1 |
| Linear, breast | 256 images | 0 | 31 | 225 |

A linear transducer can steer its beams outward, so four corners can be correct. The training set of the network
included 25 of these liver images and 15 of these breast images.

## Detection of burned-in text

An identifier is *missed* if more than 10% of its strokes are visible in any frame of the copy, although every proposed
region was approved unchanged. The detection supports the reviewer and does not replace the review.

**Synthetic screens.** 1,998 files in imitated layouts of 35 scanners, from Aloka to Toshiba, and in 21 file formats,
two of which are unsupported (24 files, all rejected). They contain synthetic identifiers in the header, around the scan
and on the tissue, drawn by software. The images are public. The text networks were trained with neither their sources
nor their 54 fonts; the region network was trained on images from six of the seven sources. Two earlier sets of the same
kind were used for development. This one was applied to four text networks in turn, once each when it was final; the
table compares the last two. No image or result of it was used for the training. The generator is not in the repository.

| Identifiers | Number | Missed, previous network | Missed, present network (95% CI) |
|---|---:|---:|---:|
| Within the scan, typical: at least 10 pixels high, horizontal, clear contrast | 1,700 | 0 | **0 (0.0%, 0.0 to 0.2)** |
| Within the scan, difficult: at least one of the properties below | 1,549 | 8 | **9 (0.6%, 0.3 to 1.1)** |
| Around the scan | 3,637 | 0 | **0 (0.0%, 0.0 to 0.1)** |
| In the header, the metadata or the file name | 1,974 files | 0 | **0 (0.0%, 0.0 to 0.2)** |

| Difficult property (an identifier can have two) | Number | Missed, previous network | Missed, present network |
|---|---:|---:|---:|
| Faint: contrast of 12 to 56 of 255 gray levels, median 31 | 245 | 8 | 8 (3.3%) |
| Vertical | 270 | 2 | 1 (0.4%) |
| Slanted | 243 | 1 | 0 |
| Upside down | 121 | 0 | 0 |
| Visible in a few frames of a cine loop | 86 | 0 | 0 |
| Very small: 5 to 9 pixels high | 246 | 0 | 1 (0.4%) |
| Arabic, Cyrillic, Devanagari, Greek, Hebrew, Chinese, Japanese, Korean or Thai script | 133 | 0 | 0 |
| Moving with the image | 89 | 0 | 1 (1.1%) |
| On the brightest tissue | 105 | 0 | 0 |
| At the border of the scan | 135 | 0 | 0 |
| Visible in one frame of a cine loop | 94 | 0 | 0 |

- Eight of the nine missed identifiers are faint.
- In 350 files without identifiers, the detection removed 0.03% of the scan on average, and 3.5% at most.
- **The criteria for replacing the network** were written down before the last four stages of its training. It met
  nine of ten, among them at most 10 missed difficult identifiers on this set, and at most 18 of 185 lone letters. The
  tenth concerns the first 12% below the probe in the 1,977 complete DICOM files. Marks of text cover 0.56% of it on
  average (previous network 0.61%), but more than 10% of it in 33 instead of 32 files. In four of the five files that
  are new among them, text lies there; in the fifth, bright tissue was taken for text. This was accepted.

**Published images.** Text that scanners and authors wrote into real images, and marks that are no text. The networks
were not trained on these images. They were opened twice, once for each of the two networks when it was final. AI models
marked the text.

| | Previous network | Present network |
|---|---:|---:|
| Text missed, 128 images of case reports with 1,393 texts | 32 (2.3%) | **21 (1.5%)** |
| Text missed, 15 images of liver examinations with 161 texts | 6 | 1 |
| Places marked by mistake in these 143 images | 20 | 12 |

**Letters, short names and marks.** These images were used to choose between versions, so the numbers may be slightly
too favorable. The previous network was trained to leave lone letters visible, as marks; the present one treats them as
text, because nobody can tell them from an initial:

| | Number | Previous network | Present network |
|---|---:|---:|---:|
| Lone letters in published images, such as *P* or *V*, not marked | 185 | 165 | **10** |
| Lone letters drawn on plain gray or on training images, not marked | 3,840 | 97% | 12% |
| Calipers, bars, scales, crosses and focus marks taken for text | about 1,270 | 14 | 10 |
| Echocardiography loops in which a piece of the ECG became black | 110 | 2 | 1 |
| Names, initials and numbers in 21 forms, such as *J.S.*, *J S* or *Ali*, missed | 6,300 | 2.7% | 0.7% |
| Of these, an initial with a wide gap to the name, such as *Smith   J* | 600 | 22% | 2.8% |
| Names of three letters without any other text, such as *Kim*, missed | 10,240 | 2.1% | 2.8% |

A lone initial can therefore remain visible, in particular an *I*, *O* or *X*, which look like a bar, a ring or a cross.

**Text in a single frame, at the worst place.** Of a cine loop, the network receives every fourth frame, and of every
eight frames the darkest and the brightest value of each pixel. Text that is visible in one of the other frames only,
and is neither darker nor brighter than the tissue that moves through the same place, is in none of these images. For
this test, 272 synthetic identifiers were drawn into one such frame, where the tissue moves most, on public loops of
the lung, leg veins, stomach and carotid artery that hold no text.

| Contrast with the tissue in that frame | Identifiers | Missed |
|---|---:|---:|
| At least 60 of 255 gray levels | 114 | 1 |
| 30 to 60 | 62 | 12 |
| Less than 30 | 96 | 57 |

Text that is visible for longer is found as in the tables above. One more image for the network, with the value of each
pixel that differs most from its median, would find 8 of these 70 for a quarter more time, and was not added.

**MIDI-B**, the public benchmark for the de-identification of DICOM files
([doi:10.7937/cf2p-aw56](https://doi.org/10.7937/cf2p-aw56)). Its files contain synthetic identifiers, and The Cancer
Imaging Archive (TCIA) published its own de-identified versions of them. Every word that TCIA removed must be missing
in the copy of this program.

```bash
uv run python scripts/measure_midi_b.py SYNTHETIC CURATED MIDI-B-UID-Mapping-Test.csv
```

The benchmark has a test and a validation part, each with its own table of UIDs, so the script runs once for each. The
ultrasound images are 67 files with 1,287 fields in the test part, and 143 files with 3,250 fields in the validation
part.

| Part of MIDI-B | Files | Fields with identifiers | Words retained |
|---|---:|---:|---:|
| All ultrasound images, GE LOGIQ E9 and Siemens S2000 | 210 | 4,537 | **0** |
| All 3D ultrasound volumes, one slice of each with the original header | 59 | 968 | **0** |
| X-ray images (CR and DX) with their original headers | 158 | 4,143 | **0** |

The program rejects the 3D volumes and the X-ray images. For this test they were converted to single ultrasound images
with their original headers. 56 of the X-ray images contain burned-in synthetic identifiers, in 60 legible places: all
were removed. The official answer key was not used: it also requires fields that this program omits on purpose, such as
shifted dates. Two of the patients in the ultrasound images are from the collection CPTAC-PDA, with which the networks
were also trained. This does not affect the table, which counts words in the header.

**Breast images.** Synthetic names, dates and numbers were drawn on 256 breast images, 10 to 40 pixels high, in fonts
that were also used for the training.

```bash
uv run --with matplotlib python scripts/measure_text_search.py FOLDER
```

| Color of the text | Identifiers | Missed |
|---|---:|---:|
| White | 400 | 1 |
| White, less than 40 of 255 gray levels brighter than the tissue (part of the above) | 27 | 1 |
| Yellow, green, cyan, orange and magenta, 300 of each (`--colour`) | 1,500 | 0 |
| Blue | 300 | 2 |
| Red | 300 | 2 |
| No text | 400 images | 0 detections |

## Suggestion of labels

Optional. The suggested labels are shown with each file, and approving the file accepts them, so a wrong one costs more
than a missing one. The network was final before the test, which was performed on 2026-12-28. It was the second one: the
first showed that the numbers 12, 14 and 16 of a depth scale were taken for L2, L4 and L6, after which the network was
trained again.

The rule that compares its scores with the list was changed afterwards, because of one more test: the header of an image,
with the name of the patient, hospital, exam and settings, is full of words that are labels elsewhere, such as Left in
"Dual Left" or Med in "Lakewood Med Ctr". Until then, one word of a line was enough for a suggestion. Now, a line counts
only if all of its words are labels, or words that sonographers type beside them, such as LUNG in "LUNG R1". The rule was
made with 420 synthetic screens without labels and tested on 600 others, with other names, hospitals and settings:

| Header without any label, 7,116 places on 600 screens | Before | Now |
|---|---:|---:|
| Wrong suggestions, all 15 lists together | 4,753 | 5 |
| Screens with a wrong one, mean of the lists | 37% | 0.06% |
| Screens with a wrong one, list with the most | 75% (thyroid) | 0.2% |

The side in the title of an exam, such as "US BREAST RT LIMITED", counts as wrong here, because it can be that of another
image. The 5 come from one text, "Focus Mid". The price is that more labels are missing.

Doubt is no finding: "No effusion", "Effusion no", "r/o effusion" and "? R1" led to no suggestion in 90 renderings each
(30 typefaces, 3 sizes). The network does not know the question mark, so "Pneumothorax?" was suggested as Pneumothorax in
7 of 90.

All tests below were repeated with the new rule. They are not unseen any more: after a look at what was wrong and missing
in them, "1:00" came to need its colon, because 100 on a scale was taken for it, and words such as AO and LUQ were added
to those that may stand beside a label. In the test with the headers, this removed one wrong suggestion of 1:00.

| Final test | Goal | Outside the scan | On the scan |
|---|---:|---:|---:|
| Synthetic screens: labels found | 95% | 83.3% of 1,068, **below the goal** | 89.0% of 355, **below the goal** |
| Synthetic screens: suggestions that are right | 98% | 99.7% of 893 | 100% of 316 |
| Real images: labels found | 90% | 69 of 76 | 13 of 20, **below the goal** |
| Real images: suggestions that are right | 98% | 72 of 73 | 13 of 13 |

| Final test | Goal | Result |
|---|---:|---:|
| Usual spelling, such as R1: found / wrong label | 95% / 0.5% | 99.1% / 1 of 1,304 |
| Other spelling, such as r 1 or R-1: found / wrong label | 90% / 0.5% | 93.1% / 1 of 1,291 |
| Similar text and names of persons with a suggestion | 1% | 1 of 1,046 |
| Synthetic screens with a wrong suggestion | 2% | 0.4% of 700 |
| Additional time, of that of the text detection | 10% | 9.8% of all files together; still images alone 15.9%, **above the goal** |
| Additional time for a typical file, two processor threads | 100 ms | 9 ms; 95% of the files below 21 ms |

Most labels that are not found stand beside a word that the program does not know, such as "seq R1". Such a file gets no
suggestion, and a person can choose the label.

The lists that come with the program were tested separately, with labels typed onto public images without text, one or
several in a line, in usual and in other spellings, and with other text in between:

| List | Labels found | Suggestions that are right |
|---|---:|---:|
| Lung, 8 zones | 96.5% of 144 | 100% of 139 |
| Lung, 12 zones | 97.8% of 134 | 100% of 131 |
| Heart | 99.1% of 113 | 100% of 112 |
| eFAST | 98.4% of 122 | 100% of 120 |
| Abdomen | 97.7% of 129 | 100% of 126 |
| Kidneys | 95.3% of 129 | 100% of 123 |
| Aorta | 98.4% of 126 | 100% of 124 |
| Leg veins | 89.1% of 138 | 100% of 123 |
| Carotid | 98.5% of 132 | 100% of 130 |
| Thyroid | 97.9% of 143 | 100% of 140 |
| Breast | 97.0% of 134 | 100% of 130 |
| Pelvis | 95.2% of 147 | 100% of 140 |
| Obstetrics | 94.8% of 116 | 100% of 110 |
| Scrotum | 95.8% of 143 | 100% of 137 |
| Joints | 97.8% of 138 | 100% of 135 |
| **All** | 96.6% of 1,988 | 100% of 1,920 |

The real images are few, so they do not prove 98%. The labels of the synthetic screens stand where sonographers type
them, among settings, depth scales, measurements and names. `l1` with a small L is not suggested for L1, because it looks
like 11 in many typefaces (1 of 49 found). A setting that is spelled like a label, such as R5, is suggested as one. The
real texts were transcribed by eye before the network was applied to them; they come from case reports and the DICOM
files of the University of Iowa named below, which were used for no training.

## Processing time and memory

**De-identification.** `scripts/measure_speed.py` opens a folder, approves every file without a look, writes the copies to
a temporary folder and checks them. Without a folder, it makes 4 cine loops of 200 frames and 40 images, all uncompressed
with 1024 x 768 pixels. On the processor only, with OpenVINO:

```bash
uv run python scripts/measure_speed.py FOLDER
```

| Step, in ms per frame | 4 cine loops and 40 images, two runs | One cine loop | 24 files from scanners, 1,755 frames | Highest memory |
|---|---:|---:|---:|---:|
| Read the files, detect the region and the text | 11.4 and 11.3 | 10.0 | 10.0 | 2.7 GB |
| Write the copies, and compare each with what was approved | 1.2 and 1.2 | 1.4 | 1.2 | 1.4 GB |
| Search the copies for residual identifiers | 8.2 and 8.4 | 8.9 | 8.3 | 1.6 GB |

The last step looks for text in every frame of the copies once more, so it takes almost as long as the first. In the app,
it runs in the background after saving.

**OpenVINO and OpenCV.** Without OpenVINO, as on macOS and on ARM processors, OpenCV runs the text network. On the same
computer, it took 20.5 and 17.1 ms per frame to read and to search the made-up files, and 19.5 and 17.8 ms for those from
scanners. Both found the same text and the same regions in 144 of 144 files.

**With a graphics card.** 40 cine loops and images from scanners, chosen at random, with 2,168 frames in total, on the
computer above, timed by a script that is not in the repository. The two runs with the card differed by less than 10%;
the first of them is shown. The processor was measured with version 0.2.1, which used OpenCV. With OpenVINO, it needs
about half of that, so the card is about 3 times as fast to open files and 4 times as fast to check them:

| Step | Processor only, OpenCV | With the graphics card |
|---|---:|---:|
| Open the files, detect the regions and the text | 44.0 s | 8.0 s |
| Write the copies | 3.0 s | 2.9 s |
| Check the copies | 35.9 s | 4.6 s |
| Highest memory of the program | 2.8 GB | 3.8 GB |

Both ways gave the same findings: the same text in all 40 files, and regions whose corners differed by at most 0.003
pixels, which changed single pixels in four files. In 6.74 million cells of real images, no score of the card fell on
another side of a threshold than that of the processor, and the largest difference was 0.00003. Without a graphics
card, the previous text network took 32 s to open these files, and 27 s to check the copies.

**Opening a file from the list.** From the click until its first frame is on the screen, in Chromium on the same
computer, once each. The compressed files have 64 to 200 frames with 1024 x 768 pixels:

| File | Time |
|---|---:|
| 40 files from scanners, while the text detection is running | 0.04 s (median), 0.1 s (longest) |
| Uncompressed recordings of 0.8 to 1.6 GB | 0.03 to 0.04 s |
| JPEG, lossless JPEG | 0.04 to 0.05 s |
| JPEG 2000, JPEG-LS | 0.14 to 0.17 s |

**Every button, with 20 to 20,000 files.** From the key until the screen shows the result, in Chromium on the same
computer without a graphics card, timed by scripts that are not in the repository. The first column has 24 cine loops and
images from scanners, the other one 20,000 made-up images of 640 x 480 pixels that an earlier session had searched. One
run each, and the median of up to three presses:

| Step | 24 files | 20,000 files | 20,000 files, version 0.2.1 |
|---|---:|---:|---:|
| *Approve*, six files at a time | 0.03 s | 0.05 s | 0.10 s |
| Next six files | 0.05 s | 0.03 s | 0.03 s |
| *Approve*, one file | 0.06 s | 0.05 s | 0.11 s |
| A label | 0.03 s | 0.05 s | 0.05 s |
| *Undo* | 0.11 s | 0.07 s | 0.11 s |
| Another shape of the region | 0.05 s | 0.05 s | 0.10 s |
| *Inspect* | 0.05 s | 0.05 s | |
| *All files* | 0.08 s | 0.5 s | 0.7 s |
| *All files*, to the end of the list | | 0.2 s | 1.8 s |
| Go on with a review, until the first six files are displayed | | 1.3 s | 2.8 s |
| The same, until all files are listed | | 25 s | 66 s |

The 24 files were new to the program: the first six were displayed after 3.4 s, and the search for text in all 1,755 frames
had ended after 18 s.

**Large recordings.** Cine loops of 220 frames with 1024 x 768 pixels in color, 519 MB each if they are not compressed. A
script approved six files every 1.5 seconds, faster than a person can look at them:

| Step | Version 0.2.1 | Now |
|---|---:|---:|
| Open the folder, until the first six loops are displayed | 15 s | 3 s |
| From Enter until the next six loops are displayed, longest | 21 s | 1.0 s |
| The same with 24 files from scanners, on 4 of the 24 threads of the processor | 9.4 s | 0.2 s |

With 8 GB of memory and 8 threads of the processor, set as limits of the program, the first six take 5.5 s instead of
16 s, and the program takes up to 3.4 GB.

With OpenCV, the text detection takes 4 seconds for such a loop. It is needed in every frame, continues during the
review, and has to end before the copies can be saved. OpenVINO does it in about half of the time, and a graphics card
in about a fifth, see above.

**Lossless images.** The page gets every frame as a lossless PNG. Of 24 files from scanners, it took 4.2 ms to make one and
2.2 ms to show it. A JPEG of quality 95 took 1.7 and 2.4 ms, and faint letters, 4 gray levels brighter than their
background, lost 6% of their contrast. That difference in time cannot be noticed, so the images stay lossless.

**The app on a low-performance computer.** App and browser were limited to a third of one core and 2 GB of memory, which
by its PassMark single-core score corresponds to a laptop with an Intel Celeron N4020. This is an emulation; no such
device was tested. A script, not in the repository, operated the pages in Chromium with 5 cine loops of 100 frames and
15 images of 1024 x 768 pixels, and approved six files every 6 seconds. One run each:

| Step | Computer above | Low-performance computer |
|---|---:|---:|
| Open the folder, until the first six files are displayed | 1.6 s | 9.8 s |
| From Enter until the next six files are displayed, longest | 0.1 s | 2.4 s |
| After the last approval, until the files can be saved | 0.0 s | 64 s |
| Save 20 de-identified copies | 2.3 s | 17 s |

The 64 seconds are the text detection, which accounts for most of the computation and continues during the review. The
table was measured with the previous text network and OpenCV, with which the present one takes about a third longer.

**Memory for thousands of files.** 10,000 different images, made of 3,000 public ultrasound images at four sizes, were
opened, searched, approved, written and checked in one run on the computer above. A script, not in the repository, did
this without the browser:

| Step | Highest memory of the program during this step |
|---|---:|
| Open and search, files 1 to 1,000 | 1.2 GB |
| Open and search, files 4,001 to 5,000 | 1.3 GB |
| Open and search, files 9,001 to 10,000 | 1.5 GB |
| Write 10,000 copies | 0.8 GB |
| Check 10,000 copies | 1.3 GB |

Two small pictures of each file stay in memory, 52 KB on average, or 0.5 GB for 10,000 files. Cine loops need more: 24
loops of 100 frames with 1024 x 768 pixels took up to 1.9 GB, because several are open at the same time. One long
recording takes about twice the size of its frames in addition to the networks. It is refused if its frames alone would
fill more than a third of the memory of the computer. In a separate run with 10,000 files, the browser took up to 0.9 GB
with all of them in one view.

## Not yet measured

- Detection of handwriting.
- Region detection on handheld devices.

## Data

All datasets are public. The [model card](../src/ultrasound_deidentification/_models/README.md) lists the training
images of the networks.

| Used as | Source | License |
|---|---|---|
| Breast lesion, linear transducer | Pawłowska et al. (2024), Breast-Lesions-USG, [doi:10.7937/9WKK-Q141](https://doi.org/10.7937/9WKK-Q141) | CC BY 4.0 |
| Liver and gallbladder, curvilinear transducer | LUS-7Seg, patients 2093 to 2255, [doi:10.17632/cwc37g672d.1](https://doi.org/10.17632/cwc37g672d.1) | CC BY 4.0 |
| Echocardiography, phased-array transducer | Leclerc et al. (2019), [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/), [doi:10.1109/TMI.2019.2900516](https://doi.org/10.1109/TMI.2019.2900516) | CC BY-NC-SA 4.0, non-commercial use only |
| Complete DICOM files | [Clinical Ultrasound Image Repository](https://registry.opendata.aws/clinical-ultrasound-image-data/), University of Iowa, managed by the MONAI Development Team | CC BY-NC 4.0, non-commercial use only |
| Published images | Case reports and [B-mode-and-CEUS-Liver](../src/ultrasound_deidentification/_models/README.md), images that were set aside from those of the training | CC BY 4.0, 3.0, 2.5 and 2.0 |
| De-identification benchmark | [MIDI-B](https://doi.org/10.7937/cf2p-aw56), The Cancer Imaging Archive | CC BY 4.0 |
| Tissue of the synthetic screens: liver mass | Xu et al. (2022), [doi:10.5281/zenodo.7272660](https://doi.org/10.5281/zenodo.7272660) | CC BY 4.0 |
| Leg veins | Didaskalou et al. (2025), ThrombUS+, [doi:10.5281/zenodo.17664207](https://doi.org/10.5281/zenodo.17664207) | CC BY 4.0 |
| Stomach | Singleton and Wall (2026), PhysioNet, [doi:10.13026/xpj0-mv11](https://doi.org/10.13026/xpj0-mv11) | CC BY 4.0 |
| Fetal abdomen | Santos (2023), [doi:10.17632/4gcpm9dsc3.1](https://doi.org/10.17632/4gcpm9dsc3.1) | CC BY 4.0 |
| Muscle | Meiburger (2021), [doi:10.17632/3jykz7wz8d.1](https://doi.org/10.17632/3jykz7wz8d.1) | CC BY 4.0 |
| Cervix | Bai (2025), FUGC, [doi:10.5281/zenodo.16893174](https://doi.org/10.5281/zenodo.16893174) | CC BY 4.0 |
| Fatty liver | Byra et al. (2018), [doi:10.5281/zenodo.1009146](https://doi.org/10.5281/zenodo.1009146) | CC BY 4.0 |
| Simulated echocardiography | generated by `tests/synthetic.py` | Apache 2.0 |
