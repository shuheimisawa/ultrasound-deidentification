# Networks in this package

The networks are part of the package, so it works without an internet connection and no image leaves the computer.

## Text detection

`burned_in_text.onnx` marks the lines of burned-in text in an ultrasound image. It does not read the text.

| | |
|---|---|
| Architecture | Fully convolutional encoder-decoder with 0.44 million parameters (1.8 MB), designed for this task. Input: the image, and how much each pixel changes between the frames of a video. One score for 4 x 4 pixels |
| Authors | This project, see [training procedure](#training-procedure-of-the-text-detection) |
| Training data | 11,049 public ultrasound images from the sources below, with synthetic text and with the text that scanners and authors wrote into them. The identifiers are synthetic, apart from dates, numbers and names that remain visible in single published case reports. The network learns where text is, not what it says |
| Performance | See [measurements.md](../../../docs/measurements.md#detection-of-burned-in-text) |
| SHA-256 | `3e8cb566ba0f2a83321e460407c638ff1fe8cd12e3380f03c603745b15e20dfa` |
| License | Apache 2.0, as the rest of the project |

| Source | Images | Authors | License |
|---|---:|---|---|
| [A Pulmonary Ultrasound Dataset for Tumor Segmentation and Classification](https://doi.org/10.6084/m9.figshare.32672274) | 2,756 | Wang, 2026 | CC BY 4.0 |
| [PSFHS](https://doi.org/10.5281/zenodo.10969427) | 1,358 | Bai, 2024 | CC BY 4.0 |
| [Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions](https://doi.org/10.6084/m9.figshare.31927908) | 781 | Liu et al., 2026 | CC0 1.0 |
| [GastricUS-Seg](https://doi.org/10.6084/m9.figshare.34033485) | 616 | Zhao et al., 2026 | CC BY 4.0 |
| [Lung Ultrasound Imaging Dataset](https://doi.org/10.17632/h923m366sf.2) | 401 | Katumba et al., 2025 | CC BY 4.0 |
| [FOCUS](https://doi.org/10.5281/zenodo.14597550) | 300 | Wu et al., 2025 | CC BY 4.0 |
| [Common Carotid Artery Ultrasound Images](https://doi.org/10.17632/d4xt63mgjm.1) | 268 | Momot, 2022 | CC BY 4.0 |
| [BiElast-CTS](https://doi.org/10.6084/m9.figshare.32316171) | 147 | Mohebbi, 2026 | CC BY 4.0 |
| [CMB-LCA](https://doi.org/10.7937/3CX3-S132), [CMB-MEL](https://doi.org/10.7937/GWSP-WH72), [CMB-CRC](https://doi.org/10.7937/DJG7-GZ87), [CMB-BRCA](https://doi.org/10.7937/dx22-8j71), [CPTAC-PDA](https://doi.org/10.7937/K9/TCIA.2018.SC20FO18), [CPTAC-UCEC](https://doi.org/10.7937/K9/TCIA.2018.3R3JUISW), [CPTAC-AML](https://doi.org/10.7937/TCIA.2019.B6FOE619), [CPTAC-STAD](https://doi.org/10.7937/jw9a-8k71), [VAREPOP-APOLLO](https://doi.org/10.7937/ghkn-md15): color Doppler, spectral Doppler and B-mode images of 35 patients, and combined frames of 39 cine loops | 1,408 | See [region detection](#region-detection) | CC BY 4.0 |
| Figures of 1,392 case reports in [PubMed Central](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/): echocardiography, spectral Doppler and M-mode, many with an ECG curve, calipers, arrows and labels | 2,189 | See the [list of articles](../../../docs/training_case_reports.csv) | CC BY, version 2.0 to 4.0, as listed |
| [B-mode-and-CEUS-Liver](https://doi.org/10.7937/TCIA.2021.v4z7-tc39), 79 patients | 722 | Eisenbrey, Lyshchik and Wessner, 2021, The Cancer Imaging Archive | CC BY 4.0 |
| [NInFEA](https://doi.org/10.13026/c4n5-3b04), fetal spectral Doppler | 60 | Pani et al., 2020, PhysioNet | Open Data Commons Attribution License 1.0 |
| [Impact of pulsed-wave-Doppler velocity-envelope extraction techniques](https://doi.org/10.17632/pg2djw3sjc.1), fetal spectral Doppler | 43 | Sulas et al., 2021 | CC BY 4.0 |

### Training procedure of the text detection

The scripts are not in the repository; the settings are listed here. Training took 414,000 steps, about 10 hours on an
RTX 5080, from randomly initialized weights. Each stage continued with the weights of the one before, except the fifth,
which started from the average of the weights of stages 3 and 4, with the statistics of the batch normalization measured
again. 1,321 of the older images and 616 of the case reports and liver images were set aside from the start. The
settings below are those of the last stage.

| Stage | Steps | Highest learning rate | Added in this stage |
|---:|---:|---:|---|
| 1 | 24,000 | 0.003 | |
| 2 | 60,000 | 0.002 | More kinds of marks without text |
| 3 | 120,000 | 0.002 | More short names, wide gaps and lone letters |
| 4 | 60,000 | 0.0015 | The upper end of sectors on black; of a letter in a ball, only the letter is the target |
| 5 | 80,000 | 0.0015 | The upper end of curvilinear and linear scans, nearly black tissue |
| 6 | 40,000 | 0.0008 | More practice boards |
| 7 | 30,000 | 0.0006 | More upper ends, and lines of a Doppler beam with the mark of the sample volume |

The design was selected among three that were trained for 24,000 steps on the same images: the previous one, a larger
one (1.01 million parameters) and this one. It marked an ECG in none of 110 echocardiography loops, the previous design
in 5. The larger one missed fewer single letters but took 2.2 times as long. In the program, on a processor, this one
takes 1.35 times as long as the previous one; on a graphics card, there is no difference.

1. **Existing text and marks.** The network learns from real text, and from real marks that are no text.
   - In the older images, text was located with the text detector of PP-OCRv3
     ([arXiv:2206.03001](https://arxiv.org/abs/2206.03001)) and with the network of the first stage, and corrected:
     17,023 lines in 3,997 images.
   - In 1,237 of the new images, AI models marked every text, sign and uncertain place, and checked each other's marks:
     13,354 lines.
   - In the other 1,674, an earlier stage marked what it was certain about, and AI models decided about 9,398 of the
     11,383 places in between: 15,280 lines.
   - Lone letters, such as the *P* of the probe, a panel letter *A* or the *M* beside a scan, count as text, because
     nobody can tell them from an initial: 5,597 real ones. So do signs such as *M3* and all numbers. A lone *I*, *O*
     or *X* looks like a bar, a ring or a cross and is excluded from the loss, like places that remain uncertain.
   - ECG curves, arrows, calipers, dots and tissue that earlier stages took for text are taught as no text: 6,407
     places, 248 ECG curves and 325 dots.
2. **Backgrounds** of 512 x 512 pixels, generated anew for every second step and mirrored or transposed for the next:

   | Share | Background |
   |---:|---|
   | 34% | Sections of the case reports and liver images; half of them around places that an earlier stage judged incorrectly |
   | 37% | Sections of the B-mode images, enlarged 0.6 to 1.9 times from a long side of at least 800 pixels; a quarter of them around real text or around places that an earlier stage took for text |
   | 11% | Sections of the older images with color or spectral Doppler |
   | 2% | The darkest or brightest value of 8 frames of a real cine loop |
   | 3% | Spectral Doppler curves on black, real or synthetic |
   | 7% | Synthetic speckle |
   | 4% | The darkest or brightest value of 3 to 8 frames of synthetic, moving tissue |
   | 3% | Empty screens with bars |

   Random mirroring, brightness, contrast and tint, synthetic color Doppler, and very bright echoes. In 22%, the darkest
   or brightest value of 3 to 8 shifted and noisy copies, as in the search of a cine loop. Of the backgrounds without
   real text, 22% are redrawn as the upper end of a scan on black, because earlier stages took bright layers below the
   probe for text: a sector, a curvilinear or a linear scan with speckle along its beams, bright layers, dark sides or a
   straight cut, some with a letter in a ball beside it. 9% are darkened until the tissue is almost black.
3. **Text.** 20% of the images are practice boards: 1 to 4, or up to 64, lone letters, pairs of letters and short
   numbers on tissue, speckle or a uniform area, so that a letter alone and a name such as *LI* are both learned without
   their surroundings. Of the others, two thirds contain 1 to 7 synthetic texts: names, dates, numbers, scanner settings
   and anatomical terms in 85 Latin font files, and about 30% in one of 24 other scripts. A quarter of the texts are
   blocks of 2 to 5 lines, some with a frame or with lines between the rows. The height is 6 to 64 pixels, and up to 110
   in 3%. Half are horizontal, 16% are slanted by 4 to 40 degrees, and the others are vertical, upside down or rotated
   by random angles. The text is white, gray, colored, of the same brightness as the tissue, dark, or nearly black on
   black; opaque or transparent; with an outline, a shadow, a box or without; smooth or pixelated. 22% of the single
   Latin lines have only two or three letters, 12% have wide gaps between the letters, and 6% have one before the last
   word or initial. 22% of the images contain 1 to 3 lone letters. Lines without a visible contrast are excluded from
   the loss.
4. **Marks without text** in most images without real text: calipers, dotted lines, rulers, arrows, frames, ellipses,
   black boxes, colored patches, ECG curves and the first pieces of them, graphs, scales, focus marks, brackets,
   corners, stars, squares, dots, and rings at the tip of a scan. 7% of the backgrounds, and 35% of the upper ends, show
   the line of a Doppler beam with the mark of the sample volume: a ring, two bars or two arcs.
5. **Degradation:** resampling, blur, noise and JPEG compression (quality 25 to 96). Nearly black areas are raised as in
   `text_search.py`.
6. **Change between frames.** 45% of the images are treated as part of a video and receive a fourth plane: how much
   each pixel changes within 8 frames. The tissue moves and flickers, text and marks mostly stand still, and an ECG
   grows from left to right. In 14% of the texts, the text itself appears, changes or moves. For the other images, this
   plane is zero, as for a single image in the app.
7. **Network.** Two 3 x 3 convolutions, the first with stride 2, then four stages of 4, 3, 4 and 2 inverted residual
   blocks (32, 56, 88 and 120 channels, expansion 2, 3, 3 and 3, each stage with stride 2). More of the blocks work at
   a quarter of the size than before, where a letter of 12 pixels is still 3 cells wide. In the first block after the
   stride of each coarser stage, the depthwise convolution is the sum of a square, a horizontal and a vertical filter
   (3 x 3, 1 x 7 to 1 x 11, and 7 x 1 to 11 x 1), because lines of text and curves are long and thin. The decoder adds
   the stages from coarse to fine with 44 channels and separable convolutions. Batch normalization and ReLU throughout.
   During training, a second output names what each cell shows: nothing, text, a lone letter, a curve or another mark.
   The file does not contain it.
8. **Optimization.** Batch size 32, AdamW (weight decay 0.01) and a one-cycle learning rate with the maximum of the
   table above, and 10% of the steps as warm-up. The target is the filled box of each synthetic line and the area around
   the strokes of each real one. The loss is binary cross-entropy, weighted by the inverse area of the line (0.6 to 6)
   and fourfold for pixels that are still incorrect, plus half the Dice loss. Known places without text have a weight of
   2, and ECG curves of 3. The second output adds 0.3 times its cross-entropy. Gradients are clipped at a norm of 2. The
   final weights are the exponential moving average (0.999).

## Region detection

`ultrasound_area.onnx` segments the ultrasound image within a screenshot. `find_area.py` fits a curvilinear region, a
sector or a rectangle to the result. The app proposes this retained region, and a person reviews and approves it.

| | |
|---|---|
| Architecture | U-Net with a [ConvNeXt](https://arxiv.org/abs/2201.03545) nano encoder, 17.1 million parameters (18 MB, weights stored with 8 bits), input size 256 pixels, square |
| Authors | This project, see [training procedure](#training-procedure-of-the-region-detection) |
| Initial weights | Encoder: [`convnext_nano.in12k_ft_in1k`](https://huggingface.co/timm/convnext_nano.in12k_ft_in1k) by Ross Wightman, Apache 2.0, trained on ImageNet-12k and ImageNet-1k. The images of ImageNet were released for non-commercial research |
| Training data | 3,523 images from the 23 sources below, and synthetic screenshots composed of their parts. The true regions were marked by AI models, not by clinicians |
| Performance | See [measurements.md](../../../docs/measurements.md#retained-region) |
| SHA-256 | `8165f250e10bc698751d9d97f348314c3a45743e65126e984b0d0e951bad4d81` |
| License | Apache 2.0, as the rest of the project |

All of these images are public. The license is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless stated
otherwise:

| Source | Images | Authors |
|---|---:|---|
| [A Pulmonary Ultrasound Dataset for Tumor Segmentation and Classification](https://doi.org/10.6084/m9.figshare.32672274) | 858 | Wang, 2026 |
| [PSFHS](https://doi.org/10.5281/zenodo.10969427) | 497 | Bai, 2024 |
| [Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions](https://doi.org/10.6084/m9.figshare.31927908) | 465 | Liu et al., 2026, CC0 1.0 |
| [Fetal Ultrasound Grand Challenge: Cervical Segmentation](https://doi.org/10.5281/zenodo.16893174) | 382 | Bai, 2025 |
| [GastricUS-Seg](https://doi.org/10.6084/m9.figshare.34033485) | 279 | Zhao et al., 2026 |
| [Lung Ultrasound Imaging Dataset](https://doi.org/10.17632/h923m366sf.2) | 193 | Katumba et al., 2025 |
| [FOCUS](https://doi.org/10.5281/zenodo.14597550) | 177 | Wu et al., 2025 |
| [Common Carotid Artery Ultrasound Images](https://doi.org/10.17632/d4xt63mgjm.1) | 137 | Momot, 2022 |
| [BiElast-CTS](https://doi.org/10.6084/m9.figshare.32316171) | 75 | Mohebbi, 2026 |
| [Transverse musculoskeletal ultrasound images](https://doi.org/10.17632/3jykz7wz8d.1) | 63 | Meiburger, 2021 |
| [CMB-LCA](https://doi.org/10.7937/3CX3-S132), [CMB-MEL](https://doi.org/10.7937/GWSP-WH72), [CMB-CRC](https://doi.org/10.7937/DJG7-GZ87), [CMB-BRCA](https://doi.org/10.7937/dx22-8j71), [CPTAC-PDA](https://doi.org/10.7937/K9/TCIA.2018.SC20FO18), [CPTAC-UCEC](https://doi.org/10.7937/K9/TCIA.2018.3R3JUISW), [CPTAC-AML](https://doi.org/10.7937/TCIA.2019.B6FOE619), [CPTAC-STAD](https://doi.org/10.7937/jw9a-8k71), [VAREPOP-APOLLO](https://doi.org/10.7937/ghkn-md15) | 58 | Cancer Moonshot Biobank; National Cancer Institute Clinical Proteomic Tumor Analysis Consortium (CPTAC); APOLLO Research Network, 2018 to 2026, The Cancer Imaging Archive |
| [FETAL_PLANES_DB](https://doi.org/10.5281/zenodo.3904280) | 54 | Burgos-Artizzu et al., 2020 |
| [Fetal Abdominal Structures Segmentation Dataset](https://doi.org/10.17632/4gcpm9dsc3.1) | 54 | Santos, 2023 |
| [PFUS1](https://doi.org/10.5281/zenodo.10800787) | 42 | David et al., 2024 |
| [B-mode-and-CEUS-Liver](https://doi.org/10.7937/TCIA.2021.v4z7-tc39) | 31 | Eisenbrey, Lyshchik and Wessner, 2021, The Cancer Imaging Archive |
| [Maternal fetal planes, five African countries](https://doi.org/10.5281/zenodo.7540448) | 30 | Sendra-Balcells et al., 2023 |
| [Dataset of B-mode fatty liver ultrasound images](https://doi.org/10.5281/zenodo.1009146) | 30 | Byra et al., 2018 |
| [LUS-7Seg](https://doi.org/10.17632/cwc37g672d.1) | 25 | Chen and Zhou, 2026 |
| [HC18](https://doi.org/10.5281/zenodo.1327317) | 20 | van den Heuvel et al., 2018 |
| [ThrombUS+ Ultrasound Dataset #1](https://doi.org/10.5281/zenodo.17664207) | 20 | Didaskalou, Portokallidis and Kaldoudi, 2025 |
| [Breast-Lesions-USG](https://doi.org/10.7937/9WKK-Q141) | 15 | Pawłowska et al., 2024, The Cancer Imaging Archive |
| [Point-of-Care Gastric Ultrasound in Healthy Volunteers](https://doi.org/10.13026/xpj0-mv11) | 12 | Singleton and Wall, 2026, PhysioNet |
| Wikimedia Commons | 6 | schomynv (2) and Kjetil Lenes (3), public domain; A. A. Hagege, from Germain, Orphanet J Rare Dis 2010 (1), CC BY 2.0 |

### Training procedure of the region detection

The scripts are not in the repository; all of their settings are listed here. Training took 21 minutes on an RTX 5080.

1. **Annotation.** The region is marked in each image by the corners of a curvilinear region, a sector or a rectangle.
   `ultrasound-deidentification clean` supports this: the approved corners are stored in
   `PRIVATE_do_not_share/PRIVATE_review_decisions.json`. Uncertain pixels are excluded. AI models marked 523 images. For
   the other 3,000, they reviewed and corrected the proposals of an earlier network; as a control, 48 incorrect regions
   were inserted, and all 48 were detected.
2. **Training examples** of 256 x 256 pixels, generated anew for every step:
   - 48% are the annotated images, with equal weight for every source and random augmentation: cropping, padding,
     mirroring, shading at the sides and in the depth, brightness, and overlaid text, scales, bars and black boxes.
   - 48% are synthetic screenshots: the tissue of one image, resampled to scan lines, is drawn as a curvilinear region,
     sector or rectangle of random shape on the menus and scales of another image. The true region is known exactly. In
     10% of them, the tissue is synthetic speckle.
   - 4% are screenshots without an ultrasound image, for which the correct result is empty.
   - In both kinds, 35% receive a title bar, rows of text, a column of settings or blackened boxes around the image, 8%
     a Doppler or M-mode strip below it, and 20% are resized to 0.55 to 1.25 of their width.
3. **Network.** A U-Net with a ConvNeXt nano encoder. Each of the decoder's levels, with 160, 96 and 64 channels, has
   two 3 x 3 convolutions with batch normalization and ReLU, and two more with 40 channels follow at the full
   resolution. The input is the square root of the brightness (0 to 1) minus 0.4, the part of the square that the image
   covers, and the horizontal and vertical position of each pixel (-1 to 1).
4. **Optimization.** 18,000 steps with a batch size of 32, AdamW (weight decay 0.01) and a one-cycle learning rate of at
   most 0.001, and 0.0003 for the encoder, with 10% of the steps as warm-up. The loss is binary cross-entropy, weighted
   fivefold within 4 pixels of the border, plus Dice loss. Gradients are clipped at a norm of 1. The final weights are
   the exponential moving average (0.998).
5. **Export** to ONNX. The weights are stored with 8 bits, which reduces the file from 68 to 18 MB and changes 0.006% of
   the pixels.

The pretrained weights are essential: with random initial weights, 50.0 instead of 6.5% of the regions were incorrect in
278 images from unseen sources. The shading at the sides and in the depth also improves the result. This was tested with
an earlier network and 523 training images: without it, 14.0 instead of 10.8% were incorrect in 171 images from unseen
sources (difference 3.2 percentage points, 95% CI 0.6 to 6.1).

Some of the data were generated by the National Cancer Institute's Cancer Moonshot Biobank, and some by the National
Cancer Institute Clinical Proteomic Tumor Analysis Consortium (CPTAC).

## Suggestions for labels

`label_reader.onnx` compares text that a sonographer typed on the image with the list of labels that a person entered.
It only suggests labels of that list. They are shown with the file, and approving the file accepts them. What the network
sees is never written down as text.

| | |
|---|---|
| Architecture | Convolutional network with 0.36 million parameters (1.5 MB), designed for this task. Input: one line of text, 32 pixels high. Output, for every second column: one of 37 letters and digits, a space, a sign, another letter, or nothing. The program then looks for the labels that explain the output best, and suggests none if another text explains it clearly better, or if the line has words that are neither labels nor usual beside them |
| Authors | This project |
| Training data | Synthetic text only, on 11,936 sections without text from the public ultrasound images below. No text of a patient, no label of a real image |
| Performance | 99.1% of neatly typed labels found and 1 of 1,304 wrong; on 700 synthetic screens 85% found, 3 screens with a wrong suggestion; on real images 82 of 96 labels found and 1 of 86 suggestions wrong; on 600 headers without labels 5 wrong suggestions from 15 lists. See [the measurements](../../../docs/measurements.md#suggestion-of-labels) |
| SHA-256 | `62aec018abad2b126c7c42dee6fde65c90e8ac3a7a52f9f06e174b14e9670b29` |
| License | Apache 2.0, as the rest of the project |

| Source of the backgrounds | Images | Authors | License |
|---|---:|---|---|
| Figures of 1,211 case reports in [PubMed Central](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) | 1,947 | See the [list of articles](../../../docs/training_case_reports.csv) | CC BY, version 2.0 to 4.0, as listed |
| [A Pulmonary Ultrasound Dataset for Tumor Segmentation and Classification](https://doi.org/10.6084/m9.figshare.32672274) | 900 | Wang, 2026 | CC BY 4.0 |
| [Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions](https://doi.org/10.6084/m9.figshare.31927908) | 700 | Liu et al., 2026 | CC0 1.0 |
| [GastricUS-Seg](https://doi.org/10.6084/m9.figshare.34033485) | 500 | Zhao et al., 2026 | CC BY 4.0 |
| [FOCUS](https://doi.org/10.5281/zenodo.14597550) | 300 | Wu et al., 2025 | CC BY 4.0 |

397 of these images are set aside for the tests of the text detection. That network has not seen them; only this one
has, and only sections without text.

**Training.** 80,000 steps of 384 lines in three stages (30,000, 30,000 and 20,000 steps; highest learning rates 0.003,
0.002 and 0.0015) with the CTC loss, about 55 minutes on an RTX 5080, from randomly initialized weights. The lines
hold words that sonographers type, zones such as R1, numbers and units, settings, misspelled words and random letters,
in 163 typefaces (SIL Open Font License, Ubuntu Font Licence and the typefaces of the operating system), and are cut out
as the program does it, with neighbours, curves and carets beside them.

**Limits.** A label beside a word that the program does not know, such as "seq R1", is not suggested. The question mark of "Effusion?" is sometimes overlooked. l1 with a small l is not suggested for L1, because it looks like 11 in many typefaces. The name of a
measured line or a setting that is spelled like a label, such as R5, is suggested as one. Letters other than A to Z are
not known; labels in other scripts are never suggested. Tested on synthetic screens and on images of one hospital and of
case reports.
