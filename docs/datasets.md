# Dataset sources and preparation

## VisDrone2019-DET

- Official project/download page: <https://github.com/VisDrone/VisDrone-Dataset>
- Official image-detection toolkit and annotation protocol:
  <https://github.com/VisDrone/VisDrone2018-DET-toolkit>
- The official page provides Google Drive links for the 1.44 GB train archive
  and 0.07 GB validation archive. `scripts/download_visdrone.sh` downloads only
  these splits; it does not fetch test data.
- The train Google Drive link was quota-limited, so the raw train ZIP was
  retrieved from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip).
  Its size is 1,549,875,511 bytes and its locally computed SHA-256 is
  `86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84`.
  A prior local comparison found the same SHA-256 in a third-party Hugging Face
  LFS copy; extraction produced 6,471 images and 6,471 annotation files.
  **No checksum published by the official VisDrone source was available** for
  verification. Agreement with a third-party mirror is useful for reproducibility
  but **does not prove byte-for-byte identity with the original release**.
- The public official README does not specify a dataset license. The toolkit
  describes itself as research-purpose code and the data are distributed via
  the challenge website. Treat the data as non-redistributable until the
  provider confirms terms; do not claim a permissive license.
- The [official data-protection page](https://aiskyeye.com/data-protection/) specifies CC BY-NC-SA 3.0 for VisDrone2021. Its direct applicability to VisDrone2019-DET is not independently confirmed. No QA images are redistributed.
- Citation: Zhu et al., “Detection and Tracking Meet Drones Challenge,” IEEE
  TPAMI, 2021, DOI <https://doi.org/10.1109/TPAMI.2021.3119563>.

### Mapping and annotation policy

Official ground-truth rows contain eight comma-separated integers:
`bbox_left,bbox_top,bbox_width,bbox_height,score,category,truncation,occlusion`.
Boxes use absolute pixel XYWH coordinates from the top-left. The standard
detector classes keep official IDs 1–10: pedestrian, people, bicycle, car, van,
truck, tricycle, awning-tricycle, bus, motor. Category 0 (ignored regions),
category 11 (others), and any score-zero row are saved in the custom
`ignored_annotations` array, never treated as positive classes. Malformed,
out-of-image, or non-positive boxes are recorded in `invalid_annotations` and
excluded from positive/ignored target lists. Truncation and occlusion metadata
are retained. The dataloader exposes ignored boxes separately.

### Proposed evaluation policy: ignored regions (review in Sprint 05)

The following is a research proposal, not an implemented or frozen evaluator. The supervisor will review the actual evaluation protocol in Sprint 05.

- **Do not compare plain COCOeval AP directly to official VisDrone numbers.** Our
  `ignored_annotations` is a project-specific JSON key, not a field read by
  pycocotools. Without special handling, detections in ignored regions can
  count as false positives. Our conversion excludes categories 0/11 and
  score-zero rows from positive GT; preserve their metadata for the evaluator.
- **Planned evaluator development:** Python COCOeval after VisDrone-style region
  processing, with final reference figures computed using the official toolkit
  (or a verified Python port). Build the **union pixel mask of official category-0 ignored
  regions**, remove a detection when at least half of its box area is inside
  this mask, and apply the corresponding rule to evaluable GT. The official
  MATLAB toolkit implements this in
  [`dropObjectsInIgr.m`](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/utils/dropObjectsInIgr.m).
  The overlap criterion is **intersection / detection area**, **not IoU**.
  Official `saveAnnoRes.m` flips VisDrone score 0 into an **ignore-match flag**
  for `evalRes.m`: these same-class GT boxes are not positives, but detections
  matched to them are ignored rather than counted as FP. Thus simply dropping
  score-zero annotations is insufficient for equivalence. Their exact
  treatment must be included in the evaluator verification before Sprint 05.
- The official toolkit uses **AP across IoU 0.50:0.05:0.95** and
  **maxDets=500** for the reported AP; its AR options include 1, 10, 100,
  and 500. See [`evalDET.m`](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/evalDET.m)
  and [`calcAccuracy.m`](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/utils/calcAccuracy.m).
  **Important:** the toolkit uses `VOCap.m` for continuous precision-recall
  integration, whereas COCOeval uses COCO's sampled precision-recall AP. It
  also caps detections to 500 per image *before class filtering*. Therefore,
  a prefilter + COCOeval pipeline is a documented **approximation**, not an
  interchangeable implementation of official VisDrone AP.
  Consider Python COCOeval `params.maxDets = [1, 10, 500]` for the proposed
  diagnostic comparison. **Proposed primary VisDrone-comparable AP: official toolkit or an
  output-verified Python port (not yet approved)**; validate matched
  detections and AP on fixed predictions before Sprint 05.
- **Diagnostic only:** retain an unfiltered, standard-COCOeval run, explicitly
  labeled `COCOeval-unfiltered`, to quantify the protocol difference. Do not
  mix its AP with the planned VisDrone-compatible series.
- **Paper comparability:** ReDHF (arXiv:2611.07994v1, Sec. 4.1, Table 2;
  Appendix C) reports VisDrone *validation* AP (0.50:0.05:0.95) and APs, e.g.
  DINO-4scale 34.3 -> 35.4; DQ-DETR 35.7 -> 37.1; Dome-DETR-S 35.9 -> 37.5.
  It states that it follows the original settings for Dome-DETR/DQ-DETR, but
  **does not specify the ignored-region filter or maxDets setting in the
  supplied paper**. Treat these values as *literature reference*, not a
  verified same-protocol target. Before Sprint 05, inspect baseline evaluator
  code and compare protocol outputs on the *same predictions*; freeze the
  decision and its exact version in this document.

### Proposed DETR foreground label policy (review in Sprint 04)

This is a candidate model-interface convention, not a finalized decision. The selected baseline and its loss must be checked in Sprint 04.

- Keep official VisDrone `category_id = 1..10` in stored COCO JSON and in
  evaluator-facing predictions; never re-index the ground-truth source file.
- Proposed: use **10 contiguous foreground labels** inside the detector:
  `model_label = category_id - 1` (1 -> 0, ..., 10 -> 9). Convert prediction
  categories back using `category_id = model_label + 1` for VisDrone evaluation.
- Proposed: set `num_classes = 10` for the ten foreground classes. For a conventional
  softmax DETR with a no-object logit, background is indexed after these ten
  classes (index 10); classification-head details must follow the chosen
  architecture rather than being assumed for every DETR variant.
- **Current Sprint 03 loader returns official IDs 1..10** in
  `target['labels']`. Sprint 04 should review the mapping at the model interface and,
  if this proposal is accepted, add forward/reverse and invalid-ID unit tests,
  and verify no class-10 target
  is interpreted as no-object by a softmax DETR loss.

### Measured split statistics

Size uses geometric side length `sqrt(width * height)` in pixels, computed only
from valid positive boxes (official category 1–10 and score 1). Bins are
`<8`, `[8,16)`, `[16,32)`, and `>=32` pixels; percentages use valid positive
boxes in that split as denominator. These are project reporting bins, not
official VisDrone classes.

| Split | Images | Valid objects | Ignored | Invalid | Mean side (px) | Median side (px) | <8 px | 8–16 px | 16–32 px | >=32 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 6,471 | 343,204 | 10,343 | 3 | 36.44 | 26.08 | 18,292 (5.33%) | 70,916 (20.66%) | 118,316 (34.47%) | 135,680 (39.53%) |
| val | 548 | 38,759 | 1,410 | 0 | 29.85 | 22.80 | 2,342 (6.04%) | 9,608 (24.79%) | 14,625 (37.73%) | 12,184 (31.44%) |

The Hugging Face dataset card reports 343,205 train objects. This converter
counts 343,204 valid positives because it excludes a category-4, score-1 box
with zero height (`9999985_00000_d_0000020.jpg`, annotation line 12). The other
two invalid train rows are zero-height category-0 ignored regions. All three
are recorded rather than silently counted; train and val have no missing label
files. The CSV contains exact counts, percentages, and geometric-side summaries.

`scripts/dataset_stats.py` writes the compact `results/visdrone_stats.csv`.
The full COCO JSON files remain in the local resource workspace, outside Git.
Keep the compact conversion report and the text/CSV review manifest in Git. As requested by the supervisor, report the 30-image visual QA in this document; do not commit the QA images or contact sheet. The source images and converted dataset remain local.

### Proposed APt for VisDrone (G5; pending Sprint 05 approval)

ReDHF Table 2 reports VisDrone AP and APs, not APt. For G5, propose a separate project-defined APt for original-resolution GT boxes with `8 <= sqrt(width * height) < 16` pixels (equivalently `64 <= area < 256` px²), averaged across IoU 0.50:0.05:0.95. A separate APvt for boxes below 8 px may be useful. These are not official VisDrone metrics. Do not classify GT by each model's resized input when comparing APt across resolutions: use a fixed original-coordinate evaluation population. The evaluator must handle out-of-range GT/detections and ignore regions consistently, including boundary tests; finalize in Sprint 05. The resized histograms are diagnostic and are not AP measurements.

<!-- SPRINT03_EVIDENCE_START -->

### Model-input size statistics (640 and 800 px)

For an original image `(W,H)`, cap the longest edge at `S` with scale
`min(1, S/max(W,H))` (no upsampling). Round output dimensions `(W',H')`
to nearest integer, half up, minimum 1 px. A box of size `(w,h)` then has
geometric side `sqrt(w*h*(W'/W)*(H'/H))`. Box coordinates remain floating
point; padding does not scale boxes. No cropping or augmentation is simulated.
This is the proposed fixed preprocessing policy, not a measurement of an
already trained model. Recompute if Sprint 04 selects different preprocessing.
Use the same valid-positive denominator as the original-resolution CSV.

#### Longest edge capped at 640 px

| Split | Images | Positive boxes | Mean side (px) | Median side (px) | <8 px | 8–16 px | 16–32 px | >=32 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 6,471 | 343,204 | 15.26 | 11.09 | 114,136 (33.26%) | 120,211 (35.03%) | 76,416 (22.27%) | 32,441 (9.45%) |
| val | 548 | 38,759 | 14.61 | 11.27 | 11,930 (30.78%) | 15,154 (39.10%) | 8,743 (22.56%) | 2,932 (7.56%) |

#### Longest edge capped at 800 px

| Split | Images | Positive boxes | Mean side (px) | Median side (px) | <8 px | 8–16 px | 16–32 px | >=32 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 6,471 | 343,204 | 19.08 | 13.87 | 79,997 (23.31%) | 117,558 (34.25%) | 94,263 (27.47%) | 51,386 (14.97%) |
| val | 548 | 38,759 | 18.26 | 14.09 | 7,869 (20.30%) | 14,399 (37.15%) | 11,652 (30.06%) | 4,839 (12.48%) |

Raw statistics remain in `results/visdrone_stats.csv`; measured resized
statistics are in `results/visdrone_stats_resized.csv`. These measurements
use the unchanged COCO JSON hashes listed below, and do not represent ReDHF's
square 800x800 or short-edge 800 / max-long-edge 1333 preprocessing.

### Pinned raw ZIP integrity (local, not official)

| Split | Archive size (bytes) | SHA-256 |
|---|---:|---|
| train | 1,549,875,511 | `86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84` |
| val | 81,638,851 | `abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9` |

The training archive hash was previously matched to a third-party mirror.
The validation archive is the existing local official-download ZIP; its SHA-256
is locally measured and its 548 image/annotation pairs and archive CRCs are
checked before pinning. No provider-published checksums were found for either
split. These hashes are pinned reproducibility references, not proof of
original-source authenticity. `scripts/download_visdrone.sh` checks both
archives before extraction, warns on the train mirror fallback, and exits
on mismatch. `--verify-only` checks existing ZIPs without downloading or
extracting.

### Conversion command and portable report

The previous run used the following PowerShell command from the Git workspace,
with `$root` set to the separate resource workspace's `data/VisDrone2019-DET`
folder (rather than the script default `data/visdrone-coco/annotations`):

```powershell
$root = (Resolve-Path '../khai-tiny-object/data/VisDrone2019-DET').Path
$ann = Join-Path $root 'coco_final/annotations'
python -m scripts.convert_visdrone_to_coco --dataset-root $root --output-dir $ann --report (Join-Path $root 'conversion_report_train_val.json') --splits train val
```

The report `annotation_file` entries are relative to `--dataset-root`, e.g.
`coco_final/annotations/instances_visdrone_train.json`. Existing counts and
COCO JSON files were preserved; only the report paths were normalized.
The conversion script now uses the same relative-path convention for future runs.

### Visual QA: 30 deterministic train images

The reviewed sample is selected from positive-containing images in train COCO
JSON order using `random.Random(2025).sample(eligible, 30)` (same as the previous
train QA command). `results/visdrone_review_manifest.csv` maps each
`review_XX.jpg` to the exact original filename and image ID; it also records
annotation counts and boundary/truncation indicators. The 30 images and contact
sheet remain local, as requested by the supervisor.

Manifest-derived checks: 2,095 positive boxes;
68 ignored boxes, including 50
category-0 regions; 55 positives flagged as
truncated; 46 positives touching an image
boundary; 72 within 2 px of a boundary
(including touching); 0 outside the image.
A truncation flag or a boundary-touching box does not itself imply conversion error.

Visual QA status: Completed at the contact-sheet level.

Visual inspection of all 30 images showed dense object distributions, small distant objects, ignored regions, and partially visible objects near image boundaries. In particular, `review_07.jpg` contains trucks partially visible at the lower image boundary, `review_23.jpg` shows ignored regions in a crowded urban scene, and `review_27.jpg` illustrates nighttime illumination challenges and ignored regions.

The displayed bounding boxes appear generally consistent with visible objects. This sample-based inspection does not establish exhaustive annotation correctness. The annotated images remain local and are not committed to the repository.

<!-- SPRINT03_EVIDENCE_END -->

### Locally generated COCO JSON integrity (SHA-256)

These hashes identify the exact *converted* COCO files used in the project;
they are **not official VisDrone checksums**. Recheck after every conversion
change, using `Get-FileHash -Algorithm SHA256` on the local files.

| Split | File | SHA-256 |
|---|---|---|
| train | `instances_visdrone_train.json` | `dabbcb80b9ea6da0a92109139832f2ac2d673c4bd8220d82c2b74a5f49f307f0` |
| val | `instances_visdrone_val.json` | `8a34c6136a674d5ba2ad405ecb5694429dfad09196494d60d03f35b43645e386` |

### Sprint 04 verification of the Sprint 03 data

On 2026-12-21, we reran the converter from `311aa66` on both original splits
in a separate output directory. The train and validation SHA-256 hashes matched
both the table above and the existing COCO files. All report counts matched.
Only `annotation_file` differed because the output directory changed.

#### Visual QA

We regenerated all 30 training overlays with seed 2025 and matched every
manifest row. At contact-sheet resolution we saw no clear class errors or
displaced boxes. We flagged one possible missing label in `review_07.jpg`
(image ID 4). A partially visible white truck cab at the lower right has no box
in either the source labels or COCO. Its truncation makes eligibility uncertain.
All 2,095 positive and 68 ignored annotations matched the source records.
This checks conversion fidelity within the sample only.

## AI-TOD

Sprint 03 does not read or modify AI-TOD files. Background and citation are in
[`notes/aitod.md`](../notes/aitod.md); AI-TOD-v2 remains reserved for Sprint 06.

### Sprint 04 primary-source check

On 2026-12-26 we checked the [IEEE Xplore record](https://ieeexplore.ieee.org/document/9413340)
and read the [authors' camera-ready paper](https://drive.google.com/file/d/1IiTp7gilwDCGr8QR_H9Covz8aVK7LXiI/view?usp=sharing)
linked by the [AI-TOD project](https://github.com/jwwangchn/AI-TOD).
This updates the source status recorded in Sprint 03. The full text came from
the authors. Institutional access to the IEEE edition was unavailable.

In Wang et al., *Tiny Object Detection in Aerial Images*, §III-A, Eq. (1)
(PDF p. 3), the absolute size in pixels is `sqrt(width * height)`. Section III-B
(p. 4) gives the following groups and shares. Section V-A (p. 7) names their AP
metrics. These are the original AI-TOD statistics.

| Group | Size in px | Share | Metric |
|---|---:|---:|---|
| Very tiny | 2–8 | 13.3% | APvt |
| Tiny | 8–16 | 72.3% | APt |
| Small | 16–32 | 12.3% | APs |
| Medium | 32–64 | 2.1% | APm |

The prose does not specify ownership of shared endpoints. VisDrone uses
disjoint bins `<8`, `[8,16)`, `[16,32)` and `>=32` for descriptive statistics.
The outer bins also admit sizes below 2 and above 64 px. This check leaves
the VisDrone APt evaluation decision for Sprint 05.
